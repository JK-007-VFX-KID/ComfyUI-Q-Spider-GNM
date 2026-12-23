"""V5.2 CLEAN 3D renderer: pure-Python float32 RGBA OpenEXR, RGBA PNG mattes, geometric Part-ID, contact sheet & H.264."""

from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
from typing import Optional

import cv2
import numpy as np


def _write_exr_float32_rgba(path: str, rgba_f32: np.ndarray) -> None:
    """Write an uncompressed scanline float32 RGBA OpenEXR file with zero external deps.

    Guarantees genuine `.exr` output with `R`, `G`, `B`, `A` float32 (0.0–1.0) channels
    natively readable by Foundry Nuke, Blender, DaVinci Resolve, Houdini, and OpenImageIO.
    """
    h, w, c = rgba_f32.shape
    assert c == 4, f"Expected RGBA (H, W, 4), got {rgba_f32.shape}"
    img = np.ascontiguousarray(rgba_f32, dtype="<f4")

    def _attr(name: str, atype: str, val: bytes) -> bytes:
        return name.encode("ascii") + b"\x00" + atype.encode("ascii") + b"\x00" + struct.pack("<I", len(val)) + val

    # OpenEXR channel list MUST be alphabetically sorted: A, B, G, R
    chlist = bytearray()
    for ch_name in ("A", "B", "G", "R"):
        chlist += ch_name.encode("ascii") + b"\x00"
        chlist += struct.pack("<i", 2)       # pixel type: 2 = FLOAT (32-bit)
        chlist += struct.pack("<Bxxx", 0)    # pLinear=0 + 3 reserved bytes
        chlist += struct.pack("<ii", 1, 1)   # xSampling, ySampling
    chlist += b"\x00"

    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = bytearray()
    header += struct.pack("<II", 20000630, 2)  # magic + version 2 (scanline)
    header += _attr("channels", "chlist", bytes(chlist))
    header += _attr("compression", "compression", struct.pack("<B", 0))  # NO_COMPRESSION
    header += _attr("dataWindow", "box2i", box)
    header += _attr("displayWindow", "box2i", box)
    header += _attr("lineOrder", "lineOrder", struct.pack("<B", 0))      # INCREASING_Y
    header += _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
    header += _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
    header += _attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
    header += b"\x00"  # end of header

    row_payload_bytes = w * 4 * 4  # 4 float32 channels
    chunk_bytes = 8 + row_payload_bytes  # y (int32) + pixel_data_size (int32) + planar rows
    offset_table_start = len(header)
    data_start = offset_table_start + h * 8

    # Reorder RGBA -> planar A, B, G, R per scanline
    a_pl = img[:, :, 3]
    b_pl = img[:, :, 2]
    g_pl = img[:, :, 1]
    r_pl = img[:, :, 0]

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(header)
        for y in range(h):
            fh.write(struct.pack("<Q", data_start + y * chunk_bytes))
        for y in range(h):
            fh.write(struct.pack("<ii", y, row_payload_bytes))
            fh.write(a_pl[y].tobytes())
            fh.write(b_pl[y].tobytes())
            fh.write(g_pl[y].tobytes())
            fh.write(r_pl[y].tobytes())


def project_vertices(vertices_3d: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = vertices_3d[:, 2].copy()
    safe_z = np.where(np.abs(z) < 1e-5, 1e-5, z)
    u = float(intrinsics[0, 0]) * (vertices_3d[:, 0] / safe_z) + float(intrinsics[0, 2])
    v = float(intrinsics[1, 1]) * (vertices_3d[:, 1] / safe_z) + float(intrinsics[1, 2])
    return np.stack([u, v], axis=-1).astype(np.float32), z.astype(np.float32)


def compute_vertex_normals(vertices_3d: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0, v1, v2 = vertices_3d[faces[:, 0]], vertices_3d[faces[:, 1]], vertices_3d[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(vertices_3d, dtype=np.float32)
    np.add.at(normals, faces[:, 0], fn)
    np.add.at(normals, faces[:, 1], fn)
    np.add.at(normals, faces[:, 2], fn)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(lengths < 1e-8, 1.0, lengths)

    face_centers = vertices_3d[faces].mean(axis=1)
    fn_avg = normals[faces].mean(axis=1)
    if np.median(np.sum(fn_avg * (-face_centers), axis=1)) < 0.0:
        normals = -normals
    return normals.astype(np.float32)


def _visible_face_order(vertices_3d: np.ndarray, faces: np.ndarray, v_normals: np.ndarray, z: np.ndarray) -> np.ndarray:
    face_centers = vertices_3d[faces].mean(axis=1)
    face_norms = v_normals[faces].mean(axis=1)
    visible = (z[faces].min(axis=1) > 1e-4) & (np.sum(face_norms * (-face_centers), axis=1) > -0.05)
    vis_idx = np.where(visible)[0]
    if len(vis_idx) == 0:
        return vis_idx
    return vis_idx[np.argsort(-z[faces[vis_idx]].mean(axis=1))]


def _analyze_mesh_components(vertices_3d: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    """Classify disconnected 3D mesh components into head_skin, eyeball_l/r, teeth, and tongue."""
    n_verts = len(vertices_3d)
    parent = np.arange(n_verts, dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(int(a)), _find(int(b))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for f in faces:
        _union(f[0], f[1])
        _union(f[1], f[2])

    roots = np.array([_find(int(f[0])) for f in faces], dtype=np.int32)
    unique_roots, counts = np.unique(roots, return_counts=True)
    order = np.argsort(-counts)
    sorted_roots = unique_roots[order]

    # Classify each component using deterministic 3D geometry & topology rank
    labels = ["extra"] * len(sorted_roots)
    if len(sorted_roots) > 0:
        labels[0] = "head_skin"

    comp_stats = []
    for idx in range(1, len(sorted_roots)):
        r = int(sorted_roots[idx])
        f_mask = roots == r
        v_ids = np.unique(faces[f_mask])
        pts = vertices_3d[v_ids]
        center = pts.mean(axis=0)
        extents = np.maximum(pts.max(axis=0) - pts.min(axis=0), 1e-6)
        sphericity = float(extents.min() / extents.max())
        comp_stats.append((idx, r, center, sphericity, int(counts[order[idx]])))

    # Identify eyeball_l / eyeball_r as top 2 symmetric upper/most-spherical components
    head_y_med = float(np.median(vertices_3d[:, 1]))
    eye_candidates = []
    for st in comp_stats:
        idx, r, ctr, sph, cnt = st
        if cnt >= 24:
            eye_candidates.append((sph, abs(float(ctr[0])), st))
    eye_candidates.sort(key=lambda t: (-round(t[0], 2), -t[1]))

    assigned_eyes = []
    if len(eye_candidates) >= 2:
        # Pick the pair whose X signs are opposite and Y values are closest
        best_pair = None
        for i in range(min(5, len(eye_candidates))):
            for j in range(i + 1, min(5, len(eye_candidates))):
                a, b = eye_candidates[i][2], eye_candidates[j][2]
                if a[2][0] * b[2][0] <= 0.0:
                    y_diff = abs(float(a[2][1] - b[2][1]))
                    score = y_diff - 0.1 * (a[3] + b[3])
                    if best_pair is None or score < best_pair[0]:
                        best_pair = (score, a, b)
        if best_pair is not None:
            _, a, b = best_pair
            if a[2][0] <= b[2][0]:
                labels[a[0]] = "eyeball_r"
                labels[b[0]] = "eyeball_l"
            else:
                labels[a[0]] = "eyeball_l"
                labels[b[0]] = "eyeball_r"
            assigned_eyes = [a[0], b[0]]

    # Classify remaining mouth components (teeth_upper, teeth_lower, tongue) by Y position & flatness
    mouth_left = [st for st in comp_stats if st[0] not in assigned_eyes]
    if mouth_left:
        # Sort by Y (in camera space +Y is down, so lower Y = upper teeth, higher Y = lower teeth/tongue)
        mouth_sorted = sorted(mouth_left, key=lambda s: float(s[2][1]))
        for k, (idx, r, ctr, sph, cnt) in enumerate(mouth_sorted):
            if k == 0 and len(mouth_sorted) >= 2:
                labels[idx] = "teeth_upper"
            elif k == 1 and len(mouth_sorted) >= 3:
                labels[idx] = "tongue" if sph < 0.55 else "teeth_lower"
            elif k == len(mouth_sorted) - 1 and len(mouth_sorted) >= 2:
                labels[idx] = "teeth_lower" if "teeth_lower" not in labels else "tongue"
            elif k == 0:
                labels[idx] = "teeth_upper"
            else:
                labels[idx] = f"mouth_part_{k}"

    # Build per-face semantic name index
    root_to_label = {int(sorted_roots[i]): labels[i] for i in range(len(sorted_roots))}
    face_labels = [root_to_label[int(r)] for r in roots]

    # Store vertex lists for each eyeball so iris/pupil caps compute dynamically per frame
    eye_vids: dict[str, np.ndarray] = {}
    eye_fids: dict[str, np.ndarray] = {}
    for idx in assigned_eyes:
        lbl = labels[idx]
        r = int(sorted_roots[idx])
        f_ids = np.nonzero(roots == r)[0]
        eye_fids[lbl] = f_ids
        eye_vids[lbl] = np.unique(faces[f_ids])

    return {
        "roots": roots,
        "sorted_roots": sorted_roots,
        "labels": labels,
        "face_labels": face_labels,
        "eye_fids": eye_fids,
        "eye_vids": eye_vids,
    }


_PART_INFO_CACHE: dict[tuple[int, int, int], dict[str, Any]] = {}


def _get_cached_part_info(vertices_3d: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    key = (len(vertices_3d), len(faces), int(faces[0, 0]) if len(faces) else 0)
    if key not in _PART_INFO_CACHE:
        _PART_INFO_CACHE[key] = _analyze_mesh_components(vertices_3d, faces)
    return _PART_INFO_CACHE[key]


def _classify_eye_subparts(vertices_3d: np.ndarray, faces: np.ndarray, part_info: dict[str, Any]) -> dict[int, str]:
    """Classify visible eyeball faces into 'sclera', 'iris', 'limbal', and 'pupil' using 3D angular caps."""
    eye_overrides: dict[int, str] = {}
    # Camera looks along +Z toward the face, so outward eyeball front pole faces toward -Z
    cam_front = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    for lbl, f_ids in part_info.get("eye_fids", {}).items():
        if len(f_ids) == 0:
            continue
        v_ids = part_info["eye_vids"][lbl]
        eye_pts = vertices_3d[v_ids]
        eye_ctr = eye_pts.mean(axis=0)
        f_ctrs = vertices_3d[faces[f_ids]].mean(axis=1)
        radial = f_ctrs - eye_ctr
        norms = np.linalg.norm(radial, axis=1, keepdims=True)
        dirs = radial / np.where(norms < 1e-7, 1.0, norms)

        # Gaze pole = weighted front direction favoring dense cornea pole if present, blended with -Z
        dots_front = dirs @ cam_front
        front_mask = dots_front > 0.2
        if np.any(front_mask):
            gaze = np.average(dirs[front_mask], axis=0, weights=np.power(np.clip(dots_front[front_mask], 0.01, 1.0), 3.0))
            gn = float(np.linalg.norm(gaze))
            gaze = (gaze / gn) if gn > 1e-6 else cam_front
        else:
            gaze = cam_front

        cos_a = dirs @ gaze
        for fi, ca in zip(f_ids, cos_a):
            if ca >= 0.978:          # ~12 deg -> jet-black pupil
                eye_overrides[int(fi)] = "pupil"
            elif ca >= 0.927:        # ~12..22 deg -> ice-blue iris
                eye_overrides[int(fi)] = "iris"
            elif ca >= 0.906:        # ~22..25 deg -> dark limbal ring around iris
                eye_overrides[int(fi)] = "limbal"
            else:
                eye_overrides[int(fi)] = "sclera"
    return eye_overrides


def _compute_mesh_part_colors(vertices_3d: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Assign each mesh face a distinct Part-ID RGB color (including sclera / iris / pupil / teeth / tongue)."""
    info = _get_cached_part_info(vertices_3d, faces)
    eye_sub = _classify_eye_subparts(vertices_3d, faces, info)
    id_palette = {
        "head_skin": (0, 200, 235),       # cyan skin
        "eyeball_l": (245, 248, 250),     # white sclera
        "eyeball_r": (245, 248, 250),     # white sclera
        "sclera": (245, 248, 250),        # white sclera
        "iris": (70, 165, 245),           # distinct blue iris ID
        "limbal": (28, 70, 120),          # limbal rim
        "pupil": (18, 20, 28),            # black pupil
        "teeth_upper": (255, 230, 80),    # yellow upper teeth
        "teeth_lower": (255, 195, 50),    # amber lower teeth
        "tongue": (255, 65, 175),         # magenta tongue
        "extra": (170, 95, 255),
    }
    face_colors = np.zeros((len(faces), 3), dtype=np.uint8)
    for fi, lbl in enumerate(info["face_labels"]):
        key = eye_sub.get(fi, lbl)
        face_colors[fi] = id_palette.get(key, id_palette["extra"])
    return face_colors


def _get_cached_part_colors(vertices_3d: np.ndarray, faces: np.ndarray) -> np.ndarray:
    return _compute_mesh_part_colors(vertices_3d, faces)


def render_landmarks_overlay(
    image_rgb: np.ndarray,
    landmarks_2d: np.ndarray,
    sigmas: Optional[np.ndarray] = None,
    point_radius: int = 2,
    alpha: float = 0.88,
    tongue_start_idx: int = 660,
) -> np.ndarray:
    canvas = image_rgb.copy()
    overlay = image_rgb.copy()
    h, w = canvas.shape[:2]
    conf = None
    if sigmas is not None and len(sigmas) == len(landmarks_2d):
        s_mag = np.linalg.norm(sigmas, axis=-1) if sigmas.ndim == 2 else sigmas
        conf = np.clip(1.0 - (s_mag / (float(np.median(s_mag)) * 3.5 + 1e-5)), 0.3, 1.0)
    for i, pt in enumerate(landmarks_2d):
        x, y = int(round(float(pt[0]))), int(round(float(pt[1])))
        if 0 <= x < w and 0 <= y < h:
            base = (255, 110, 64) if i >= tongue_start_idx else (56, 255, 112)
            col = tuple(int(c * float(conf[i])) for c in base) if conf is not None else base
            cv2.circle(overlay, (x, y), max(1, point_radius), col, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, canvas)
    return canvas


def render_wireframe(
    image_rgb: np.ndarray,
    vertices_3d: np.ndarray,
    faces: np.ndarray,
    intrinsics: np.ndarray,
    line_color: tuple[int, int, int] = (72, 224, 255),
    bg_mode: str = "overlay",
    alpha: float = 0.78,
    thickness: int = 1,
) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    base = np.full((h, w, 3), 16, dtype=np.uint8) if bg_mode == "dark" else image_rgb.copy()
    overlay = base.copy()
    uv, z = project_vertices(vertices_3d, intrinsics)
    order = _visible_face_order(vertices_3d, faces, compute_vertex_normals(vertices_3d, faces), z)
    if len(order) == 0:
        return base
    vf = faces[order]
    edges = np.unique(np.sort(np.vstack([vf[:, [0, 1]], vf[:, [1, 2]], vf[:, [2, 0]]]), axis=1), axis=0)
    edges = edges[(z[edges[:, 0]] > 1e-4) & (z[edges[:, 1]] > 1e-4)]
    p0, p1 = np.round(uv[edges[:, 0]]).astype(np.int32), np.round(uv[edges[:, 1]]).astype(np.int32)
    ok = (
        (p0[:, 0] >= -50) & (p0[:, 0] < w + 50) & (p0[:, 1] >= -50) & (p0[:, 1] < h + 50)
        & (p1[:, 0] >= -50) & (p1[:, 0] < w + 50) & (p1[:, 1] >= -50) & (p1[:, 1] < h + 50)
    )
    cv2.polylines(overlay, np.stack([p0[ok], p1[ok]], axis=1), False, line_color, max(1, thickness), cv2.LINE_AA)
    return overlay if bg_mode == "dark" else cv2.addWeighted(overlay, alpha, base, 1.0 - alpha, 0.0)


def render_solid_mesh(
    image_rgb: np.ndarray,
    vertices_3d: np.ndarray,
    faces: np.ndarray,
    intrinsics: np.ndarray,
    base_color: tuple[int, int, int] = (54, 152, 245),
    bg_mode: str = "overlay",
    alpha: float = 0.85,
) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    base = np.full((h, w, 3), (14, 16, 22), dtype=np.uint8) if bg_mode == "dark" else image_rgb.copy()
    uv, z = project_vertices(vertices_3d, intrinsics)
    vn = compute_vertex_normals(vertices_3d, faces)
    order = _visible_face_order(vertices_3d, faces, vn, z)
    if len(order) == 0:
        return base

    key_dir = np.array([0.36, -0.44, -0.82], dtype=np.float32); key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.70, 0.14, -0.70], dtype=np.float32); fill_dir /= np.linalg.norm(fill_dir)
    view_dir = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    half_v = key_dir + view_dir; half_v /= np.linalg.norm(half_v)

    lum_v = np.clip(
        0.24 + 0.62 * np.clip(vn @ key_dir, 0, 1) + 0.22 * np.clip(vn @ fill_dir, 0, 1)
        + 0.28 * np.power(np.clip(vn @ half_v, 0, 1), 24.0),
        0.0, 1.25,
    )
    part_info = _get_cached_part_info(vertices_3d, faces)
    eye_sub = _classify_eye_subparts(vertices_3d, faces, part_info)
    solid_palette = {
        "head_skin":   np.array(base_color, dtype=np.float32),      # studio blue head skin
        "eyeball_l":   np.array([242.0, 245.0, 248.0], dtype=np.float32),  # crisp white sclera
        "eyeball_r":   np.array([242.0, 245.0, 248.0], dtype=np.float32),
        "sclera":      np.array([242.0, 245.0, 248.0], dtype=np.float32),
        "iris":        np.array([96.0, 166.0, 208.0], dtype=np.float32),   # ice-blue iris
        "limbal":      np.array([34.0, 56.0, 78.0], dtype=np.float32),     # dark limbal ring
        "pupil":       np.array([16.0, 20.0, 26.0], dtype=np.float32),     # jet-black pupil
        "teeth_upper": np.array([246.0, 244.0, 234.0], dtype=np.float32),  # warm ivory teeth
        "teeth_lower": np.array([236.0, 233.0, 222.0], dtype=np.float32),
        "tongue":      np.array([204.0, 108.0, 118.0], dtype=np.float32),  # natural coral inner mouth/tongue
        "extra":       np.array([150.0, 160.0, 175.0], dtype=np.float32),
    }

    lum_f = lum_v[faces[order]].mean(axis=1)
    # Slightly boost specular sheen on eyeballs for natural lifelike catchlights
    mesh_canvas = base.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    pts_all = np.round(uv).astype(np.int32)
    face_labels = part_info["face_labels"]
    for fi, lum in zip(order, lum_f):
        tri = pts_all[faces[fi]]
        pkey = eye_sub.get(int(fi), face_labels[int(fi)])
        col_f = solid_palette.get(pkey, solid_palette["head_skin"])
        use_lum = min(1.08, lum * 1.06) if pkey in ("sclera", "eyeball_l", "eyeball_r") else (lum * 0.96 if pkey in ("iris", "limbal", "pupil") else lum)
        cv2.fillConvexPoly(mesh_canvas, tri, tuple(int(np.clip(c * use_lum, 0, 255)) for c in col_f), cv2.LINE_AA)
        cv2.fillConvexPoly(mask, tri, 255)
    if bg_mode == "dark":
        return mesh_canvas
    mf = (mask.astype(np.float32) / 255.0)[..., None] * alpha
    return np.clip(mesh_canvas.astype(np.float32) * mf + base.astype(np.float32) * (1.0 - mf), 0, 255).astype(np.uint8)


def render_normal_map(height: int, width: int, vertices_3d: np.ndarray, faces: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    canvas = np.full((height, width, 3), (128, 128, 255), dtype=np.uint8)
    uv, z = project_vertices(vertices_3d, intrinsics)
    vn = compute_vertex_normals(vertices_3d, faces)
    order = _visible_face_order(vertices_3d, faces, vn, z)
    if len(order) == 0:
        return canvas
    fn = vn[faces[order]].mean(axis=1)
    fn = fn / np.where(np.linalg.norm(fn, axis=1, keepdims=True) < 1e-8, 1.0, np.linalg.norm(fn, axis=1, keepdims=True))
    rgb_n = np.stack([fn[:, 0] * 0.5 + 0.5, (-fn[:, 1]) * 0.5 + 0.5, np.abs(fn[:, 2]) * 0.5 + 0.5], axis=-1)
    rgb_u8 = np.clip(np.round(rgb_n * 255.0), 0, 255).astype(np.uint8)
    pts_all = np.round(uv).astype(np.int32)
    for fi, col in zip(order, rgb_u8):
        cv2.fillConvexPoly(canvas, pts_all[faces[fi]], (int(col[0]), int(col[1]), int(col[2])), cv2.LINE_AA)
    return canvas


def render_head_mask(height: int, width: int, vertices_3d: np.ndarray, faces: np.ndarray, intrinsics: np.ndarray, feather_px: int = 4) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    uv, z = project_vertices(vertices_3d, intrinsics)
    order = _visible_face_order(vertices_3d, faces, compute_vertex_normals(vertices_3d, faces), z)
    pts_all = np.round(uv).astype(np.int32)
    for fi in order:
        cv2.fillConvexPoly(mask, pts_all[faces[fi]], 255)
    if feather_px > 0:
        k = max(3, int(feather_px) * 2 + 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    return np.stack([mask, mask, mask], axis=-1)


def render_part_id_map(
    height: int,
    width: int,
    vertices_3d: np.ndarray,
    faces: np.ndarray,
    intrinsics: np.ndarray,
    landmarks_2d: Optional[np.ndarray] = None,
    tongue_start_idx: int = 660,
) -> np.ndarray:
    """Render a clean, geometrically exact Part-ID pass using 3D mesh connected components."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    uv, z = project_vertices(vertices_3d, intrinsics)
    order = _visible_face_order(vertices_3d, faces, compute_vertex_normals(vertices_3d, faces), z)
    if len(order) == 0:
        return canvas
    face_colors = _get_cached_part_colors(vertices_3d, faces)
    pts_all = np.round(uv).astype(np.int32)
    for fi in order:
        c = face_colors[fi]
        cv2.fillConvexPoly(canvas, pts_all[faces[fi]], (int(c[0]), int(c[1]), int(c[2])), cv2.LINE_8)
    return canvas


def save_float_exr(output_path: str, rgba_f32: np.ndarray) -> str:
    """Write an unclamped 32-bit float RGBA EXR (for Nuke STMap, Z-Depth, Normals)."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    _write_exr_float32_rgba(output_path, np.asarray(rgba_f32, dtype=np.float32))
    return output_path


def compute_locked_uvs(ref_vertices_3d: np.ndarray) -> np.ndarray:
    """Compute stable cylindrical-frontal UV coordinates [0..1] locked to rest-pose vertex indices.

    Computed once from the reference frame so UVs stay 100% locked to deforming skin vertices
    (zero texture swimming when feeding Nuke 17 STMap or painting scars/makeup/tattoos).
    """
    v = np.asarray(ref_vertices_3d, dtype=np.float32)
    center = np.median(v, axis=0)
    rel = v - center
    # Cylindrical angle around Y axis (frontal face centered at U=0.5)
    theta = np.arctan2(rel[:, 0], np.maximum(np.abs(rel[:, 2]), 1e-4) * np.sign(np.where(rel[:, 2] >= 0, 1.0, -1.0)))
    # Flip sign if mesh faces -Z so nose/front maps cleanly to U=0.5
    front_z = np.percentile(rel[:, 2], 90)
    back_z = np.percentile(rel[:, 2], 10)
    if abs(back_z) > abs(front_z):
        theta = np.arctan2(rel[:, 0], -rel[:, 2])
    else:
        theta = np.arctan2(rel[:, 0], rel[:, 2])
    u = np.clip((theta / (2.0 * np.pi)) + 0.5, 0.0, 1.0)
    # Normalize vertical V cleanly across head height
    y_min = float(np.percentile(rel[:, 1], 1))
    y_max = float(np.percentile(rel[:, 1], 99))
    span_y = max(y_max - y_min, 1e-4)
    # Flip Y so V=0 is bottom (Nuke STMap convention) and V=1 is top
    v_coord = np.clip(1.0 - (rel[:, 1] - y_min) / span_y, 0.0, 1.0)
    return np.stack([u, v_coord], axis=-1).astype(np.float32)


def render_uv_stmap(
    height: int,
    width: int,
    vertices_3d: np.ndarray,
    faces: np.ndarray,
    intrinsics: np.ndarray,
    locked_uvs: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a locked 32-bit float STMap (R=U, G=V, B=0, A=mask) + uint8 RGB preview."""
    st_f32 = np.zeros((height, width, 4), dtype=np.float32)
    uv_screen, z = project_vertices(vertices_3d, intrinsics)
    order = _visible_face_order(vertices_3d, faces, compute_vertex_normals(vertices_3d, faces), z)
    if len(order) == 0:
        return st_f32, np.zeros((height, width, 3), dtype=np.uint8)

    v_uv = locked_uvs if locked_uvs is not None else compute_locked_uvs(vertices_3d)
    f_uv = v_uv[faces[order]].mean(axis=1)
    # Pack as 16-bit integer during fast OpenCV rasterization, then convert cleanly to float32
    canvas_u16 = np.zeros((height, width, 3), dtype=np.uint16)
    pts_all = np.round(uv_screen).astype(np.int32)
    cols_u16 = np.clip(np.round(f_uv * 65535.0), 0, 65535).astype(np.uint16)
    for fi, col in zip(order, cols_u16):
        cv2.fillConvexPoly(canvas_u16, pts_all[faces[fi]], (int(col[0]), int(col[1]), 65535), cv2.LINE_8)

    cov = (canvas_u16[:, :, 2] > 0).astype(np.float32)
    st_f32[:, :, 0] = (canvas_u16[:, :, 0].astype(np.float32) / 65535.0) * cov
    st_f32[:, :, 1] = (canvas_u16[:, :, 1].astype(np.float32) / 65535.0) * cov
    st_f32[:, :, 2] = 0.0
    st_f32[:, :, 3] = cov
    preview_u8 = np.clip(np.round(st_f32[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
    return st_f32, preview_u8


def render_depth_map(
    height: int,
    width: int,
    vertices_3d: np.ndarray,
    faces: np.ndarray,
    intrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Render metric 32-bit float camera-space Z-Depth (EXR RGBA) + normalized uint8 preview."""
    depth_f32 = np.zeros((height, width, 4), dtype=np.float32)
    uv_screen, z = project_vertices(vertices_3d, intrinsics)
    order = _visible_face_order(vertices_3d, faces, compute_vertex_normals(vertices_3d, faces), z)
    if len(order) == 0:
        return depth_f32, np.zeros((height, width, 3), dtype=np.uint8)

    f_z = z[faces[order]].mean(axis=1)
    z_min = float(np.percentile(f_z, 1))
    z_max = float(np.percentile(f_z, 99))
    span = max(z_max - z_min, 1e-4)

    # Rasterize normalized depth into uint16 for fast exact metric reconstruction
    canvas_u16 = np.zeros((height, width), dtype=np.uint16)
    cov_u8 = np.zeros((height, width), dtype=np.uint8)
    pts_all = np.round(uv_screen).astype(np.int32)
    vals_u16 = np.clip(np.round(((f_z - z_min) / span) * 65535.0), 1, 65535).astype(np.uint16)
    for fi, vz in zip(order, vals_u16):
        pts = pts_all[faces[fi]]
        cv2.fillConvexPoly(canvas_u16, pts, int(vz), cv2.LINE_8)
        cv2.fillConvexPoly(cov_u8, pts, 255, cv2.LINE_8)

    cov = (cov_u8 > 0).astype(np.float32)
    norm_d = np.clip(canvas_u16.astype(np.float32) / 65535.0, 0.0, 1.0)
    metric_z = (z_min + norm_d * span) * cov

    depth_f32[:, :, 0] = metric_z
    depth_f32[:, :, 1] = metric_z
    depth_f32[:, :, 2] = metric_z
    depth_f32[:, :, 3] = cov

    # Preview: nearer surface brighter (classic VFX Z-depth preview)
    inv_prev = np.clip((1.0 - norm_d) * 255.0 * cov, 0, 255).astype(np.uint8)
    preview_u8 = np.stack([inv_prev, inv_prev, inv_prev], axis=-1)
    return depth_f32, preview_u8


def render_contact_sheet(
    frames_rgb: list[np.ndarray],
    start_frame: int = 0,
    stride: int = 1,
    cols: int = 4,
    cell_size: int = 256,
) -> np.ndarray:
    if not frames_rgb:
        return np.zeros((cell_size, cell_size, 3), dtype=np.uint8)
    step = max(1, int(stride))
    picked = [(start_frame + i, frames_rgb[i]) for i in range(0, len(frames_rgb), step)]
    cols = max(1, min(int(cols), len(picked)))
    rows = int(math.ceil(len(picked) / cols))
    sheet = np.full((rows * cell_size, cols * cell_size, 3), (18, 20, 26), dtype=np.uint8)
    for k, (fnum, img) in enumerate(picked):
        r, c = divmod(k, cols)
        tile = cv2.resize(img, (cell_size, cell_size), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (6, 6), (92, 30), (10, 12, 18), -1)
        cv2.putText(tile, f"F{fnum:04d}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (90, 255, 160), 1, cv2.LINE_AA)
        y0, x0 = r * cell_size, c * cell_size
        sheet[y0 : y0 + cell_size, x0 : x0 + cell_size] = tile
    return sheet


def save_pass_frame(
    frame_rgb: np.ndarray,
    out_dir: str,
    stem: str,
    frame_num: int,
    fmt: str = "exr",
    alpha_channel: Optional[np.ndarray] = None,
) -> str:
    """Save a pass frame as a TRUE float32 RGBA OpenEXR or TRUE 4-channel RGBA PNG."""
    os.makedirs(out_dir, exist_ok=True)
    ext = "exr" if fmt.lower() == "exr" else "png"
    out_path = os.path.join(out_dir, f"{stem}.{frame_num:04d}.{ext}")
    h, w = frame_rgb.shape[:2]

    if alpha_channel is not None:
        a = alpha_channel[:, :, 0] if alpha_channel.ndim == 3 else alpha_channel
        a_u8 = np.clip(a, 0, 255).astype(np.uint8) if a.dtype == np.uint8 else np.clip(a * 255.0, 0, 255).astype(np.uint8)
    else:
        a_u8 = np.full((h, w), 255, dtype=np.uint8)

    if ext == "exr":
        rgba_f = np.zeros((h, w, 4), dtype=np.float32)
        rgba_f[:, :, :3] = frame_rgb.astype(np.float32) / 255.0 if frame_rgb.dtype == np.uint8 else frame_rgb.astype(np.float32)
        rgba_f[:, :, 3] = a_u8.astype(np.float32) / 255.0
        _write_exr_float32_rgba(out_path, rgba_f)
    else:
        bgra = cv2.cvtColor(frame_rgb.astype(np.uint8), cv2.COLOR_RGB2BGRA)
        bgra[:, :, 3] = a_u8
        cv2.imwrite(out_path, bgra)
    return os.path.abspath(out_path)


def export_mesh_obj(output_path: str, vertices_3d: np.ndarray, faces: np.ndarray) -> str:
    """Export crash-safe Wavefront OBJ with vertex normals (vn), locked UVs (vt), and named part groups (g)."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    v = np.asarray(vertices_3d, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    vn = compute_vertex_normals(v, f)
    vt = compute_locked_uvs(v)
    part_info = _get_cached_part_info(v, f)
    face_labels = part_info["face_labels"]

    # Group faces by semantic name so Nuke ReadGeo, Blender, Maya & Unreal import clean named sub-meshes
    groups: dict[str, list[int]] = {}
    for fi, lbl in enumerate(face_labels):
        groups.setdefault(lbl, []).append(fi)

    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write("# Q-Spider GNM v7.4 — Nuke/Blender/Maya/Unreal compatible OBJ (with vn, vt, g)\n")
        for p in v:
            fh.write(f"v {float(p[0]):.6f} {float(p[1]):.6f} {float(p[2]):.6f}\n")
        for uv_p in vt:
            fh.write(f"vt {float(uv_p[0]):.6f} {float(uv_p[1]):.6f}\n")
        for n_p in vn:
            fh.write(f"vn {float(n_p[0]):.6f} {float(n_p[1]):.6f} {float(n_p[2]):.6f}\n")
        for g_name, f_indices in groups.items():
            fh.write(f"g {g_name}\n")
            for fi in f_indices:
                a, b, c = int(f[fi, 0]) + 1, int(f[fi, 1]) + 1, int(f[fi, 2]) + 1
                fh.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
    return os.path.abspath(output_path)


def export_pc2_cache(
    output_path: str,
    verts_sequence: list[np.ndarray],
    start_frame: float = 0.0,
    sample_rate: float = 1.0,
) -> str:
    """Export a single-file binary Point Cache 2 (.pc2) animation for Blender, Maya, 3ds Max & Houdini.

    Pair `<shot>_head_rest.obj` with `<shot>_head.pc2` using Blender's `Mesh Cache` modifier
    so the entire sequence plays smoothly on ONE head object instead of stacking 100 static OBJs.
    """
    import struct
    if not verts_sequence:
        raise ValueError("verts_sequence is empty")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    num_samples = len(verts_sequence)
    num_points = int(verts_sequence[0].shape[0])
    with open(output_path, "wb") as fh:
        # Standard PC2 header (32 bytes): 12-byte magic + int32 version + int32 numPoints + float32 startFrame + float32 sampleRate + int32 numSamples
        fh.write(struct.pack("<12siiffi", b"POINTCACHE2\x00", 1, num_points, float(start_frame), float(sample_rate), num_samples))
        for verts in verts_sequence:
            v = np.ascontiguousarray(verts, dtype=np.float32)
            if v.shape != (num_points, 3):
                raise ValueError(f"PC2 vertex shape mismatch: {v.shape} vs ({num_points}, 3)")
            fh.write(v.tobytes())
    return os.path.abspath(output_path)


def export_blender_pc2_loader(
    output_path: str,
    obj_filename: str,
    pc2_filename: str,
    fps: float = 24.0,
    start_frame: int = 1,
) -> str:
    """Write a one-click Blender Python script that loads the single rest OBJ + PC2 cache onto the timeline."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    script = f'''"""One-click Q-Spider GNM Blender Loader (single animated head, zero stacked OBJs).

How to use in Blender:
  1. Open the Scripting tab -> Open -> select this file.
  2. Click Run Script (▶).
  3. Press Spacebar to play the full animated 3D face performance!
"""
import os
import bpy

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
OBJ_PATH = os.path.join(BASE_DIR, "{obj_filename}")
PC2_PATH = os.path.join(BASE_DIR, "{pc2_filename}")
START_FRAME = {int(start_frame)}
FPS = {round(float(fps), 3)}

bpy.context.scene.render.fps = int(round(FPS))
bpy.context.scene.frame_start = START_FRAME

before = set(bpy.data.objects)
if hasattr(bpy.ops.wm, "obj_import"):
    bpy.ops.wm.obj_import(filepath=OBJ_PATH)
else:
    bpy.ops.import_scene.obj(filepath=OBJ_PATH)
after = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]

if not after:
    raise RuntimeError(f"No mesh imported from {{OBJ_PATH}}")

head = after[0]
head.name = "QSpider_GNM_Head"
mod = head.modifiers.new(name="GNM_PC2_Animation", type="MESH_CACHE")
mod.cache_format = "PC2"
mod.filepath = PC2_PATH
mod.frame_start = float(START_FRAME)
mod.time_mode = "FRAME"
mod.forward_axis = "POS_Y"
mod.up_axis = "POS_Z"
bpy.ops.object.shade_smooth()
print(f"[Q-Spider GNM] Loaded animated head: {{head.name}} with PC2 cache {{PC2_PATH}}")
'''
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(script)
    return os.path.abspath(output_path)


def transcode_to_h264(mp4_path: str) -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not os.path.isfile(mp4_path):
        return mp4_path
    tmp_out = mp4_path + ".h264.mp4"
    cmd = [
        ffmpeg, "-y", "-i", mp4_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        "-movflags", "+faststart", "-loglevel", "error", tmp_out,
    ]
    try:
        res = subprocess.run(cmd, timeout=90, check=False)
        if res.returncode == 0 and os.path.isfile(tmp_out) and os.path.getsize(tmp_out) > 100:
            os.replace(tmp_out, mp4_path)
    except Exception:
        if os.path.isfile(tmp_out):
            os.remove(tmp_out)
    return mp4_path
