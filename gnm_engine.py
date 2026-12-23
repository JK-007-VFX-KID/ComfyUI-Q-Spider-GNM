"""Core inference engine for ComfyUI-GNM-Prediction v4.0 STUDIO.

Key v4 fix:
- Projects GNM Head vertices using the EXACT image-space pinhole intrinsics
  used during GMR inference (instead of mismatched generic crop defaults),
  keeping the 3D mesh locked onto the actor's eyes, nose, and lips.
- Separates `solve_sequence` from `render/export` so artists can adjust
  identity, expression strength, smoothing, and alignment before exporting.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import cv2
import numpy as np


@dataclass
class GNMBundle:
    landmark_preset: str = "edge_xxs"
    gmr_preset: str = "vit_large"
    detector_type: str = "iterative"
    remote_source: str = "HTTP"
    cache_dir: Optional[str] = None
    custom_glr_dir: Optional[str] = None
    custom_gmr_dir: Optional[str] = None
    enable_fitter: bool = False
    enable_openxr: bool = True
    accelerator: str = "gpu"

    landmark_model: Any = None
    gmr_model: Any = None
    gnm_model: Any = None
    openxr_gnm: Any = None
    openxr_conversion: Any = None
    detector: Any = None
    expression_names: Optional[list[str]] = None

    def ensure_loaded(self) -> None:
        if self.landmark_model is not None and self.gmr_model is not None:
            return

        from gnm.prediction.models import catalog
        from gnm.prediction.predictors import gmr, landmarks
        from gnm.prediction.predictors.detectors import (
            iterative_detector,
            sliding_window_detector,
        )
        from gnm.shape import gnm_numpy

        source_map = {
            "HTTP": gnm_numpy.GNMRemoteSource.HTTP,
            "HUGGING_FACE": gnm_numpy.GNMRemoteSource.HUGGING_FACE,
            "KAGGLE": gnm_numpy.GNMRemoteSource.KAGGLE,
        }
        remote_source = source_map.get(self.remote_source.upper(), gnm_numpy.GNMRemoteSource.HTTP)
        cache_kwargs: dict[str, Any] = {}
        if self.cache_dir and self.cache_dir.strip():
            cache_kwargs["cache_dir"] = self.cache_dir.strip()

        accel_mode = (self.accelerator or "auto").strip().lower()
        accel_kw: dict[str, Any] = {"accelerator": accel_mode} if accel_mode in ("gpu", "cpu") else {}

        if self.landmark_model is None:
            print(f"[GNM-STUDIO] Loading GLR ({self.landmark_preset}) | accelerator={accel_mode}...", flush=True)
            if self.custom_glr_dir and os.path.isdir(self.custom_glr_dir):
                try:
                    self.landmark_model = landmarks.LandmarkModel.from_custom_dir(self.custom_glr_dir, **accel_kw)
                except TypeError:
                    self.landmark_model = landmarks.LandmarkModel.from_custom_dir(self.custom_glr_dir)
            else:
                glr_enum = (
                    catalog.LandmarkModelPreset.EDGE_XXS
                    if self.landmark_preset == "edge_xxs"
                    else catalog.LandmarkModelPreset.VIT_LARGE
                )
                try:
                    self.landmark_model = landmarks.LandmarkModel.from_remote(
                        version=gnm_numpy.GNMMajorVersion.V4,
                        variant=gnm_numpy.GNMVariant.HEAD,
                        preset=glr_enum,
                        source=remote_source,
                        **cache_kwargs,
                        **accel_kw,
                    )
                except Exception as exc:
                    print(f"[GNM-STUDIO] GLR accelerator={accel_mode} failed ({exc}); falling back to auto...", flush=True)
                    self.landmark_model = landmarks.LandmarkModel.from_remote(
                        version=gnm_numpy.GNMMajorVersion.V4,
                        variant=gnm_numpy.GNMVariant.HEAD,
                        preset=glr_enum,
                        source=remote_source,
                        **cache_kwargs,
                    )

        if self.detector is None:
            if self.detector_type == "sliding_window":
                self.detector = sliding_window_detector.SlidingWindowDetector(model=self.landmark_model)
            else:
                self.detector = iterative_detector.IterativeDetector(model=self.landmark_model)

        if self.gmr_model is None:
            print(f"[GNM-STUDIO] Loading GMR ({self.gmr_preset}) | accelerator={accel_mode}...", flush=True)
            if self.custom_gmr_dir and os.path.isdir(self.custom_gmr_dir):
                try:
                    self.gmr_model = gmr.GMRModel.from_custom_dir(
                        self.custom_gmr_dir, signature="inference_with_camera_to_image", **accel_kw
                    )
                except TypeError:
                    self.gmr_model = gmr.GMRModel.from_custom_dir(
                        self.custom_gmr_dir, signature="inference_with_camera_to_image"
                    )
            else:
                try:
                    self.gmr_model = gmr.GMRModel.from_remote(
                        version=gnm_numpy.GNMMajorVersion.V4,
                        variant=gnm_numpy.GNMVariant.HEAD,
                        preset=catalog.GMRModelPreset.VIT_LARGE,
                        signature="inference_with_camera_to_image",
                        source=remote_source,
                        **cache_kwargs,
                        **accel_kw,
                    )
                except Exception as exc:
                    print(f"[GNM-STUDIO] GMR accelerator={accel_mode} failed ({exc}); falling back to auto...", flush=True)
                    self.gmr_model = gmr.GMRModel.from_remote(
                        version=gnm_numpy.GNMMajorVersion.V4,
                        variant=gnm_numpy.GNMVariant.HEAD,
                        preset=catalog.GMRModelPreset.VIT_LARGE,
                        signature="inference_with_camera_to_image",
                        source=remote_source,
                        **cache_kwargs,
                    )

        if self.gnm_model is None:
            print("[GNM-STUDIO] Loading GNM v4 Head shape model...", flush=True)
            self.gnm_model = gnm_numpy.GNM.from_remote(
                version=gnm_numpy.GNMMajorVersion.V4,
                variant=gnm_numpy.GNMVariant.HEAD,
                source=remote_source,
                **cache_kwargs,
            )

        if self.enable_openxr and self.openxr_conversion is None:
            print("[GNM-STUDIO] Loading OpenXR v4 Expression Mapper...", flush=True)
            from gnm.shape.conversion.openxr import openxr_conversion

            self.openxr_conversion = openxr_conversion.OpenXRConversion.from_remote(
                gnm_numpy.GNMMajorVersion.V4
            )
            try:
                self.openxr_gnm = gnm_numpy.GNM.from_remote(
                    version=gnm_numpy.GNMMajorVersion.V4,
                    variant=gnm_numpy.GNMVariant.OPENXR_HEAD,
                    source=remote_source,
                    **cache_kwargs,
                )
                self.expression_names = list(self.openxr_gnm.expression_names)
            except Exception:
                self.expression_names = None
        print("[GNM-STUDIO] All models ready.", flush=True)


def release_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def iter_video_chunks(
    video_path: str,
    chunk_size: int = 24,
    start_frame: int = 0,
    end_frame: int = 0,
    frame_stride: int = 1,
) -> tuple[dict[str, Any], Iterator[tuple[int, list[np.ndarray]]]]:
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Input video not found: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    first_f = max(0, int(start_frame))
    last_f = int(end_frame) if end_frame > 0 else total_raw - 1
    est_total = max(1, (max(0, last_f - first_f) // max(1, frame_stride)) + 1)
    meta = {"fps": fps, "width": width, "height": height, "total_frames": est_total}

    def _gen() -> Iterator[tuple[int, list[np.ndarray]]]:
        chunk: list[np.ndarray] = []
        chunk_start = 0
        raw_idx = first_f
        kept_idx = 0
        try:
            if first_f > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, first_f)
            while True:
                if end_frame > 0 and raw_idx > end_frame:
                    break
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if (raw_idx - first_f) % max(1, frame_stride) == 0:
                    if not chunk:
                        chunk_start = kept_idx
                    chunk.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                    kept_idx += 1
                    if len(chunk) >= max(1, chunk_size):
                        yield chunk_start, chunk
                        chunk = []
                raw_idx += 1
            if chunk:
                yield chunk_start, chunk
        finally:
            cap.release()

    return meta, _gen()


def smooth_box(
    prev_box: Optional[tuple[float, float, float, float]],
    new_box: tuple[float, float, float, float],
    alpha: float = 0.4,
) -> tuple[float, float, float, float]:
    if prev_box is None:
        return new_box
    return tuple(alpha * n + (1.0 - alpha) * p for p, n in zip(prev_box, new_box))  # type: ignore[return-value]


def crop_and_resize_frame(
    frame_rgb: np.ndarray,
    box: tuple[float, float, float, float],
    padding: float,
    target_size: int,
) -> tuple[np.ndarray, dict[str, float]]:
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(max(x2 - x1, y2 - y1) * (1.0 + padding * 2.0), 64.0)

    sx1 = int(round(cx - side * 0.5))
    sy1 = int(round(cy - side * 0.5))
    sx2 = sx1 + int(round(side))
    sy2 = sy1 + int(round(side))

    pad_l, pad_t = max(0, -sx1), max(0, -sy1)
    pad_r, pad_b = max(0, sx2 - w), max(0, sy2 - h)
    padded = (
        cv2.copyMakeBorder(frame_rgb, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        if any((pad_l, pad_t, pad_r, pad_b))
        else frame_rgb
    )
    crop = padded[sy1 + pad_t : sy2 + pad_t, sx1 + pad_l : sx2 + pad_l]
    resized = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)
    scale = target_size / float(max(1, sx2 - sx1))
    return resized, {
        "sx1": float(sx1),
        "sy1": float(sy1),
        "side": float(sx2 - sx1),
        "scale": scale,
        "target_size": float(target_size),
    }


def _extract_intrinsics_matrix(pinhole_obj: Any, width: int, height: int) -> np.ndarray:
    """Safely extract the exact 3x3 camera_to_image matrix from GNM PinholeIntrinsics."""
    for attr in ("camera_to_image", "matrix", "K", "intrinsics_matrix"):
        if hasattr(pinhole_obj, attr):
            val = getattr(pinhole_obj, attr)
            arr = np.asarray(val() if callable(val) else val, dtype=np.float32)
            if arr.ndim == 3 and arr.shape[1:] == (3, 3):
                return arr[0].copy()
            if arr.shape == (3, 3):
                return arr.copy()
    # Exact fallback matching GMR's square pinhole convention
    focal = float(max(width, height))
    return np.array(
        [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def get_mesh_faces(gnm_model: Any) -> np.ndarray:
    for attr in ("faces", "triangles", "face_indices", "tri_indices"):
        if hasattr(gnm_model, attr):
            arr = np.asarray(getattr(gnm_model, attr), dtype=np.int32)
            if arr.ndim == 2 and arr.shape[1] == 3:
                return arr
    raise AttributeError("Could not locate triangle face indices on the loaded GNM model.")


def _detect_boxes_fast(detector: Any, frame_rgb: np.ndarray, max_dim: int = 512) -> list[tuple[float, float, float, float]]:
    """Run face detection on a <=512px proxy and map boxes back to full-res coords (~15x faster on HD/4K)."""
    h, w = frame_rgb.shape[:2]
    m = max(h, w)
    if m > max_dim:
        sc = max_dim / float(m)
        proxy = cv2.resize(frame_rgb, (max(64, int(round(w * sc))), max(64, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
        inv = 1.0 / sc
    else:
        proxy = frame_rgb
        inv = 1.0
    boxes = detector.predict_from_image(proxy)
    out = []
    for b in boxes:
        if hasattr(b, "left"):
            out.append((float(b.left) * inv, float(b.top) * inv, float(b.right) * inv, float(b.bottom) * inv))
        else:
            arr = np.asarray(b, dtype=np.float32).reshape(-1)
            out.append((float(arr[0]) * inv, float(arr[1]) * inv, float(arr[2]) * inv, float(arr[3]) * inv))
    return out


def solve_chunk(
    bundle: GNMBundle,
    frames_rgb: list[np.ndarray],
    auto_crop: bool = False,
    crop_padding: float = 0.35,
    output_resolution: int = 512,
    prev_box: Optional[tuple[float, float, float, float]] = None,
    on_frame_done: Optional[Any] = None,
) -> tuple[list[dict[str, Any]], Optional[tuple[float, float, float, float]]]:
    """Run GLR + GMR on a chunk and return raw editable per-frame GNM parameters."""
    from gnm.prediction.predictors.core import camera

    bundle.ensure_loaded()
    faces = get_mesh_faces(bundle.gnm_model)
    records: list[dict[str, Any]] = []

    for frame_rgb in frames_rgb:
        h, w = frame_rgb.shape[:2]
        raw_boxes = _detect_boxes_fast(bundle.detector, frame_rgb, max_dim=512)
        if len(raw_boxes) == 0:
            if prev_box is not None:
                box_tuple = prev_box
            else:
                side = min(w, h) * 0.8
                box_tuple = (
                    w * 0.5 - side * 0.5, h * 0.5 - side * 0.5,
                    w * 0.5 + side * 0.5, h * 0.5 + side * 0.5,
                )
        else:
            box_tuple = smooth_box(prev_box, raw_boxes[0], alpha=0.18)
            prev_box = box_tuple

        if auto_crop:
            work_img, xform = crop_and_resize_frame(frame_rgb, box_tuple, crop_padding, output_resolution)
        else:
            scale = output_resolution / float(max(w, h))
            new_w, new_h = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
            work_img = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            xform = {
                "sx1": 0.0, "sy1": 0.0, "side": float(max(w, h)),
                "scale": scale, "target_size": float(output_resolution),
            }

        wh, ww = work_img.shape[:2]
        # Reuse already-cropped work_img box only when not auto-cropped; skip duplicate full detect pass
        roi_glr = None
        roi_gmr = None
        if not auto_crop and len(raw_boxes) > 0:
            sc = xform["scale"]
            bx = raw_boxes[0]
            try:
                from gnm.prediction.predictors.core import bounding_box
                bb = bounding_box.BoundingBox(left=bx[0]*sc, top=bx[1]*sc, right=bx[2]*sc, bottom=bx[3]*sc)
                roi_glr = bundle.landmark_model.roi_from_box(bb)
                roi_gmr = bundle.gmr_model.roi_from_box(bb)
            except Exception:
                roi_glr = None
                roi_gmr = None

        lm_pred = bundle.landmark_model.predict_from_image(work_img, roi=roi_glr)
        coords = np.asarray(lm_pred.image_coordinates[0], dtype=np.float32)
        sigmas = np.asarray(lm_pred.image_sigmas[0], dtype=np.float32)

        intrinsics_obj = camera.PinholeIntrinsics.from_image_sizes([(ww, wh)])
        if roi_gmr is None:
            # Build exact ROI from GLR 2D landmarks (free & tighter than a 2nd detector pass!)
            if len(coords) > 10:
                x0, y0 = float(np.percentile(coords[:, 0], 1)), float(np.percentile(coords[:, 1], 1))
                x1, y1 = float(np.percentile(coords[:, 0], 99)), float(np.percentile(coords[:, 1], 99))
            else:
                x0, y0, x1, y1 = 0.0, 0.0, float(ww), float(wh)
            # Clamp to valid image bounds with slight breathing room
            pad = 0.08 * max(x1 - x0, y1 - y0, 16.0)
            x0, y0 = max(0.0, x0 - pad), max(0.0, y0 - pad)
            x1, y1 = min(float(ww), x1 + pad), min(float(wh), y1 + pad)
            try:
                from gnm.prediction.predictors.core import bounding_box
                bb_lm = bounding_box.BoundingBox(left=x0, top=y0, right=x1, bottom=y1)
                roi_gmr = bundle.gmr_model.roi_from_box(bb_lm)
            except Exception:
                # Fallback: construct ROI directly via detector on tiny 512px work_img
                w_boxes = bundle.detector.predict_from_image(work_img)
                if len(w_boxes) > 0:
                    roi_gmr = bundle.gmr_model.roi_from_box(w_boxes[0])
                else:
                    raise RuntimeError("Could not derive GMR ROI for frame (no face landmarks or box).")

        gmr_pred = bundle.gmr_model.predict_from_rois(
            [work_img], [roi_gmr], camera_to_image=intrinsics_obj.crop([roi_gmr])
        )

        k_mat = _extract_intrinsics_matrix(intrinsics_obj, ww, wh)

        records.append(
            {
                "work_img": work_img,
                "transform": xform,
                "landmarks_2d": coords,
                "sigmas": sigmas,
                "identity": np.asarray(gmr_pred.identity[0], dtype=np.float32),
                "expression": np.asarray(gmr_pred.expression[0], dtype=np.float32),
                "rotations": np.asarray(gmr_pred.rotations[0], dtype=np.float32),
                "translation": np.asarray(gmr_pred.translation[0], dtype=np.float32),
                "intrinsics": k_mat,
                "faces": faces,
            }
        )
        if on_frame_done is not None:
            on_frame_done(len(records))

    return records, prev_box




def _axis_angle_to_quat(rotvec: np.ndarray) -> np.ndarray:
    """Convert 3D axis-angle vector (radians) to unit quaternion (w, x, y, z)."""
    rv = np.asarray(rotvec, dtype=np.float64)
    theta = float(np.linalg.norm(rv))
    if theta < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = rv / theta
    half = 0.5 * theta
    s = np.sin(half)
    return np.array([np.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def _quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to shortest 3D axis-angle vector (radians)."""
    qn = np.asarray(q, dtype=np.float64)
    nrm = float(np.linalg.norm(qn))
    if nrm < 1e-10:
        return np.zeros(3, dtype=np.float32)
    qn = qn / nrm
    if qn[0] < 0.0:
        qn = -qn
    w = float(np.clip(qn[0], -1.0, 1.0))
    sin_half = float(np.linalg.norm(qn[1:]))
    if sin_half < 1e-8:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * np.arctan2(sin_half, w)
    return ((qn[1:] / sin_half) * angle).astype(np.float32)


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation with antipodal hemisphere lock (prevents 180° flips)."""
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-10)
    b = b / max(float(np.linalg.norm(b)), 1e-10)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + t * (b - a)
        return out / max(float(np.linalg.norm(out)), 1e-10)
    theta0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin0 = np.sin(theta0)
    s0 = np.sin((1.0 - t) * theta0) / sin0
    s1 = np.sin(t * theta0) / sin0
    return (s0 * a + s1 * b)


def _stabilize_rotations_slerp(rots: np.ndarray, alpha: float, max_jump_deg: float = 55.0) -> np.ndarray:
    """Stabilize (N, J, 3) axis-angle sequence using quaternion SLERP + flip-outlier guard."""
    out = rots.copy()
    n, num_j, _ = out.shape
    max_cos = float(np.cos(np.deg2rad(max_jump_deg) * 0.5))
    for j in range(num_j):
        q_prev = _axis_angle_to_quat(out[0, j])
        out[0, j] = _quat_to_axis_angle(q_prev)
        for i in range(1, n):
            q_cur = _axis_angle_to_quat(out[i, j])
            if float(np.dot(q_prev, q_cur)) < 0.0:
                q_cur = -q_cur
            # If a single frame jumps beyond max_jump_deg (GMR 180° flip), strongly damp toward prev
            dot = float(np.clip(np.dot(q_prev, q_cur), -1.0, 1.0))
            eff_alpha = min(alpha, 0.12) if dot < max_cos else alpha
            q_sm = _quat_slerp(q_prev, q_cur, eff_alpha)
            out[i, j] = _quat_to_axis_angle(q_sm)
            q_prev = q_sm
    return out



def _euler_matrix_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Build 3x3 rotation matrix R = Rz(rz) @ Ry(ry) @ Rx(rx) matching JS Live Fit."""
    ax, ay, az = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return rz @ ry @ rx


def _apply_euler_pivot(verts: np.ndarray, rx_deg: float, ry_deg: float, rz_deg: float, pivot: np.ndarray) -> np.ndarray:
    if abs(rx_deg) < 1e-5 and abs(ry_deg) < 1e-5 and abs(rz_deg) < 1e-5:
        return verts
    r_mat = _euler_matrix_xyz(rx_deg, ry_deg, rz_deg)
    return ((verts - pivot[None, :]) @ r_mat.T) + pivot[None, :]


def _fit_pose_to_landmarks_robust(
    verts_base: np.ndarray,
    k_init: np.ndarray,
    landmarks_2d: np.ndarray,
    sigmas: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Robust 3D-to-2D landmark alignment (Huber weighted) solving scale, rotation, and translation.

    Uses SciPy least_squares on corresponding silhouette/face anchor points projected from the
    current 3D mesh to GLR's 2D landmarks, refining focal scale, pitch/yaw/roll, and XY shift
    without distorting the face or drifting under beard/shadow outliers.
    """
    if landmarks_2d is None or len(landmarks_2d) < 20:
        return verts_base, k_init.copy(), {"rx": 0.0, "ry": 0.0, "rz": 0.0, "scale": 1.0, "dx": 0.0, "dy": 0.0}

    lm = np.asarray(landmarks_2d, dtype=np.float32)
    # Confidence weights from GLR sigmas (lower sigma -> higher weight)
    if sigmas is not None and len(sigmas) == len(lm):
        sig = np.asarray(sigmas, dtype=np.float32)
        if sig.ndim == 2:
            sig = np.mean(sig, axis=1)
        sig = np.clip(sig, 0.5, 50.0)
        w_lm = 1.0 / sig
        w_lm = w_lm / max(float(np.median(w_lm)), 1e-5)
        w_lm = np.clip(w_lm, 0.15, 3.0)
    else:
        w_lm = np.ones(len(lm), dtype=np.float32)

    # Filter extreme outlier landmarks (e.g., shadowed jawline noise)
    valid = np.isfinite(lm[:, 0]) & np.isfinite(lm[:, 1]) & (w_lm > 0.1)
    if int(valid.sum()) < 16:
        return verts_base, k_init.copy(), {"rx": 0.0, "ry": 0.0, "rz": 0.0, "scale": 1.0, "dx": 0.0, "dy": 0.0}
    lm_v = lm[valid]
    w_v = w_lm[valid]

    # Sample ~180 representative front-facing 3D vertices for fast nearest-neighbor fitting
    pivot = np.mean(verts_base, axis=0).astype(np.float32)
    z_med = float(np.median(verts_base[:, 2]))
    front_idx = np.where(verts_base[:, 2] <= z_med + 0.04)[0]
    if len(front_idx) < 80:
        front_idx = np.arange(len(verts_base))
    step = max(1, len(front_idx) // 220)
    sample_v = verts_base[front_idx[::step]].astype(np.float32)

    fx0, fy0 = float(k_init[0, 0]), float(k_init[1, 1])
    cx0, cy0 = float(k_init[0, 2]), float(k_init[1, 2])

    def _proj(v3: np.ndarray, scale: float, dx: float, dy: float) -> np.ndarray:
        zs = np.where(np.abs(v3[:, 2]) < 1e-4, 1e-4, v3[:, 2])
        u = (fx0 * scale) * (v3[:, 0] / zs) + (cx0 + dx)
        v = (fy0 * scale) * (v3[:, 1] / zs) + (cy0 + dy)
        return np.stack([u, v], axis=1)

    # Initial bbox lock so ICP/landmark fit starts close to the face
    p0 = _proj(sample_v, 1.0, 0.0, 0.0)
    lm_min, lm_max = np.percentile(lm_v, 3, axis=0), np.percentile(lm_v, 97, axis=0)
    p_min, p_max = np.percentile(p0, 3, axis=0), np.percentile(p0, 97, axis=0)
    lm_span = float(max(lm_max[0] - lm_min[0], lm_max[1] - lm_min[1], 10.0))
    p_span = float(max(p_max[0] - p_min[0], p_max[1] - p_min[1], 10.0))
    # Use tight 1.06 scale factor (prevents oversized head relative to GLR landmarks)
    init_scale = float(np.clip((lm_span * 1.06) / p_span, 0.60, 1.75))
    p1 = _proj(sample_v, init_scale, 0.0, 0.0)
    p1_c = 0.5 * (np.percentile(p1, 3, axis=0) + np.percentile(p1, 97, axis=0))
    lm_c = 0.5 * (lm_min + lm_max)
    init_dx = float(lm_c[0] - p1_c[0])
    init_dy = float(lm_c[1] - p1_c[1])

    # Try fast 2-iteration ICP refinement using SciPy least_squares with Huber robust loss
    best_x = np.array([init_scale, 0.0, 0.0, 0.0, init_dx, init_dy], dtype=np.float64)
    try:
        from scipy.optimize import least_squares
        from scipy.spatial import cKDTree

        tree = cKDTree(sample_v[:, :2])  # fallback unused; we match in 2D screen space
        lm_tree = cKDTree(lm_v)

        for _it in range(2):
            v_cur = _apply_euler_pivot(sample_v, float(best_x[1]), float(best_x[2]), float(best_x[3]), pivot)
            uv_cur = _proj(v_cur, float(best_x[0]), float(best_x[4]), float(best_x[5]))
            dists, nn_idx = lm_tree.query(uv_cur, k=1)
            # Keep tight inlier correspondences only (ignore beard/shadow outliers)
            max_d = max(12.0, float(np.percentile(dists, 75)) * 1.4)
            keep = dists <= max_d
            if int(keep.sum()) < 20:
                break
            sv_k = sample_v[keep]
            tgt_k = lm_v[nn_idx[keep]]
            wt_k = np.sqrt(w_v[nn_idx[keep]])[:, None]

            def _res(x: np.ndarray) -> np.ndarray:
                vr = _apply_euler_pivot(sv_k, float(x[1]), float(x[2]), float(x[3]), pivot)
                uv = _proj(vr, float(x[0]), float(x[4]), float(x[5]))
                return ((uv - tgt_k) * wt_k).reshape(-1)

            sol = least_squares(
                _res,
                best_x,
                bounds=(
                    [0.55, -18.0, -22.0, -15.0, -180.0, -180.0],
                    [1.85,  18.0,  22.0,  15.0,  180.0,  180.0],
                ),
                loss="huber",
                f_scale=3.5,
                max_nfev=18,
            )
            best_x = sol.x
    except Exception:
        pass

    scale_f, rx_f, ry_f, rz_f, dx_f, dy_f = [float(v) for v in best_x]
    verts_fit = _apply_euler_pivot(verts_base, rx_f, ry_f, rz_f, pivot)
    k_fit = k_init.copy()
    k_fit[0, 0] *= scale_f
    k_fit[1, 1] *= scale_f
    k_fit[0, 2] += dx_f
    k_fit[1, 2] += dy_f
    return verts_fit, k_fit, {"rx": rx_f, "ry": ry_f, "rz": rz_f, "scale": scale_f, "dx": dx_f, "dy": dy_f}

def save_identity_profile(output_path: str, identity_vec: np.ndarray, meta: Optional[dict[str, Any]] = None) -> str:
    """Save a Hero Actor Identity profile (.gnm_id JSON) for locking skull proportions across shots."""
    import json, time
    if not output_path or not output_path.strip():
        id_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".gnm_identities")
        os.makedirs(id_dir, exist_ok=True)
        output_path = os.path.join(id_dir, f"actor_{int(time.time())}.gnm_id")
    else:
        output_path = output_path.strip()
        if not output_path.lower().endswith(".gnm_id"):
            output_path += ".gnm_id"
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    vec = np.asarray(identity_vec, dtype=np.float32).reshape(-1)
    payload = {
        "format": "gnm_identity_v1",
        "dim": int(vec.shape[0]),
        "identity": vec.tolist(),
        "meta": meta or {},
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"[GNM-ID] Saved hero identity profile ({vec.shape[0]}D) -> {output_path}", flush=True)
    return output_path


def load_identity_profile(profile_path: str) -> np.ndarray:
    """Load a saved Hero Actor Identity profile (.gnm_id JSON) as float32 vector."""
    import json
    p = (profile_path or "").strip()
    if not p or not os.path.isfile(p):
        raise FileNotFoundError(f"Identity profile not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        payload = json.load(f)
    vec = np.asarray(payload["identity"], dtype=np.float32).reshape(-1)
    print(f"[GNM-ID] Loaded hero identity profile ({vec.shape[0]}D) <- {p}", flush=True)
    return vec


def evaluate_sequence(
    bundle: GNMBundle,
    records: list[dict[str, Any]],
    lock_shared_identity: bool = True,
    expression_strength: float = 1.0,
    temporal_smooth: float = 0.0,
    focal_scale: float = 1.0,
    tx_offset_px: float = 0.0,
    ty_offset_px: float = 0.0,
    z_offset: float = 0.0,
    jaw_bias: float = 0.0,
    smooth_openxr: bool = True,
    auto_align_to_landmarks: bool = True,
    fit_mode: str = "3d_landmark_fit",
    rot_x_deg: float = 0.0,
    rot_y_deg: float = 0.0,
    rot_z_deg: float = 0.0,
    override_identity: Optional[np.ndarray] = None,
) -> list[dict[str, Any]]:
    """Apply artist adjustments, optional landmark-centroid alignment, and evaluate vertices + OpenXR."""
    if not records:
        return []
    bundle.ensure_loaded()

    n = len(records)
    def _sq_rec(arr: Any, target_ndim: int) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        while a.ndim > target_ndim and 1 in a.shape[:-1]:
            sq_i = next(i for i, d in enumerate(a.shape[:-1]) if d == 1)
            a = np.squeeze(a, axis=sq_i)
        return a

    ids = np.stack([_sq_rec(r["identity"], 1) for r in records], axis=0)
    exprs = np.stack([_sq_rec(r["expression"], 1) for r in records], axis=0) * float(expression_strength)
    rots = np.stack([_sq_rec(r["rotations"], 2) for r in records], axis=0)
    trans = np.stack([_sq_rec(r["translation"], 1) for r in records], axis=0)

    if override_identity is not None:
        ov = np.asarray(override_identity, dtype=np.float32).reshape(1, -1)
        if ov.shape[1] == ids.shape[1]:
            ids = np.repeat(ov, n, axis=0)
            print(f"[GNM-ID] Locked hero actor identity across all {n} frames.", flush=True)
        else:
            print(f"[GNM-ID] Warning: identity dim mismatch ({ov.shape[1]} vs {ids.shape[1]}), ignoring override.", flush=True)
    elif lock_shared_identity and n > 1:
        mean_id = np.median(ids, axis=0, keepdims=True)
        ids = np.repeat(mean_id, n, axis=0)

    is_official = all(bool(r.get("is_official_fitted")) for r in records)
    if is_official:
        print(
            "[GNM-OFFICIAL] Preserving exact Google FirstOrderFitter pose, camera & expressions "
            "(skipping heuristic auto_centroid_2d & causal EMA lag).",
            flush=True,
        )

    if (not is_official) and n > 1 and temporal_smooth > 0.0:
        a = float(np.clip(1.0 - temporal_smooth, 0.05, 1.0))
        if rots.ndim == 3:
            rots = _stabilize_rotations_slerp(rots, alpha=a, max_jump_deg=55.0)
        for i in range(1, n):
            exprs[i] = a * exprs[i] + (1.0 - a) * exprs[i - 1]
            trans[i] = a * trans[i] + (1.0 - a) * trans[i - 1]

    # OpenXR 68 blendshape conversion
    if bundle.enable_openxr and bundle.openxr_conversion is not None:
        oxr_seq = bundle.openxr_conversion.pca_to_openxr(exprs)
        if smooth_openxr:
            try:
                from gnm.shape.conversion.openxr.pca_to_openxr.postprocessing import (
                    animation_signal_postprocessor,
                )
                pps = [
                    animation_signal_postprocessor.SelectiveSmoothingPostprocessor(),
                    animation_signal_postprocessor.TonguePostprocessor(),
                    animation_signal_postprocessor.EyeWinkPostprocessor(),
                ]
                out = []
                for fp in oxr_seq:
                    arr = np.asarray(fp, dtype=np.float32)
                    for pp in pps:
                        arr = pp.postprocess(arr)
                    out.append(np.clip(arr, 0.0, 1.0))
                oxr_seq = np.stack(out, axis=0)
            except Exception:
                pass
    else:
        oxr_seq = np.zeros((n, 68), dtype=np.float32)

    if jaw_bias != 0.0 and oxr_seq.shape[1] > 24:
        oxr_seq[:, 24] = np.clip(oxr_seq[:, 24] + float(jaw_bias), 0.0, 1.0)

    evaluated: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        # Evaluate baseline vertices at z_offset=0
        t_base = trans[i].copy()
        verts_raw = np.asarray(
            bundle.gnm_model(
                identity=ids[i],
                expression=exprs[i],
                rotations=rots[i],
                translation=t_base,
            ),
            dtype=np.float32,
        )

        k_auto = rec["intrinsics"].copy()
        verts_base = verts_raw
        eff_mode = "gmr_raw" if is_official else (fit_mode if auto_align_to_landmarks else "gmr_raw")

        if eff_mode == "3d_landmark_fit" and len(rec["landmarks_2d"]) > 20:
            v_fit, k_fit, fit_p = _fit_pose_to_landmarks_robust(
                verts_raw, k_auto, rec["landmarks_2d"], rec.get("sigmas")
            )
            # Temporal EMA smoothing on fitted scale/rotation/shift to prevent frame-to-frame jitter
            if i == 0:
                _prev_fit = dict(fit_p)
            else:
                sm_a = float(np.clip(1.0 - temporal_smooth, 0.15, 0.85))
                for k_name in ("rx", "ry", "rz", "scale", "dx", "dy"):
                    _prev_fit[k_name] = sm_a * fit_p[k_name] + (1.0 - sm_a) * _prev_fit[k_name]
            pivot_raw = np.mean(verts_raw, axis=0).astype(np.float32)
            verts_base = _apply_euler_pivot(
                verts_raw, _prev_fit["rx"], _prev_fit["ry"], _prev_fit["rz"], pivot_raw
            )
            k_auto = rec["intrinsics"].copy()
            k_auto[0, 0] *= float(_prev_fit["scale"])
            k_auto[1, 1] *= float(_prev_fit["scale"])
            k_auto[0, 2] += float(_prev_fit["dx"])
            k_auto[1, 2] += float(_prev_fit["dy"])
        elif eff_mode == "auto_centroid_2d" and len(rec["landmarks_2d"]) > 20:
            lm = rec["landmarks_2d"]
            lm_min, lm_max = np.percentile(lm, 3, axis=0), np.percentile(lm, 97, axis=0)
            lm_center = 0.5 * (lm_min + lm_max)
            lm_span = float(max(lm_max[0] - lm_min[0], lm_max[1] - lm_min[1], 10.0))

            z_safe = np.where(np.abs(verts_base[:, 2]) < 1e-5, 1e-5, verts_base[:, 2])
            u = k_auto[0, 0] * (verts_base[:, 0] / z_safe) + k_auto[0, 2]
            v = k_auto[1, 1] * (verts_base[:, 1] / z_safe) + k_auto[1, 2]
            uv_min = np.array([np.percentile(u, 3), np.percentile(v, 3)], dtype=np.float32)
            uv_max = np.array([np.percentile(u, 97), np.percentile(v, 97)], dtype=np.float32)
            mesh_span = float(max(uv_max[0] - uv_min[0], uv_max[1] - uv_min[1], 10.0))

            raw_ratio = float(np.clip((lm_span * 1.06) / mesh_span, 0.55, 1.85))
            if i == 0:
                _prev_ratio = raw_ratio
            else:
                _prev_ratio = 0.20 * raw_ratio + 0.80 * _prev_ratio
            k_auto[0, 0] *= float(_prev_ratio)
            k_auto[1, 1] *= float(_prev_ratio)

            u2 = k_auto[0, 0] * (verts_base[:, 0] / z_safe) + k_auto[0, 2]
            v2 = k_auto[1, 1] * (verts_base[:, 1] / z_safe) + k_auto[1, 2]
            new_center = np.array(
                [0.5 * (np.percentile(u2, 3) + np.percentile(u2, 97)),
                 0.5 * (np.percentile(v2, 3) + np.percentile(v2, 97))],
                dtype=np.float32,
            )
            raw_shift = lm_center - new_center
            if i == 0:
                _prev_shift = raw_shift
            else:
                _prev_shift = 0.25 * raw_shift + 0.75 * _prev_shift
            k_auto[0, 2] += float(_prev_shift[0])
            k_auto[1, 2] += float(_prev_shift[1])

        # Compute pivot around fitted head centroid for clean live pitch/yaw/roll rotation
        pivot_3d = np.mean(verts_base, axis=0).astype(np.float32)

        # Apply artist overrides AFTER fitting so all Live Fit sliders respond identically in Python & JS
        verts = _apply_euler_pivot(verts_base, float(rot_x_deg), float(rot_y_deg), float(rot_z_deg), pivot_3d)
        t_cur = t_base.copy()
        t_cur[2] += float(z_offset)
        verts = verts.copy()
        verts[:, 2] += float(z_offset)

        k_adj = k_auto.copy()
        k_adj[0, 0] *= float(focal_scale)
        k_adj[1, 1] *= float(focal_scale)
        k_adj[0, 2] += float(tx_offset_px)
        k_adj[1, 2] += float(ty_offset_px)

        ev = dict(rec)
        ev["identity"] = ids[i]
        ev["expression"] = exprs[i]
        ev["rotations"] = rots[i]
        ev["translation"] = t_cur
        ev["intrinsics"] = k_adj
        ev["intrinsics_base"] = k_auto
        ev["pivot_3d"] = pivot_3d
        ev["vertices_3d"] = verts
        ev["vertices_base"] = verts_base
        ev["openxr_68"] = np.asarray(oxr_seq[i], dtype=np.float32)
        evaluated.append(ev)

    return evaluated
