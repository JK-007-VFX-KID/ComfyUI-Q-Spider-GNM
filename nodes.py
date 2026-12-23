"""ComfyUI-Q-Spider-GNM v0.1 nodes.

Complete studio VFX facial performance pipeline:
1. GNMModelLoader       — loads & caches GLR, GMR, GNM v4 Head, OpenXR v4
2. GNMPlateLoader       — OpenEXR sequence, MP4/MOV video, or direct IMAGE wire
3. GNMSolveSequence     — solves GLR + GMR once -> editable GNM_SEQUENCE
4. GNMAdjustFit         — live alignment, expression, smoothing + ALL-FRAME scrubber + contact sheet
4b. GNMExpressionEditor — 68-channel OpenXR Expression Editor (region gains + overrides) & Peak Finder
5. GNMExportShot        — per-render ON/OFF toggles + shot subfolders + EXR/PNG + Part-ID + H.264
6. GNMVideoFileCompare  — disk-streamed H.264 HTML5 wipe/side-by-side player
7. GNMExportSummary     — summary readout of every generated folder & file
"""

from __future__ import annotations

import json
import time
import os
import shutil
from typing import Any, Optional

import cv2
import numpy as np

from .exr_loader import (
    apply_colorspace_to_uint8,
    iter_exr_sequence_chunks,
    read_frame_rgb_float,
    resolve_sequence_files,
)
from .export_utils import (
    apply_expression_edits,
    build_shot_folders,
    classify_openxr_region,
    export_crop_transform_json,
    export_openxr_csv,
    export_openxr_json,
    find_peak_frame,
    resolve_channel_names,
)
from .gnm_engine import (
    GNMBundle,
    evaluate_sequence,
    iter_video_chunks,
    load_identity_profile,
    save_identity_profile,
    release_memory,
    solve_chunk,
)
from .official_fitter import run_official_video_fitter
from . import mesh_renderer as _mr
from .mesh_renderer import (
    export_mesh_obj,
    render_contact_sheet,
    render_head_mask,
    render_landmarks_overlay,
    render_normal_map,
    render_part_id_map,
    render_solid_mesh,
    render_wireframe,
    save_pass_frame,
    transcode_to_h264,
)

try:
    import comfy.utils  # type: ignore
    import folder_paths  # type: ignore
    import torch  # type: ignore
    from aiohttp import web  # type: ignore
    from server import PromptServer  # type: ignore
except ImportError:  # pragma: no cover
    comfy = None
    folder_paths = None
    torch = None
    web = None
    PromptServer = None

_ROUTES_REGISTERED = False


def register_routes() -> None:
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED or PromptServer is None or web is None:
        return
    try:
        server = PromptServer.instance
        if server is None:
            return

        @server.routes.get("/gnm_pro/video")
        async def stream_gnm_video(request: Any) -> Any:
            fp = request.query.get("path", "")
            if not fp or not os.path.isfile(fp):
                return web.Response(status=404, text="Video not found")
            if os.path.splitext(fp)[1].lower() not in (".mp4", ".mov", ".webm", ".mkv"):
                return web.Response(status=403, text="Unsupported format")
            return web.FileResponse(path=fp)

        @server.routes.get("/gnm_pro/livefit")
        async def stream_gnm_livefit(request: Any) -> Any:
            fn = os.path.basename(request.query.get("file", ""))
            if not fn or os.path.splitext(fn)[1].lower() not in (".bin", ".jpg", ".jpeg", ".png"):
                return web.Response(status=403, text="Unsupported livefit file")
            base = folder_paths.get_temp_directory() if folder_paths is not None else os.path.abspath("./temp")
            fp = os.path.join(base, "gnm_v5_livefit", fn)
            if not os.path.isfile(fp):
                return web.Response(status=404, text="Livefit asset not found")
            return web.FileResponse(path=fp)

        @server.routes.get("/gnm_pro/vault_versions")
        async def list_gnm_vault_versions(request: Any) -> Any:
            shot_root = (request.query.get("shot_root") or "").strip()
            shot_name = (request.query.get("shot_name") or "sh010_face").strip()
            vault_dir_ov = (request.query.get("vault_dir") or "").strip()
            shot_safe = _safe_token(shot_name, "sh010_face")
            vdir = _resolve_vault_dir(shot_root, shot_name, vault_dir_ov)
            versions = []
            if os.path.isdir(vdir):
                prefix = f"{shot_safe}_"
                for fn in sorted(os.listdir(vdir)):
                    if fn.startswith(prefix) and fn.endswith(".qsp"):
                        ver = fn[len(prefix):-4]
                        fp = os.path.join(vdir, fn)
                        sz_mb = round(os.path.getsize(fp) / (1024.0 * 1024.0), 2)
                        versions.append({"version": ver, "size_mb": sz_mb, "path": fp})
            return web.json_response({"vault_dir": vdir, "shot_name": shot_safe, "versions": versions})

        _ROUTES_REGISTERED = True
    except Exception:
        pass


def _default_output_root() -> str:
    if folder_paths is not None:
        return os.path.join(folder_paths.get_output_directory(), "gnm_studio")
    return os.path.abspath("./output/gnm_studio")


def _temp_preview_dir(subfolder: str = "gnm_v5_preview") -> str:
    if folder_paths is not None:
        base = folder_paths.get_temp_directory()
    else:
        base = os.path.abspath("./temp")
    out = os.path.join(base, subfolder)
    if os.path.isdir(out):
        shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    return out


def _to_tensor(frames_rgb: list[np.ndarray]) -> Any:
    arr = np.stack(frames_rgb, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(arr) if torch is not None else arr


def _image_tensor_to_uint8_list(tensor: Any) -> list[np.ndarray]:
    arr = tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)
    if arr.ndim == 3:
        arr = arr[None, ...]
    arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    return [arr[i] for i in range(arr.shape[0])]


def _render_preview_mode(rec: dict[str, Any], mode: str, mask_feather_px: int = 4) -> np.ndarray:
    work = rec["work_img"]
    h, w = work.shape[:2]
    if mode == "solid_blue":
        return render_solid_mesh(work, rec["vertices_3d"], rec["faces"], rec["intrinsics"], alpha=0.82)
    if mode == "wireframe":
        return render_wireframe(work, rec["vertices_3d"], rec["faces"], rec["intrinsics"])
    if mode == "landmarks":
        return render_landmarks_overlay(work, rec["landmarks_2d"], sigmas=rec["sigmas"])
    if mode == "normals":
        return render_normal_map(h, w, rec["vertices_3d"], rec["faces"], rec["intrinsics"])
    if mode == "mask":
        return render_head_mask(h, w, rec["vertices_3d"], rec["faces"], rec["intrinsics"], feather_px=mask_feather_px)
    if mode == "part_id":
        return render_part_id_map(h, w, rec["vertices_3d"], rec["faces"], rec["intrinsics"], landmarks_2d=rec["landmarks_2d"])
    # default: fit_plus_landmarks
    solid = render_solid_mesh(work, rec["vertices_3d"], rec["faces"], rec["intrinsics"], alpha=0.68)
    return render_landmarks_overlay(solid, rec["landmarks_2d"], sigmas=rec["sigmas"], alpha=0.85)


class _IncrementalVideoWriter:
    def __init__(self, path: str, fps: float, size: tuple[int, int]) -> None:
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, float(fps)), size)

    def write_rgb(self, frame_rgb: np.ndarray) -> None:
        self._writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

    def close(self, h264: bool = True) -> str:
        self._writer.release()
        return transcode_to_h264(self.path) if h264 else self.path


class GNMModelLoader:
    CATEGORY = "Q-Spider GNM"
    FUNCTION = "load_models"
    RETURN_TYPES = ("GNM_BUNDLE",)
    RETURN_NAMES = ("gnm_bundle",)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "landmark_preset": (["edge_xxs", "vit_large"], {"default": "edge_xxs"}),
                "gmr_preset": (["vit_large"], {"default": "vit_large"}),
                "detector_type": (["iterative", "sliding_window"], {"default": "iterative"}),
                "remote_source": (["HTTP", "HUGGING_FACE", "KAGGLE"], {"default": "HTTP"}),
                "enable_openxr": ("BOOLEAN", {"default": True}),
                "accelerator": (["gpu", "cpu", "auto"], {"default": "gpu"}),
            },
            "optional": {
                "cache_dir": ("STRING", {"default": "", "multiline": False}),
                "custom_glr_dir": ("STRING", {"default": "", "multiline": False}),
                "custom_gmr_dir": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def load_models(self, landmark_preset, gmr_preset, detector_type, remote_source, enable_openxr, accelerator="gpu", cache_dir="", custom_glr_dir="", custom_gmr_dir=""):
        return (GNMBundle(
            landmark_preset=landmark_preset, gmr_preset=gmr_preset,
            detector_type=detector_type, remote_source=remote_source,
            cache_dir=cache_dir or None, custom_glr_dir=custom_glr_dir or None,
            custom_gmr_dir=custom_gmr_dir or None, enable_openxr=enable_openxr,
            accelerator=accelerator,
        ),)


class GNMPlateLoader:
    CATEGORY = "Q-Spider GNM"
    FUNCTION = "load_plate"
    RETURN_TYPES = ("GNM_PLATE", "IMAGE", "STRING")
    RETURN_NAMES = ("gnm_plate", "preview_frame", "plate_info")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "input_path": ("STRING", {"default": "", "multiline": False}),
                "input_mode": (["auto", "exr_sequence", "video_file", "image_wire"], {"default": "auto"}),
                "exr_colorspace": (["acescg_to_srgb", "linear_to_srgb", "srgb_passthrough"], {"default": "acescg_to_srgb"}),
                "exposure_stops": ("FLOAT", {"default": 0.0, "min": -6.0, "max": 6.0, "step": 0.1}),
                "sequence_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5}),
                "start_frame": ("INT", {"default": 1001, "min": 0, "max": 999999, "step": 1}),
                "end_frame": ("INT", {"default": 0, "min": 0, "max": 999999, "step": 1}),
                "frame_stride": ("INT", {"default": 1, "min": 1, "max": 10, "step": 1}),
            },
            "optional": {"images": ("IMAGE",)},
        }

    def load_plate(self, input_path, input_mode, exr_colorspace, exposure_stops, sequence_fps, start_frame, end_frame, frame_stride, images=None):
        mode = input_mode
        if mode == "auto":
            if images is not None and not (input_path or "").strip():
                mode = "image_wire"
            else:
                low = (input_path or "").lower()
                mode = "exr_sequence" if (os.path.isdir(input_path) or any(t in low for t in ("%", "#", "*", ".exr", ".tif", ".tiff", ".png"))) else "video_file"

        if mode == "image_wire":
            if images is None:
                raise ValueError("input_mode is 'image_wire' but no IMAGE input is connected.")
            frames = _image_tensor_to_uint8_list(images)
            h, w = frames[0].shape[:2]
            plate = {"mode": "image_wire", "frames": frames, "fps": float(sequence_fps), "start_frame": int(start_frame), "width": w, "height": h, "total_frames": len(frames), "source": "IMAGE_wire"}
            return plate, _to_tensor([frames[0]]), f"IMAGE wire | {w}x{h} | {len(frames)} frames"

        if mode == "exr_sequence":
            files = resolve_sequence_files(input_path, start_frame, end_frame, frame_stride)
            first = apply_colorspace_to_uint8(read_frame_rgb_float(files[0]), exr_colorspace, exposure_stops)
            h, w = first.shape[:2]
            plate = {
                "mode": "exr_sequence", "input_path": input_path, "colorspace": exr_colorspace,
                "exposure_stops": float(exposure_stops), "fps": float(sequence_fps) / float(max(1, frame_stride)),
                "start_frame": int(start_frame), "end_frame": int(end_frame), "frame_stride": int(frame_stride),
                "width": w, "height": h, "total_frames": len(files), "source": input_path,
            }
            return plate, _to_tensor([first]), f"EXR/Seq | {w}x{h} | {len(files)} frames | {exr_colorspace}"

        meta, gen = iter_video_chunks(input_path, chunk_size=1, start_frame=start_frame, end_frame=end_frame, frame_stride=frame_stride)
        _, first_chunk = next(gen)
        plate = {
            "mode": "video_file", "input_path": input_path, "fps": float(meta["fps"]) / float(max(1, frame_stride)),
            "start_frame": int(start_frame), "end_frame": int(end_frame), "frame_stride": int(frame_stride),
            "width": meta["width"], "height": meta["height"], "total_frames": meta["total_frames"], "source": input_path,
        }
        return plate, _to_tensor([first_chunk[0]]), f"Video | {meta['width']}x{meta['height']} | ~{meta['total_frames']} frames"


class GNMSolveSequence:
    """Runs GLR + GMR once and caches editable GNM parameters for fast adjustment."""

    CATEGORY = "Q-Spider GNM"
    FUNCTION = "solve"
    RETURN_TYPES = ("GNM_SEQUENCE", "GNM_BUNDLE")
    RETURN_NAMES = ("gnm_sequence", "gnm_bundle")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "gnm_bundle": ("GNM_BUNDLE",),
                "gnm_plate": ("GNM_PLATE",),
                "auto_crop": ("BOOLEAN", {"default": False}),
                "crop_padding": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 1.5, "step": 0.05}),
                "output_resolution": ("INT", {"default": 512, "min": 256, "max": 2048, "step": 64}),
                "chunk_size": ("INT", {"default": 24, "min": 1, "max": 256, "step": 1}),
            },
            "optional": {
                "solver_backend": (["official_jax_fitter", "fast_per_frame"], {"default": "official_jax_fitter"}),
                "jax_quality": (["balanced", "fast_preview", "full_official"], {"default": "balanced"}),
                "use_disk_cache": ("BOOLEAN", {"default": True}),
            },
        }

    def solve(self, gnm_bundle, gnm_plate, auto_crop, crop_padding, output_resolution, chunk_size, solver_backend="official_jax_fitter", jax_quality="balanced", use_disk_cache=True):
        mode = gnm_plate["mode"]
        total_est = int(gnm_plate.get("total_frames") or 1)
        pbar = comfy.utils.ProgressBar(total_est) if comfy is not None else None

        if mode == "image_wire":
            frames = gnm_plate["frames"]
            def _wire_iter():
                for i in range(0, len(frames), max(1, chunk_size)):
                    yield i, frames[i : i + max(1, chunk_size)]
            chunk_iter = _wire_iter()
        elif mode == "exr_sequence":
            _, chunk_iter = iter_exr_sequence_chunks(
                gnm_plate["input_path"], chunk_size, gnm_plate["start_frame"],
                gnm_plate["end_frame"], gnm_plate["frame_stride"],
                gnm_plate["colorspace"], gnm_plate["exposure_stops"], gnm_plate["fps"],
            )
        else:
            _, chunk_iter = iter_video_chunks(
                gnm_plate["input_path"], chunk_size, gnm_plate["start_frame"],
                gnm_plate["end_frame"], gnm_plate["frame_stride"],
            )

        all_records: list[dict[str, Any]] = []
        if solver_backend == "official_jax_fitter":
            all_frames: list[np.ndarray] = []
            for _start, chunk_rgb in chunk_iter:
                all_frames.extend(chunk_rgb)
            if pbar is not None:
                pbar.update(max(1, len(all_frames) // 4))
            all_records = run_official_video_fitter(
                bundle=gnm_bundle,
                frames_rgb=all_frames,
                fps=float(gnm_plate["fps"]),
                max_dim=int(output_resolution),
                fit_quality=str(jax_quality),
                use_disk_cache=bool(use_disk_cache),
            )
            del all_frames
            release_memory()
            if pbar is not None:
                pbar.update(total_est)
        else:
            prev_box = None
            for _start, chunk_rgb in chunk_iter:
                print(f"[GNM-DIRECTOR] Solving chunk at frame {len(all_records)} ({len(chunk_rgb)} frames)...", flush=True)
                frame_counter = {"done": len(all_records)}
                def _tick(_k: int) -> None:
                    frame_counter["done"] += 1
                    if pbar is not None:
                        pbar.update(1)
                    print(f"[GNM-SPEED] Solved frame {frame_counter['done']}/{total_est}", flush=True)

                recs, prev_box = solve_chunk(
                    gnm_bundle, chunk_rgb, auto_crop, crop_padding, output_resolution, prev_box, on_frame_done=_tick
                )
                all_records.extend(recs)
                del chunk_rgb
                release_memory()

        seq = {
            "records": all_records,
            "fps": float(gnm_plate["fps"]),
            "start_frame": int(gnm_plate.get("start_frame", 0)),
            "source_width": int(gnm_plate["width"]),
            "source_height": int(gnm_plate["height"]),
            "source": gnm_plate.get("source", ""),
            "plate_meta": {
                "mode": gnm_plate.get("mode", ""),
                "input_path": gnm_plate.get("input_path", ""),
                "start_frame": int(gnm_plate.get("start_frame", 0)),
                "end_frame": int(gnm_plate.get("end_frame", -1)),
                "frame_stride": int(gnm_plate.get("frame_stride", 1)),
                "colorspace": gnm_plate.get("colorspace", "linear_to_srgb"),
                "exposure_stops": float(gnm_plate.get("exposure_stops", 0.0)),
                "fps": float(gnm_plate.get("fps", 24.0)),
            },
        }
        print(f"[GNM-DIRECTOR] Solve complete: {len(all_records)} frames ready.", flush=True)
        return (seq, gnm_bundle)



def _safe_token(text: str, fallback: str) -> str:
    s = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in (text or "")).strip("_")
    return s or fallback


def _resolve_vault_dir(shot_root_dir: str = "", shot_name: str = "sh010_face", vault_dir_override: str = "") -> str:
    """Store .qsp solves directly inside the shot folder: <shot_root>/<shot_name>/vault/."""
    if vault_dir_override and vault_dir_override.strip():
        return os.path.abspath(vault_dir_override.strip())
    root = shot_root_dir.strip() if (shot_root_dir and shot_root_dir.strip()) else _default_output_root()
    shot_safe = _safe_token(shot_name, "sh010_face")
    return os.path.join(os.path.abspath(root), shot_safe, "vault")


def _default_vault_dir() -> str:
    return _resolve_vault_dir()


def _list_vault_versions(vdir: str, shot_safe: str) -> list[str]:
    if not os.path.isdir(vdir):
        return []
    prefix = f"{shot_safe}_"
    found = []
    for fn in os.listdir(vdir):
        if fn.startswith(prefix) and fn.endswith(".qsp"):
            found.append(fn[len(prefix):-4])
    return sorted(found)


class GNMSolveVault:
    """Permanent versioned .qsp vault stored inside <shot_root>/<shot_name>/vault/ (sits between Node 3 and Node 4)."""

    CATEGORY = "Q-Spider GNM"
    FUNCTION = "vault_op"
    RETURN_TYPES = ("GNM_SEQUENCE", "STRING", "STRING")
    RETURN_NAMES = ("gnm_sequence", "vault_path", "vault_status")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "shot_root_dir": ("STRING", {"default": "", "multiline": False}),
                "shot_name": ("STRING", {"default": "sh010_face"}),
                "version_tag": ("STRING", {"default": "v001_001"}),
                "mode": (["auto_save_or_load", "save_version", "load_version"], {"default": "auto_save_or_load"}),
            },
            "optional": {
                "gnm_sequence": ("GNM_SEQUENCE",),
                "vault_dir": ("STRING", {"default": ""}),
            },
        }

    def vault_op(self, shot_root_dir="", shot_name="sh010_face", version_tag="v001_001", mode="auto_save_or_load", gnm_sequence=None, vault_dir=""):
        import pickle

        vdir = _resolve_vault_dir(shot_root_dir, shot_name, vault_dir)
        os.makedirs(vdir, exist_ok=True)
        shot_safe = _safe_token(shot_name, "sh010_face")
        ver_safe = _safe_token(version_tag, "v001_001")
        qsp_path = os.path.join(vdir, f"{shot_safe}_{ver_safe}.qsp")

        def _payload(state: str, msg: str, n_frames: int = 0, size_mb: float = 0.0):
            versions = _list_vault_versions(vdir, shot_safe)
            return {
                "gnm_vault": [{
                    "state": state,          # "loaded" | "saved" | "missing"
                    "shot_root_dir": shot_root_dir or "",
                    "shot_name": shot_safe,
                    "version_tag": ver_safe,
                    "frames": int(n_frames),
                    "size_mb": round(float(size_mb), 2),
                    "vault_dir": vdir,
                    "vault_path": qsp_path,
                    "message": msg,
                    "versions": versions[-30:],
                }]
            }

        def _do_load():
            with open(qsp_path, "rb") as f:
                data = pickle.load(f)
            if not isinstance(data, dict) or "records" not in data:
                raise ValueError(f"Invalid Q-Spider Vault file: {qsp_path}")
            sz_mb = os.path.getsize(qsp_path) / (1024.0 * 1024.0)
            n_f = len(data.get("records", []))
            status = f"LOADED · {ver_safe} · {n_f} frames · {sz_mb:.1f} MB"
            print(f"[Q-Spider Vault] {status} <- {qsp_path}", flush=True)
            return data, status, n_f, sz_mb

        def _do_save(seq):
            tmp_path = qsp_path + ".tmp"
            with open(tmp_path, "wb") as f:
                pickle.dump(seq, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, qsp_path)
            sz_mb = os.path.getsize(qsp_path) / (1024.0 * 1024.0)
            n_f = len(seq.get("records", []))
            status = f"SAVED · {ver_safe} · {n_f} frames · {sz_mb:.1f} MB"
            print(f"[Q-Spider Vault] {status} -> {qsp_path}", flush=True)
            return seq, status, n_f, sz_mb

        if mode == "load_version":
            if os.path.isfile(qsp_path):
                data, status, n_f, sz_mb = _do_load()
                return {"ui": _payload("loaded", status, n_f, sz_mb), "result": (data, qsp_path, status)}
            if gnm_sequence is not None:
                avail = _list_vault_versions(vdir, shot_safe)
                status = f"MISSING {ver_safe} (available: {', '.join(avail) or 'none'}) — passed input through"
                return {"ui": _payload("missing", status, len(gnm_sequence.get("records", [])), 0.0), "result": (gnm_sequence, qsp_path, status)}
            avail = _list_vault_versions(vdir, shot_safe)
            raise FileNotFoundError(
                f"[Q-Spider Vault] Version not found: {qsp_path} (available for {shot_safe}: {', '.join(avail) or 'none'})"
            )

        if mode == "save_version":
            if gnm_sequence is None:
                raise ValueError("[Q-Spider Vault] save_version requires gnm_sequence connected from Node 3.")
            data, status, n_f, sz_mb = _do_save(gnm_sequence)
            return {"ui": _payload("saved", status, n_f, sz_mb), "result": (data, qsp_path, status)}

        # auto_save_or_load: load existing .qsp immediately (~0.2s), else save incoming solve permanently
        if os.path.isfile(qsp_path):
            data, status, n_f, sz_mb = _do_load()
            return {"ui": _payload("loaded", status, n_f, sz_mb), "result": (data, qsp_path, status)}
        if gnm_sequence is not None:
            data, status, n_f, sz_mb = _do_save(gnm_sequence)
            return {"ui": _payload("saved", status, n_f, sz_mb), "result": (data, qsp_path, status)}
        avail = _list_vault_versions(vdir, shot_safe)
        raise FileNotFoundError(
            f"[Q-Spider Vault] No saved vault at {qsp_path} and no gnm_sequence connected. "
            f"(available for {shot_safe}: {', '.join(avail) or 'none'})"
        )

class GNMAdjustFit:
    """Adjustment space with single-frame fit, ALL-FRAME in-node scrubber & contact sheet."""

    CATEGORY = "Q-Spider GNM"
    FUNCTION = "adjust"
    RETURN_TYPES = ("GNM_EVALUATED", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("gnm_evaluated", "preview_fit_frame", "preview_all_frames", "contact_sheet")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "gnm_sequence": ("GNM_SEQUENCE",),
                "gnm_bundle": ("GNM_BUNDLE",),
                "auto_align_to_landmarks": ("BOOLEAN", {"default": True}),
                "fit_mode": (["auto_centroid_2d", "gmr_raw", "3d_landmark_fit"], {"default": "auto_centroid_2d"}),
                "lock_shared_identity": ("BOOLEAN", {"default": True}),
                "expression_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "temporal_smooth": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 0.95, "step": 0.05}),
                "focal_scale": ("FLOAT", {"default": 1.0, "min": 0.4, "max": 2.5, "step": 0.02}),
                "tx_offset_px": ("FLOAT", {"default": 0.0, "min": -300.0, "max": 300.0, "step": 1.0}),
                "ty_offset_px": ("FLOAT", {"default": 0.0, "min": -300.0, "max": 300.0, "step": 1.0}),
                "z_offset": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01}),
                "rot_x_deg": ("FLOAT", {"default": 0.0, "min": -45.0, "max": 45.0, "step": 0.5}),
                "rot_y_deg": ("FLOAT", {"default": 0.0, "min": -45.0, "max": 45.0, "step": 0.5}),
                "rot_z_deg": ("FLOAT", {"default": 0.0, "min": -45.0, "max": 45.0, "step": 0.5}),
                "jaw_bias": ("FLOAT", {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.02}),
                "smooth_openxr": ("BOOLEAN", {"default": True}),
                "preview_mode": (["fit_plus_landmarks", "solid_blue", "wireframe", "landmarks", "normals", "mask", "part_id"], {"default": "fit_plus_landmarks"}),
                "preview_frame_idx": ("INT", {"default": 0, "min": 0, "max": 50000, "step": 1}),
                "contact_sheet_stride": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
                "build_all_frame_preview": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "identity_profile_mode": (["off", "save_from_shot", "load_and_lock"], {"default": "off"}),
                "identity_profile_path": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def adjust(
        self, gnm_sequence, gnm_bundle, auto_align_to_landmarks, lock_shared_identity,
        expression_strength, temporal_smooth, focal_scale, tx_offset_px, ty_offset_px,
        z_offset, jaw_bias, smooth_openxr, preview_mode, preview_frame_idx,
        contact_sheet_stride, build_all_frame_preview,
        fit_mode="auto_centroid_2d", rot_x_deg=0.0, rot_y_deg=0.0, rot_z_deg=0.0,
        identity_profile_mode="off", identity_profile_path="",
    ):
        is_official = bool(gnm_sequence.get("records") and gnm_sequence["records"][0].get("is_official_fitted"))
        override_id = None
        saved_id_path = ""
        if identity_profile_mode == "load_and_lock" and identity_profile_path.strip():
            override_id = load_identity_profile(identity_profile_path)
        if is_official:
            print("[GNM-OFFICIAL] Passing through official FirstOrderFitter pose & identity (no bbox heuristic).", flush=True)
        eval_recs = evaluate_sequence(
            bundle=gnm_bundle,
            records=gnm_sequence["records"],
            lock_shared_identity=False if is_official else lock_shared_identity,
            expression_strength=expression_strength,
            temporal_smooth=0.0 if is_official else temporal_smooth,
            focal_scale=focal_scale,
            tx_offset_px=tx_offset_px,
            ty_offset_px=ty_offset_px,
            z_offset=z_offset,
            jaw_bias=jaw_bias,
            smooth_openxr=smooth_openxr,
            auto_align_to_landmarks=False if is_official else auto_align_to_landmarks,
            fit_mode="gmr_raw" if is_official else fit_mode,
            rot_x_deg=rot_x_deg,
            rot_y_deg=rot_y_deg,
            rot_z_deg=rot_z_deg,
            override_identity=override_id,
        )
        if identity_profile_mode == "save_from_shot" and eval_recs:
            med_id = np.median(np.stack([r["identity"] for r in eval_recs], axis=0), axis=0)
            saved_id_path = save_identity_profile(
                identity_profile_path,
                med_id,
                meta={"source": gnm_sequence.get("source", ""), "frames": len(eval_recs)},
            )
        start_f = int(gnm_sequence.get("start_frame", 0))
        pidx = min(max(0, int(preview_frame_idx)), max(0, len(eval_recs) - 1))

        if build_all_frame_preview:
            all_prev = [_render_preview_mode(r, preview_mode) for r in eval_recs]
            fit_frame = all_prev[pidx]
            sheet = render_contact_sheet(all_prev, start_frame=start_f, stride=contact_sheet_stride, cols=4, cell_size=256)
            # Save lightweight PNG frames for browser-native instant scrubbing (zero codec issues!)
            scrubber_frames = []
            try:
                tmp_dir = _temp_preview_dir("gnm_v5_preview")
                for i, frm in enumerate(all_prev):
                    fn = f"f_{i:04d}.jpg"
                    small = cv2.resize(frm, (384, 384), interpolation=cv2.INTER_AREA) if frm.shape[0] > 384 else frm
                    cv2.imwrite(os.path.join(tmp_dir, fn), cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    scrubber_frames.append({"filename": fn, "subfolder": "gnm_v5_preview", "type": "temp", "frame": start_f + i})
            except Exception:
                scrubber_frames = []
        else:
            fit_frame = _render_preview_mode(eval_recs[pidx], preview_mode)
            all_prev = [fit_frame]
            sheet = fit_frame
            scrubber_frames = []

        # Export lightweight Live Fit snapshot (clean plates + base vertices + triangles + k_base)
        livefit_payload: dict[str, Any] = {"enabled": False}
        try:
            lf_dir = _temp_preview_dir("gnm_v5_livefit")
            faces_arr = np.ascontiguousarray(eval_recs[0]["faces"], dtype=np.int32)
            faces_fn = "faces.bin"
            faces_arr.tofile(os.path.join(lf_dir, faces_fn))

            lf_frames = []
            # Save all frames when build_all_frame_preview is enabled, otherwise just the active frame
            indices = range(len(eval_recs)) if build_all_frame_preview else [pidx]
            for i in indices:
                rec = eval_recs[i]
                work = rec["work_img"]
                fh, fw = work.shape[:2]
                p_fn = f"plate_{i:04d}.jpg"
                cv2.imwrite(
                    os.path.join(lf_dir, p_fn),
                    cv2.cvtColor(work, cv2.COLOR_RGB2BGR),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 88],
                )
                v_base = rec.get("vertices_base", rec["vertices_3d"])
                v_fn = f"verts_{i:04d}.bin"
                np.ascontiguousarray(v_base, dtype=np.float32).tofile(os.path.join(lf_dir, v_fn))

                lm_arr = np.ascontiguousarray(rec.get("landmarks_2d", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
                lm_fn = f"lm_{i:04d}.bin"
                lm_arr.tofile(os.path.join(lf_dir, lm_fn))

                k_b = rec.get("intrinsics_base", rec["intrinsics"])
                piv = rec.get("pivot_3d", np.mean(v_base, axis=0))
                lf_frames.append({
                    "frame": int(start_f + i),
                    "w": int(fw),
                    "h": int(fh),
                    "plate": p_fn,
                    "verts": v_fn,
                    "lm": lm_fn,
                    "lm_count": int(lm_arr.shape[0]) if lm_arr.ndim == 2 else 0,
                    "k_base": [float(k_b[0, 0]), float(k_b[1, 1]), float(k_b[0, 2]), float(k_b[1, 2])],
                    "pivot": [float(piv[0]), float(piv[1]), float(piv[2])],
                })

            livefit_payload = {
                "enabled": True,
                "fps": float(gnm_sequence["fps"]),
                "start_frame": start_f,
                "faces": faces_fn,
                "face_count": int(faces_arr.shape[0]),
                "vert_count": int(eval_recs[0]["vertices_3d"].shape[0]),
                "active_idx": 0 if not build_all_frame_preview else int(pidx),
                "mode": preview_mode,
                "initial": {
                    "focal_scale": float(focal_scale),
                    "z_offset": float(z_offset),
                    "tx_offset_px": float(tx_offset_px),
                    "ty_offset_px": float(ty_offset_px),
                    "rot_x_deg": float(rot_x_deg),
                    "rot_y_deg": float(rot_y_deg),
                    "rot_z_deg": float(rot_z_deg),
                },
                "frames": lf_frames,
            }
        except Exception as exc:
            print(f"[GNM-LIVEFIT] Snapshot warning: {exc}", flush=True)
            livefit_payload = {"enabled": False}

        out = {
            "records": eval_recs,
            "fps": gnm_sequence["fps"],
            "start_frame": start_f,
            "source_width": gnm_sequence["source_width"],
            "source_height": gnm_sequence["source_height"],
            "source": gnm_sequence["source"],
            "channel_names": resolve_channel_names(gnm_bundle.expression_names),
            "plate_meta": gnm_sequence.get("plate_meta", {}),
            "identity_profile_saved": saved_id_path,
        }
        return {
            "ui": {
                "gnm_scrubber": [{
                    "fps": float(gnm_sequence["fps"]),
                    "start_frame": start_f,
                    "mode": preview_mode,
                    "frames": scrubber_frames,
                }],
                "gnm_livefit": [livefit_payload],
            },
            "result": (out, _to_tensor([fit_frame]), _to_tensor(all_prev), _to_tensor([sheet])),
        }


class GNMExpressionEditor:
    """68-channel OpenXR Expression Editor (region gains + overrides JSON) & Peak Frame Finder."""

    CATEGORY = "Q-Spider GNM"
    FUNCTION = "edit_expressions"
    RETURN_TYPES = ("GNM_EVALUATED", "INT", "IMAGE", "STRING")
    RETURN_NAMES = ("gnm_evaluated", "peak_frame_idx", "peak_frame_image", "expression_report")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "gnm_evaluated": ("GNM_EVALUATED",),
                "brows_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "eyes_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "jaw_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "mouth_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "cheeks_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "nose_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "tongue_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "overall_clamp": ("FLOAT", {"default": 1.5, "min": 0.5, "max": 2.5, "step": 0.05}),
                "find_peak_mode": ([
                    "max_jaw_open", "max_smile", "max_blink", "max_brow_raise",
                    "max_frown", "max_tongue_out", "max_head_turn", "none",
                ], {"default": "max_jaw_open"}),
                "overrides_json": ("STRING", {"default": "{}", "multiline": True}),
            }
        }

    def edit_expressions(
        self, gnm_evaluated, brows_gain, eyes_gain, jaw_gain, mouth_gain,
        cheeks_gain, nose_gain, tongue_gain, overall_clamp, find_peak_mode, overrides_json,
    ):
        ch_names = resolve_channel_names(gnm_evaluated.get("channel_names"))
        region_gains = {
            "brows": float(brows_gain),
            "eyes": float(eyes_gain),
            "jaw": float(jaw_gain),
            "mouth": float(mouth_gain),
            "cheeks": float(cheeks_gain),
            "nose": float(nose_gain),
            "tongue": float(tongue_gain),
        }
        try:
            overrides = json.loads(overrides_json) if (overrides_json or "").strip() else {}
            if not isinstance(overrides, dict):
                overrides = {}
        except Exception:
            overrides = {}

        new_recs = []
        for rec in gnm_evaluated["records"]:
            nr = dict(rec)
            nr["openxr_68"] = apply_expression_edits(
                rec["openxr_68"], ch_names, region_gains, overrides, clamp_max=overall_clamp
            )
            new_recs.append(nr)

        peak_idx, peak_score, report = find_peak_frame(new_recs, find_peak_mode, ch_names)
        peak_img = _render_preview_mode(new_recs[peak_idx], "fit_plus_landmarks")

        # Build live 68-channel summary payload for the interactive slider UI
        raw_oxr = np.stack([np.asarray(r["openxr_68"], dtype=np.float32) for r in gnm_evaluated["records"]], axis=0)
        raw_peaks = raw_oxr.max(axis=0)
        all_oxr = np.stack([np.asarray(r["openxr_68"], dtype=np.float32) for r in new_recs], axis=0)
        peaks = all_oxr.max(axis=0)
        means = all_oxr.mean(axis=0)
        channels_payload = [
            {
                "name": ch_names[i],
                "region": classify_openxr_region(ch_names[i]),
                "raw_peak": round(float(raw_peaks[i]), 3),
                "peak": round(float(peaks[i]), 3),
                "mean": round(float(means[i]), 3),
                "peak_idx": int(all_oxr[:, i].argmax()),
            }
            for i in range(min(68, len(ch_names)))
        ]

        out = dict(gnm_evaluated)
        out["records"] = new_recs
        out["channel_names"] = ch_names
        # Export real 3D mesh buffers (faces + semantic RGB + per-frame verts) for interactive orbit canvas in Node 4b
        start_f_4b = int(gnm_evaluated.get("start_frame", 0))
        orbit3d_payload = None
        try:
            tmp_lf = _temp_preview_dir("gnm_v5_livefit")
            faces_0 = np.asarray(new_recs[0]["faces"], dtype=np.int32)
            verts_0 = np.asarray(new_recs[0]["vertices_3d"], dtype=np.float32)
            faces_fn = "expr_faces.bin"
            fcolors_fn = "expr_fcolors.bin"
            faces_0.tofile(os.path.join(tmp_lf, faces_fn))

            # Semantic face colors matching mesh_renderer.render_solid_mesh
            part_info = _mr._get_cached_part_info(verts_0, faces_0)
            eye_sub = _mr._classify_eye_subparts(verts_0, faces_0, part_info)
            face_labels = part_info["face_labels"]
            pal = {
                "head_skin":   (54, 152, 245),
                "eyeball_l":   (242, 245, 248),
                "eyeball_r":   (242, 245, 248),
                "sclera":      (242, 245, 248),
                "iris":        (96, 166, 208),
                "limbal":      (34, 56, 78),
                "pupil":       (16, 20, 26),
                "teeth_upper": (246, 244, 234),
                "teeth_lower": (236, 233, 222),
                "tongue":      (204, 108, 118),
                "extra":       (150, 160, 175),
            }
            fcols = np.empty((len(faces_0), 3), dtype=np.uint8)
            for fi in range(len(faces_0)):
                pkey = eye_sub.get(fi, face_labels[fi])
                fcols[fi] = pal.get(pkey, pal["head_skin"])
            fcols.tofile(os.path.join(tmp_lf, fcolors_fn))

            vert_files = []
            for i, rec_i in enumerate(new_recs):
                vfn = f"expr_verts_{i:04d}.bin"
                np.asarray(rec_i["vertices_3d"], dtype=np.float32).tofile(os.path.join(tmp_lf, vfn))
                vert_files.append(vfn)

            orbit3d_payload = {
                "faces_file": faces_fn,
                "fcolors_file": fcolors_fn,
                "vert_files": vert_files,
                "num_verts": int(verts_0.shape[0]),
                "num_faces": int(faces_0.shape[0]),
                "start_frame": start_f_4b,
                "fps": float(gnm_evaluated.get("fps", 24.0)),
                "stamp": int(time.time() * 1000) if "time" in globals() else 0,
            }
        except Exception as exc:
            print(f"[Q-Spider EXPR-3D] Orbit buffer warning: {exc}", flush=True)
            orbit3d_payload = None

        return {
            "ui": {
                "gnm_expr_editor": [{
                    "channels": channels_payload,
                    "peak_mode": find_peak_mode,
                    "peak_idx": int(peak_idx),
                    "peak_score": round(float(peak_score), 3),
                    "start_frame": start_f_4b,
                    "fps": float(gnm_evaluated.get("fps", 24.0)),
                    "region_gains": region_gains,
                    "orbit3d": orbit3d_payload,
                }]
            },
            "result": (out, int(peak_idx), _to_tensor([peak_img]), report),
        }


class GNMExportShot:
    """Studio shot exporter with individual ON/OFF toggles for every render pass."""

    CATEGORY = "Q-Spider GNM"
    FUNCTION = "export_shot"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = (
        "input_mp4", "landmarks_mp4", "wireframe_mp4", "solid_blue_mp4",
        "normals_mp4", "mask_mp4", "part_id_mp4", "shot_folder", "summary",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "gnm_evaluated": ("GNM_EVALUATED",),
                "shot_root_dir": ("STRING", {"default": "", "multiline": False}),
                "shot_name": ("STRING", {"default": "sh010_face"}),
                "pass_sequence_format": (["none_mp4_only", "exr", "png", "both_exr_and_png"], {"default": "exr"}),
                "render_bg_mode": (["overlay", "dark"], {"default": "overlay"}),
                "mask_feather_px": ("INT", {"default": 4, "min": 0, "max": 32, "step": 1}),
                # Individual ON/OFF toggles for every render pass
                "render_input_plate": ("BOOLEAN", {"default": True}),
                "render_landmarks": ("BOOLEAN", {"default": True}),
                "render_wireframe": ("BOOLEAN", {"default": True}),
                "render_solid_blue": ("BOOLEAN", {"default": True}),
                "render_normals": ("BOOLEAN", {"default": True}),
                "render_mask_alpha": ("BOOLEAN", {"default": True}),
                "render_part_id": ("BOOLEAN", {"default": True}),
                "export_solid_sequence": ("BOOLEAN", {"default": False}),
                "export_openxr_csv_json": ("BOOLEAN", {"default": True}),
                "export_obj_sequence": ("BOOLEAN", {"default": False}),
                "encode_h264_previews": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "output_resolution_mode": (["input_full_res", "solver_res"], {"default": "input_full_res"}),
                "render_uv_stmap": ("BOOLEAN", {"default": True}),
                "render_depth": ("BOOLEAN", {"default": True}),
                "version_tag": ("STRING", {"default": "v001_001"}),
            },
        }

    def export_shot(
        self, gnm_evaluated, shot_root_dir, shot_name, pass_sequence_format,
        render_bg_mode, mask_feather_px,
        render_input_plate, render_landmarks, render_wireframe, render_solid_blue,
        render_normals, render_mask_alpha, render_part_id, export_solid_sequence,
        export_openxr_csv_json, export_obj_sequence, encode_h264_previews,
        output_resolution_mode="input_full_res", render_uv_stmap=True, render_depth=True,
        version_tag="v001_001",
    ):
        root = shot_root_dir.strip() if shot_root_dir and shot_root_dir.strip() else _default_output_root()
        dirs = build_shot_folders(root, shot_name, version_tag=version_tag)
        recs = gnm_evaluated["records"]
        fps = float(gnm_evaluated["fps"])
        start_f = int(gnm_evaluated.get("start_frame", 0))
        hs, ws = recs[0]["work_img"].shape[:2]
        src_w = int(gnm_evaluated.get("source_width") or ws)
        src_h = int(gnm_evaluated.get("source_height") or hs)
        use_full_res = (output_resolution_mode == "input_full_res") and (src_w > 0 and src_h > 0)
        w, h = (src_w, src_h) if use_full_res else (ws, hs)
        plate_meta = gnm_evaluated.get("plate_meta") or {}

        # Optional lazy full-res frame reader from original plate path (zero RAM bloat!)
        def _iter_fullres_plates():
            if not use_full_res:
                return
            pm_mode = plate_meta.get("mode", "")
            pm_path = plate_meta.get("input_path", "")
            if not pm_path or not os.path.exists(pm_path):
                return
            if pm_mode == "exr_sequence":
                _, citer = iter_exr_sequence_chunks(
                    pm_path, 8, plate_meta.get("start_frame", 0),
                    plate_meta.get("end_frame", -1), plate_meta.get("frame_stride", 1),
                    plate_meta.get("colorspace", "linear_to_srgb"),
                    plate_meta.get("exposure_stops", 0.0),
                    plate_meta.get("fps", fps),
                )
            elif pm_mode in ("video", "video_file", "mp4"):
                _, citer = iter_video_chunks(
                    pm_path, 8, plate_meta.get("start_frame", 0),
                    plate_meta.get("end_frame", -1), plate_meta.get("frame_stride", 1),
                )
            else:
                return
            for _s, chunk in citer:
                for frm in chunk:
                    yield frm

        fullres_iter = _iter_fullres_plates() if use_full_res else None
        fullres_failed = False

        print(
            f"[GNM-EXPORT] Output resolution: {w}x{h} (mode={output_resolution_mode}, solver={ws}x{hs}, no crop)",
            flush=True,
        )

        # Compute locked rest-pose UV coordinates once from frame 0 (zero texture swimming!)
        locked_uvs = _mr.compute_locked_uvs(recs[0]["vertices_3d"]) if render_uv_stmap else None

        writers: dict[str, _IncrementalVideoWriter] = {}
        if render_input_plate:
            writers["input"] = _IncrementalVideoWriter(os.path.join(dirs["plates"], "input_crop.mp4"), fps, (w, h))
        if render_landmarks:
            writers["landmarks"] = _IncrementalVideoWriter(os.path.join(dirs["preview"], "landmarks_green.mp4"), fps, (w, h))
        if render_wireframe:
            writers["wireframe"] = _IncrementalVideoWriter(os.path.join(dirs["preview"], "wireframe.mp4"), fps, (w, h))
        if render_solid_blue:
            writers["solid"] = _IncrementalVideoWriter(os.path.join(dirs["preview"], "solid_blue.mp4"), fps, (w, h))
        if render_normals:
            writers["normals"] = _IncrementalVideoWriter(os.path.join(dirs["preview"], "normals.mp4"), fps, (w, h))
        if render_mask_alpha:
            writers["mask"] = _IncrementalVideoWriter(os.path.join(dirs["preview"], "mask.mp4"), fps, (w, h))
        if render_part_id:
            writers["part_id"] = _IncrementalVideoWriter(os.path.join(dirs["preview"], "part_id.mp4"), fps, (w, h))
        if render_uv_stmap:
            writers["uv_stmap"] = _IncrementalVideoWriter(os.path.join(dirs["preview"], "uv_stmap.mp4"), fps, (w, h))
        if render_depth:
            writers["depth"] = _IncrementalVideoWriter(os.path.join(dirs["preview"], "depth.mp4"), fps, (w, h))

        fmts = []
        if pass_sequence_format == "exr":
            fmts = ["exr"]
        elif pass_sequence_format == "png":
            fmts = ["png"]
        elif pass_sequence_format == "both_exr_and_png":
            fmts = ["exr", "png"]

        all_oxr, all_rot, all_tr, all_xf = [], [], [], []
        for idx, rec in enumerate(recs):
            fnum = start_f + idx
            work_s = rec["work_img"]
            rh_s, rw_s = work_s.shape[:2]

            # Exact native-resolution frame (zero crop change!)
            if use_full_res:
                frame_out = None
                if fullres_iter is not None and not fullres_failed:
                    try:
                        cand = next(fullres_iter)
                        if cand.shape[1] == w and cand.shape[0] == h:
                            frame_out = cand
                        else:
                            frame_out = cv2.resize(cand, (w, h), interpolation=cv2.INTER_LANCZOS4)
                    except StopIteration:
                        fullres_failed = True
                    except Exception:
                        fullres_failed = True
                if frame_out is None:
                    frame_out = cv2.resize(work_s, (w, h), interpolation=cv2.INTER_LANCZOS4)
                work = frame_out
                # Scale pinhole intrinsics K & 2D landmarks cleanly from solver res -> native full res
                sx = float(w) / float(max(1, rw_s))
                sy = float(h) / float(max(1, rh_s))
                k_out = np.asarray(rec["intrinsics"], dtype=np.float32).copy()
                k_out[0, 0] *= sx
                k_out[1, 1] *= sy
                k_out[0, 2] *= sx
                k_out[1, 2] *= sy
                lm_raw = rec.get("landmarks_2d")
                lm_out = (np.asarray(lm_raw, dtype=np.float32) * np.array([sx, sy], dtype=np.float32)) if (lm_raw is not None and len(lm_raw) > 0) else lm_raw
            else:
                work = work_s
                k_out = rec["intrinsics"]
                lm_out = rec.get("landmarks_2d")

            if render_input_plate:
                writers["input"].write_rgb(work)

            if render_landmarks:
                lm_img = _mr.render_landmarks_overlay(work, lm_out, sigmas=rec["sigmas"])
                writers["landmarks"].write_rgb(lm_img)

            if render_wireframe:
                wf_img = _mr.render_wireframe(work, rec["vertices_3d"], rec["faces"], k_out, bg_mode=render_bg_mode)
                writers["wireframe"].write_rgb(wf_img)

            need_alpha = render_mask_alpha or (fmts and (render_normals or render_part_id or export_solid_sequence))
            mask_img = _mr.render_head_mask(h, w, rec["vertices_3d"], rec["faces"], k_out, feather_px=mask_feather_px) if need_alpha else None

            solid_img = None
            if render_solid_blue or (export_solid_sequence and fmts):
                solid_img = _mr.render_solid_mesh(work, rec["vertices_3d"], rec["faces"], k_out, bg_mode=render_bg_mode)
                if render_solid_blue:
                    writers["solid"].write_rgb(solid_img)
                if export_solid_sequence:
                    for fmt in fmts:
                        save_pass_frame(solid_img, dirs["passes_solid"], f"{shot_name}_solid", fnum, fmt=fmt, alpha_channel=mask_img)

            if render_normals:
                norm_img = _mr.render_normal_map(h, w, rec["vertices_3d"], rec["faces"], k_out)
                writers["normals"].write_rgb(norm_img)
                for fmt in fmts:
                    save_pass_frame(norm_img, dirs["passes_normals"], f"{shot_name}_normals", fnum, fmt=fmt, alpha_channel=mask_img)

            if render_mask_alpha and mask_img is not None:
                writers["mask"].write_rgb(mask_img)
                for fmt in fmts:
                    save_pass_frame(mask_img, dirs["passes_mask"], f"{shot_name}_mask", fnum, fmt=fmt, alpha_channel=mask_img)

            if render_part_id:
                pid_img = _mr.render_part_id_map(h, w, rec["vertices_3d"], rec["faces"], k_out, landmarks_2d=lm_out)
                writers["part_id"].write_rgb(pid_img)
                for fmt in fmts:
                    save_pass_frame(pid_img, dirs["passes_part_id"], f"{shot_name}_part_id", fnum, fmt=fmt, alpha_channel=mask_img)

            if render_uv_stmap:
                st_f32, st_prev = _mr.render_uv_stmap(h, w, rec["vertices_3d"], rec["faces"], k_out, locked_uvs=locked_uvs)
                writers["uv_stmap"].write_rgb(st_prev)
                if "exr" in fmts:
                    _mr.save_float_exr(os.path.join(dirs["passes_uv_stmap"], f"{shot_name}_uv_stmap.{fnum:04d}.exr"), st_f32)
                if "png" in fmts:
                    save_pass_frame(st_prev, dirs["passes_uv_stmap"], f"{shot_name}_uv_stmap", fnum, fmt="png", alpha_channel=mask_img)

            if render_depth:
                d_f32, d_prev = _mr.render_depth_map(h, w, rec["vertices_3d"], rec["faces"], k_out)
                writers["depth"].write_rgb(d_prev)
                if "exr" in fmts:
                    _mr.save_float_exr(os.path.join(dirs["passes_depth"], f"{shot_name}_depth.{fnum:04d}.exr"), d_f32)
                if "png" in fmts:
                    save_pass_frame(d_prev, dirs["passes_depth"], f"{shot_name}_depth", fnum, fmt="png", alpha_channel=mask_img)

            if export_obj_sequence:
                export_mesh_obj(os.path.join(dirs["geo"], f"{shot_name}_head.{fnum:04d}.obj"), rec["vertices_3d"], rec["faces"])

            all_oxr.append(rec["openxr_68"].tolist())
            all_rot.append(rec["rotations"].tolist())
            all_tr.append(rec["translation"].tolist())
            all_xf.append(rec["transform"])

        paths: dict[str, str] = {}
        for k in ("input", "landmarks", "wireframe", "solid", "normals", "mask", "part_id", "uv_stmap", "depth"):
            if k in writers:
                paths[k] = writers[k].close(h264=encode_h264_previews)
            else:
                paths[k] = ""

        enabled_passes = [k for k in ("input", "landmarks", "wireframe", "solid", "normals", "mask", "part_id", "uv_stmap", "depth") if paths[k]]
        lines = [
            f"GNM v7.2 FULLRES | {w}x{h} ({output_resolution_mode}) | {len(recs)} frames ({start_f}–{start_f + len(recs) - 1}) @ {fps:.2f} fps",
            f"Shot Root: {dirs['root']}",
            f"Enabled Passes: {', '.join(enabled_passes) if enabled_passes else 'none'}",
            f"Sequence Format: {pass_sequence_format}",
        ]
        if export_openxr_csv_json:
            csv_p = export_openxr_csv(os.path.join(dirs["animation"], "openxr68.csv"), all_oxr, all_rot, all_tr, fps, gnm_evaluated.get("channel_names"), start_frame=start_f)
            json_p = export_openxr_json(os.path.join(dirs["animation"], "openxr68.json"), all_oxr, all_rot, all_tr, fps, gnm_evaluated.get("channel_names"), source_video=gnm_evaluated.get("source", ""), start_frame=start_f)
            xf_p = export_crop_transform_json(os.path.join(dirs["camera"], "crop_transform.json"), all_xf, fps, gnm_evaluated["source_width"], gnm_evaluated["source_height"], start_frame=start_f)
            lines.extend([f"OpenXR CSV: {csv_p}", f"OpenXR JSON: {json_p}", f"Crop JSON: {xf_p}"])
        if gnm_evaluated.get("identity_profile_saved"):
            lines.append(f"Saved Identity Profile: {gnm_evaluated['identity_profile_saved']}")
        if export_obj_sequence and recs:
            rest_obj_name = f"{shot_name}_head_rest.obj"
            pc2_name = f"{shot_name}_head.pc2"
            rest_obj_p = os.path.join(dirs["geo"], rest_obj_name)
            pc2_p = os.path.join(dirs["geo"], pc2_name)
            blender_py_p = os.path.join(dirs["geo"], "load_in_blender.py")
            export_mesh_obj(rest_obj_p, recs[0]["vertices_3d"], recs[0]["faces"])
            _mr.export_pc2_cache(pc2_p, [r["vertices_3d"] for r in recs], start_frame=float(start_f), sample_rate=1.0)
            _mr.export_blender_pc2_loader(blender_py_p, rest_obj_name, pc2_name, fps=fps, start_frame=start_f)
            lines.extend([
                f"OBJ Rest Mesh: {rest_obj_p}",
                f"PC2 Anim Cache (1 file for Blender/Maya!): {pc2_p}",
                f"Blender 1-Click Script: {blender_py_p}",
                f"OBJ Seq (per-frame): {dirs['geo']}",
            ])

        summary = "\n".join(lines)
        print(f"[GNM-DIRECTOR] Export complete -> {dirs['root']}", flush=True)
        return (
            paths["input"], paths["landmarks"], paths["wireframe"], paths["solid"],
            paths["normals"], paths["mask"], paths["part_id"], dirs["root"], summary,
        )


class GNMVideoPreview:
    """Simple, reliable HTML5 H.264 video preview for any exported pass MP4."""

    CATEGORY = "Q-Spider GNM"
    FUNCTION = "preview_video"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {"video_path": ("STRING", {"forceInput": True})}}

    def preview_video(self, video_path: str):
        if not video_path or not os.path.isfile(video_path):
            return {"ui": {"gnm_video": [{"url": "", "label": "Pass disabled or missing"}]}}
        from urllib.parse import quote
        return {"ui": {"gnm_video": [{
            "url": f"/gnm_pro/video?path={quote(video_path)}",
            "label": os.path.basename(video_path),
        }]}}


class GNMExportSummary:
    CATEGORY = "Q-Spider GNM"
    FUNCTION = "show_summary"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("summary",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {"summary": ("STRING", {"forceInput": True})}}

    def show_summary(self, summary: str):
        return {"ui": {"text": [summary]}, "result": (summary,)}


class GNMVideoComparer:
    """Interactive wipe-slider & 3-Up video comparer synced frame-for-frame (Q-Spider GNM)."""

    CATEGORY = "Q-Spider GNM"
    FUNCTION = "compare_videos"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "left_video_path": ("STRING", {"forceInput": True}),
                "right_video_path": ("STRING", {"forceInput": True}),
            },
            "optional": {
                "third_video_path": ("STRING", {"forceInput": True}),
                "left_label": ("STRING", {"default": "Input RGB"}),
                "right_label": ("STRING", {"default": "Overlay"}),
                "third_label": ("STRING", {"default": "Wireframe"}),
            },
        }

    def compare_videos(
        self,
        left_video_path: str,
        right_video_path: str,
        third_video_path: str = "",
        left_label: str = "Input RGB",
        right_label: str = "Overlay",
        third_label: str = "Wireframe",
    ):
        from urllib.parse import quote
        def _url(p: str) -> str:
            return f"/gnm_pro/video?path={quote(p)}" if (p and os.path.isfile(p)) else ""
        return {
            "ui": {
                "gnm_comparer": [{
                    "left_url": _url(left_video_path),
                    "right_url": _url(right_video_path),
                    "third_url": _url(third_video_path),
                    "left_label": left_label or "Input RGB",
                    "right_label": right_label or "Overlay",
                    "third_label": third_label or "Wireframe",
                }]
            }
        }


NODE_CLASS_MAPPINGS = {
    "GNMModelLoader": GNMModelLoader,
    "GNMPlateLoader": GNMPlateLoader,
    "GNMSolveSequence": GNMSolveSequence,
    "GNMSolveVault": GNMSolveVault,
    "GNMAdjustFit": GNMAdjustFit,
    "GNMExpressionEditor": GNMExpressionEditor,
    "GNMExportShot": GNMExportShot,
    "GNMVideoPreview": GNMVideoPreview,
    "GNMVideoComparer": GNMVideoComparer,
    "GNMExportSummary": GNMExportSummary,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GNMModelLoader": "Q-Spider GNM · 1. Load Models",
    "GNMPlateLoader": "Q-Spider GNM · 2. Load Plate / EXR",
    "GNMSolveSequence": "Q-Spider GNM · 3. Solve Sequence",
    "GNMSolveVault": "Q-Spider GNM · 3b. Solve Vault",
    "GNMAdjustFit": "Q-Spider GNM · 4. Adjust Fit & Expression",
    "GNMExpressionEditor": "Q-Spider GNM · 4b. Expression Editor & Finder",
    "GNMExportShot": "Q-Spider GNM · 5. Export Shot Folders",
    "GNMVideoPreview": "Q-Spider GNM · Video Preview",
    "GNMVideoComparer": "Q-Spider GNM · Video Comparer",
    "GNMExportSummary": "Q-Spider GNM · Export Summary",
}
