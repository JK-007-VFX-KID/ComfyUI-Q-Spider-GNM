"""Official Google GNM Prediction JAX FirstOrderFitter integration (v7.0).

Mirrors `google/GNM/gnm/prediction/examples/fit_gnm_to_video.py` exactly:
  LandmarkTracker -> DenseLandmarksProcessor(refinement_steps=1) ->
  OutOfFrameWeightsProcessor -> IntrinsicsFromImageSizeProcessor ->
  GMRProcessor -> GNMPnPInitializer -> FirstOrderFitter(video_preset)
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import pickle
import time
import tempfile
from typing import Any

import cv2
import numpy as np

from .gnm_engine import GNMBundle, get_mesh_faces


def _unwrap_param(obj: Any) -> Any:
    """Unwrap Google GNM `Parameter` objects (e.g. `.value` / `.values` / `.data` / `.array`)."""
    cur = obj
    for _ in range(4):
        if cur is None:
            return None
        if isinstance(cur, np.ndarray):
            return cur
        # Try direct numeric array conversion only if not a Parameter wrapper
        tname = type(cur).__name__
        if tname != "Parameter" and not hasattr(cur, "value"):
            try:
                return np.asarray(cur)
            except Exception:
                pass
        unwrapped = False
        for attr in ("value", "values", "data", "array", "params"):
            if hasattr(cur, attr):
                cand = getattr(cur, attr)
                if cand is not None and cand is not cur and not callable(cand):
                    cur = cand
                    unwrapped = True
                    break
        if not unwrapped:
            break
    # If Parameter is a container (list/tuple of per-frame or per-person Parameters), unwrap elements
    if isinstance(cur, (list, tuple)):
        return np.stack([np.asarray(_unwrap_param(x), dtype=np.float32) for x in cur], axis=0)
    return cur


def _squeeze_person_dim(arr: Any, expected_min_ndim: int = 2) -> np.ndarray:
    """Unwrap Parameter / JAX / NumPy array and convert canonical (P, F, U=1, ...) -> (F, ...) or (...)."""
    raw = _unwrap_param(arr)
    if isinstance(raw, (list, tuple)):
        a = np.stack([np.asarray(_unwrap_param(x), dtype=np.float32) for x in raw], axis=0)
    else:
        a = np.asarray(raw, dtype=np.float32)
    # Strip leading singleton person/frame axes: (1, 1, 1, I) -> (I,) or (1, F, 1, ...) -> (F, 1, ...)
    while a.ndim > expected_min_ndim and a.shape[0] == 1:
        a = a[0]
    # Strip canonical GNM U=1 axis at index 1: (F, 1, J, 3) -> (F, J, 3), (F, 1, E) -> (F, E), (F, 1, 3) -> (F, 3)
    if a.ndim > expected_min_ndim and a.shape[1] == 1:
        a = np.squeeze(a, axis=1)
    # Safety: squeeze any remaining singleton U axis before trailing feature dims
    while a.ndim > expected_min_ndim and 1 in a.shape[:-1]:
        sq_idx = next(i for i, d in enumerate(a.shape[:-1]) if d == 1)
        a = np.squeeze(a, axis=sq_idx)
    return a


def _extract_camera_k(cam_params: Any, frame_idx: int, width: int, height: int) -> np.ndarray:
    """Extract exact 3x3 pinhole intrinsics matrix for frame_idx from fitted_parameters.camera."""
    # Try direct matrix attributes first
    for attr in ("camera_to_image", "intrinsics_matrix", "K", "matrix"):
        if hasattr(cam_params, attr):
            val = getattr(cam_params, attr)
            if callable(val):
                try:
                    val = val()
                except Exception:
                    continue
            if val is None:
                continue
            try:
                arr = np.asarray(_unwrap_param(val), dtype=np.float32)
                if arr.ndim == 4:  # (P, T, 3, 3)
                    return arr[0, min(frame_idx, arr.shape[1] - 1)].copy()
                if arr.ndim == 3 and arr.shape[1:] == (3, 3):  # (T, 3, 3) or (1, 3, 3)
                    return arr[min(frame_idx, arr.shape[0] - 1)].copy()
                if arr.shape == (3, 3):
                    return arr.copy()
            except Exception:
                pass

    # Try focal_length / principal_point style attributes
    fx = fy = None
    cx = width * 0.5
    cy = height * 0.5
    for f_attr in ("focal_length", "focal_lengths", "focal", "f"):
        if hasattr(cam_params, f_attr):
            fv = getattr(cam_params, f_attr)
            if fv is not None:
                try:
                    fa = np.asarray(_unwrap_param(fv), dtype=np.float32)
                    while fa.ndim > 1 and fa.shape[0] == 1:
                        fa = fa[0]
                    if fa.ndim == 0:
                        fx = fy = float(fa)
                    elif fa.ndim == 1:
                        if fa.size == 1:
                            fx = fy = float(fa[0])
                        elif fa.size == 2:
                            fx, fy = float(fa[0]), float(fa[1])
                        else:
                            fx = fy = float(fa[min(frame_idx, fa.size - 1)])
                    elif fa.ndim == 2:
                        row = fa[min(frame_idx, fa.shape[0] - 1)]
                        if row.size >= 2:
                            fx, fy = float(row[0]), float(row[1])
                        else:
                            fx = fy = float(row[0])
                    if fx is not None:
                        break
                except Exception:
                    pass

    for c_attr in ("principal_point", "principal_points", "center", "pp"):
        if hasattr(cam_params, c_attr):
            cv_val = getattr(cam_params, c_attr)
            if cv_val is not None:
                try:
                    ca = np.asarray(_unwrap_param(cv_val), dtype=np.float32)
                    while ca.ndim > 2 and ca.shape[0] == 1:
                        ca = ca[0]
                    if ca.ndim == 1 and ca.size >= 2:
                        cx, cy = float(ca[0]), float(ca[1])
                        break
                    if ca.ndim == 2 and ca.shape[1] >= 2:
                        row = ca[min(frame_idx, ca.shape[0] - 1)]
                        cx, cy = float(row[0]), float(row[1])
                        break
                except Exception:
                    pass

    if fx is None or not np.isfinite(fx) or fx <= 1.0:
        from gnm.prediction.predictors.core import camera
        k_obj = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
        arr = np.asarray(k_obj.camera_to_image, dtype=np.float32)
        return arr[0].copy() if arr.ndim == 3 else arr.copy()

    return np.array([[fx, 0.0, cx], [0.0, fy if fy else fx, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _extract_landmarks(obs: Any, num_frames: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract per-frame 2D landmarks and sigmas from observations.landmarks."""
    lm_obj = getattr(obs, "landmarks", None)
    coords_all = None
    sigmas_all = None
    if lm_obj is not None:
        for attr in ("coordinates", "image_coordinates", "points", "xy"):
            if hasattr(lm_obj, attr) and getattr(lm_obj, attr) is not None:
                coords_all = np.asarray(_unwrap_param(getattr(lm_obj, attr)), dtype=np.float32)
                break
        for attr in ("sigmas", "image_sigmas", "uncertainties", "std"):
            if hasattr(lm_obj, attr) and getattr(lm_obj, attr) is not None:
                sigmas_all = np.asarray(_unwrap_param(getattr(lm_obj, attr)), dtype=np.float32)
                break

    if coords_all is not None:
        # Handle (P, T, V, N, 2) or (P, T, N, 2) or (T, N, 2)
        while coords_all.ndim > 3 and coords_all.shape[0] == 1:
            coords_all = coords_all[0]
        if coords_all.ndim == 4:  # (T, V, N, 2)
            coords_all = coords_all[:, 0]
        if coords_all.ndim == 4:
            coords_all = coords_all[0]

    if sigmas_all is not None:
        while sigmas_all.ndim > 3 and sigmas_all.shape[0] == 1:
            sigmas_all = sigmas_all[0]
        if sigmas_all.ndim == 4:
            sigmas_all = sigmas_all[:, 0]

    coords_list: list[np.ndarray] = []
    sigmas_list: list[np.ndarray] = []
    for i in range(num_frames):
        if coords_all is not None and coords_all.ndim == 3 and i < coords_all.shape[0]:
            c = np.asarray(coords_all[i], dtype=np.float32)
        else:
            c = np.zeros((0, 2), dtype=np.float32)
        if sigmas_all is not None and sigmas_all.ndim >= 2 and i < sigmas_all.shape[0]:
            s = np.asarray(sigmas_all[i], dtype=np.float32)
            if s.ndim == 2 and s.shape[1] == 2:
                s = np.mean(s, axis=1)
            elif s.ndim == 2 and s.shape[1] == 1:
                s = s[:, 0]
        else:
            s = np.ones((len(c),), dtype=np.float32)
        coords_list.append(c)
        sigmas_list.append(s)
    return coords_list, sigmas_list



_QUALITY_STEPS = {
    "fast_preview": (400, 400),
    "balanced": (800, 800),
    "full_official": (2000, 2000),
}


def _compute_cache_key(frames_rgb: list[np.ndarray], nw: int, nh: int, fps: float, fit_quality: str) -> str:
    h = hashlib.sha256()
    h.update(f"v7.1|{len(frames_rgb)}|{nw}x{nh}|{fps:.3f}|{fit_quality}".encode("utf-8"))
    # Sample start, middle, end + stride frames for fast deterministic hashing
    idxs = sorted(set([0, len(frames_rgb) // 2, len(frames_rgb) - 1] + list(range(0, len(frames_rgb), max(1, len(frames_rgb) // 6)))))
    for i in idxs:
        f = frames_rgb[i]
        h.update(f[::8, ::8].tobytes())
    return h.hexdigest()[:20]


def _get_cache_path(cache_key: str) -> str:
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".gnm_cache")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"fit_{cache_key}.pkl")


def _override_stage_steps(stages: Any, fit_quality: str) -> Any:
    if fit_quality == "full_official" or fit_quality not in _QUALITY_STEPS:
        return stages
    targets = _QUALITY_STEPS[fit_quality]
    out = []
    for idx, st in enumerate(stages):
        target_steps = targets[min(idx, len(targets) - 1)]
        replaced = False
        if dataclasses.is_dataclass(st):
            for field_name in ("num_steps", "steps", "max_steps", "iterations"):
                if hasattr(st, field_name):
                    cur_val = getattr(st, field_name)
                    if isinstance(cur_val, int) and cur_val > target_steps:
                        st = dataclasses.replace(st, **{field_name: target_steps})
                        replaced = True
                        break
        if not replaced:
            for field_name in ("num_steps", "steps", "max_steps", "iterations"):
                if hasattr(st, field_name):
                    try:
                        cur_val = getattr(st, field_name)
                        if isinstance(cur_val, int) and cur_val > target_steps:
                            setattr(st, field_name, target_steps)
                            break
                    except Exception:
                        pass
        out.append(st)
    return type(stages)(out) if isinstance(stages, (list, tuple)) else out


def run_official_video_fitter(
    bundle: GNMBundle,
    frames_rgb: list[np.ndarray],
    fps: float = 24.0,
    max_dim: int = 768,
    fit_quality: str = "balanced",
    use_disk_cache: bool = True,
) -> list[dict[str, Any]]:
    """Run Google's exact official `fit_gnm_to_video.py` JAX FirstOrderFitter pipeline."""
    if not frames_rgb:
        return []

    from gnm.prediction import gnm_loader
    from gnm.prediction.fitter import collection as collection_module
    from gnm.prediction.fitter import first_order_fitter
    from gnm.prediction.fitter import forward
    from gnm.prediction.fitter import parameters as parameters_module
    from gnm.prediction.fitter import sample_data_loader
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import box as box_processor
    from gnm.prediction.fitter.processors import gmr as gmr_processor
    from gnm.prediction.fitter.processors import intrinsics
    from gnm.prediction.fitter.processors import landmark_weights
    from gnm.prediction.fitter.processors import landmarks as landmarks_processor
    from gnm.prediction.fitter.processors import pipeline as pipeline_module
    from gnm.prediction.fitter.processors import pnp_initializer
    from gnm.prediction.fitter.scenarios import collection_builder
    from gnm.prediction.fitter.scenarios import presets
    from gnm.prediction.fitter.scenarios import scenario
    from gnm.prediction.predictors.trackers import landmark_tracker
    from gnm.shape import gnm_jax
    from gnm.shape import gnm_numpy

    bundle.ensure_loaded()

    # Resize cleanly preserving exact aspect ratio (NO black padding distortion!)
    h0, w0 = frames_rgb[0].shape[:2]
    longest = max(h0, w0)
    if max_dim > 0 and longest > max_dim:
        sc = max_dim / float(longest)
        # Ensure even dimensions for MP4 writer compatibility
        nw = max(64, int(round(w0 * sc / 2.0)) * 2)
        nh = max(64, int(round(h0 * sc / 2.0)) * 2)
        work_frames = [cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA) for f in frames_rgb]
    else:
        nw = (w0 // 2) * 2
        nh = (h0 // 2) * 2
        work_frames = [f[:nh, :nw].copy() for f in frames_rgb]
        sc = nw / float(max(1, w0))

    # Check disk cache before invoking JAX FirstOrderFitter
    cache_key = _compute_cache_key(work_frames, nw, nh, float(fps), fit_quality)
    cache_path = _get_cache_path(cache_key)
    if use_disk_cache and os.path.isfile(cache_path):
        t0 = time.perf_counter()
        try:
            with open(cache_path, "rb") as cf:
                cached = pickle.load(cf)
            if len(cached) == len(work_frames):
                records = []
                for i, c in enumerate(cached):
                    rec = dict(c)
                    rec["work_img"] = work_frames[i]
                    records.append(rec)
                dt = time.perf_counter() - t0
                print(
                    f"[GNM-CACHE] Loaded solved {fit_quality} fit ({len(records)} frames) in {dt:.2f}s — skipped JAX optimization!",
                    flush=True,
                )
                return records
        except Exception as e:
            print(f"[GNM-CACHE] Cache read failed ({e}), re-running fitter...", flush=True)

    # Write temporary MP4 so sample_data_loader creates the exact official image_processor
    fd, tmp_mp4 = tempfile.mkstemp(prefix="gnm_official_", suffix=".mp4")
    os.close(fd)
    try:
        writer = cv2.VideoWriter(
            tmp_mp4,
            cv2.VideoWriter_fourcc(*"mp4v"),
            max(1.0, float(fps)),
            (nw, nh),
        )
        for frm in work_frames:
            writer.write(cv2.cvtColor(frm, cv2.COLOR_RGB2BGR))
        writer.release()

        print(
            f"[GNM-OFFICIAL] Starting Google FirstOrderFitter ({fit_quality}) on {len(work_frames)} frames ({nw}x{nh})...",
            flush=True,
        )
        sample = sample_data_loader.load_sample(tmp_mp4)

        gnm_np = gnm_loader.load_gnm_from_remote(
            gnm_numpy.GNM,
            version=gnm_numpy.GNMMajorVersion.V4,
            variant=gnm_numpy.GNMVariant.HEAD,
        )
        # Keep bundle.gnm_model synced to the exact loaded model instance
        bundle.gnm_model = gnm_np
        gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
        faces = get_mesh_faces(gnm_np)

        tracker = landmark_tracker.LandmarkTracker(
            model=bundle.landmark_model,
            detector=bundle.detector,
            verbose=True,
        )
        builder = collection_builder.CollectionBuilder.from_scenario(
            scenario.Scenario.SINGLE_PERSON_VIDEO,
            gnm_np=gnm_np,
            image_processor=sample.image_processor,
        )
        fitter = first_order_fitter.FirstOrderFitter(
            stages=_override_stage_steps(presets.video_preset(), fit_quality),
            forward_fn=lambda parameters, collection: (
                forward.landmark_fitting_forward(
                    gnm_jnp=gnm_jnp,
                    parameters=parameters,
                    collection=collection,
                )
            ),
            losses=face_losses.build_face_loss(gnm_np=gnm_np),
            verbose=True,
        )
        pipeline = pipeline_module.ProcessorPipeline(
            processors=(
                builder.processors[0],
                box_processor.DetectorTrackerBoxProcessor(tracker=tracker),
                landmarks_processor.DenseLandmarksProcessor(
                    model=bundle.landmark_model, refinement_steps=1
                ),
                *builder.processors[1:],
                landmark_weights.OutOfFrameWeightsProcessor(),
                intrinsics.IntrinsicsFromImageSizeProcessor(),
                gmr_processor.GMRProcessor(model=bundle.gmr_model, gnm_np=gnm_np),
                pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
                fitter,
            )
        )
        observations, fitted_parameters = pipeline.process(
            collection_module.Collection(),
            parameters_module.FittingParameters(),
        )
    finally:
        try:
            if os.path.isfile(tmp_mp4):
                os.remove(tmp_mp4)
        except Exception:
            pass

    gnm_p = fitted_parameters.gnm
    cam_p = fitted_parameters.camera

    # Save raw unwrapped arrays immediately as a safety cache
    def _safe_extract(obj: Any, min_nd: int, label: str) -> np.ndarray:
        try:
            return _squeeze_person_dim(obj, expected_min_ndim=min_nd)
        except Exception as e:
            print(f"[GNM-OFFICIAL] Unwrap fallback on {label} ({type(obj).__name__}, attrs={dir(obj)[:12]}): {e}", flush=True)
            raise

    ids = _safe_extract(gnm_p.identity, 1, "identity")
    exprs = _safe_extract(gnm_p.expression, 2, "expression")
    rots = _safe_extract(gnm_p.rotations, 3, "rotations")
    trans = _safe_extract(gnm_p.translation, 2, "translation")

    n = len(work_frames)
    # Broadcast shared identity (D,) or (1, D) -> (T, D)
    if ids.ndim == 1:
        ids = np.repeat(ids[None, :], n, axis=0)
    elif ids.shape[0] == 1 and n > 1:
        ids = np.repeat(ids, n, axis=0)

    # Align frame counts safely if video writer dropped/added a trailing frame
    t_fit = min(n, exprs.shape[0], rots.shape[0], trans.shape[0], ids.shape[0])
    coords_list, sigmas_list = _extract_landmarks(observations, t_fit)

    k0 = _extract_camera_k(cam_p, 0, nw, nh)
    print(
        f"[GNM-OFFICIAL] Complete! frames={t_fit} | id={ids.shape} expr={exprs.shape} "
        f"rot={rots.shape} tr={trans.shape} | K(fx={k0[0,0]:.1f}, fy={k0[1,1]:.1f}, cx={k0[0,2]:.1f}, cy={k0[1,2]:.1f})",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    for i in range(t_fit):
        k_i = _extract_camera_k(cam_p, i, nw, nh)
        records.append(
            {
                "work_img": work_frames[i],
                "transform": {
                    "sx1": 0.0,
                    "sy1": 0.0,
                    "side": float(max(w0, h0)),
                    "scale": float(nw / float(max(1, w0))),
                    "target_size": float(max(nw, nh)),
                },
                "landmarks_2d": coords_list[i],
                "sigmas": sigmas_list[i],
                "identity": np.asarray(ids[i], dtype=np.float32),
                "expression": np.asarray(exprs[i], dtype=np.float32),
                "rotations": np.asarray(rots[i], dtype=np.float32),
                "translation": np.asarray(trans[i], dtype=np.float32),
                "intrinsics": k_i,
                "faces": faces,
                "is_official_fitted": True,
            }
        )
    if use_disk_cache:
        try:
            slim = [{k: v for k, v in r.items() if k != "work_img"} for r in records]
            with open(cache_path, "wb") as cf:
                pickle.dump(slim, cf, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"[GNM-CACHE] Saved solved fit to {cache_path}", flush=True)
        except Exception as e:
            print(f"[GNM-CACHE] Could not write cache ({e}).", flush=True)
    return records
