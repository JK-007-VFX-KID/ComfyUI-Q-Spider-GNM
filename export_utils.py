"""Q-Spider GNM v0.1 VFX shot-folder builder, OpenXR 68-channel editor/finder & exporters."""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Optional

import numpy as np

DEFAULT_OPENXR_68_NAMES: list[str] = [
    "brow_lowerer_l", "brow_lowerer_r", "cheek_puff_l", "cheek_puff_r",
    "cheek_raiser_l", "cheek_raiser_r", "cheek_suck_l", "cheek_suck_r",
    "chin_raiser_b", "chin_raiser_t", "dimpler_l", "dimpler_r",
    "eyes_closed_l", "eyes_closed_r", "eyes_look_down_l", "eyes_look_down_r",
    "eyes_look_left_l", "eyes_look_left_r", "eyes_look_right_l", "eyes_look_right_r",
    "eyes_look_up_l", "eyes_look_up_r", "inner_brow_raiser_l", "inner_brow_raiser_r",
    "jaw_drop", "jaw_sideways_left", "jaw_sideways_right", "jaw_thrust",
    "lid_tightener_l", "lid_tightener_r", "lip_corner_depressor_l", "lip_corner_depressor_r",
    "lip_corner_puller_l", "lip_corner_puller_r",
    "lip_funneler_lb", "lip_funneler_lt", "lip_funneler_rb", "lip_funneler_rt",
    "lip_pressor_l", "lip_pressor_r", "lip_pucker_l", "lip_pucker_r",
    "lip_stretcher_l", "lip_stretcher_r", "lip_suck_lb", "lip_suck_lt", "lip_suck_rb", "lip_suck_rt",
    "lip_tightener_l", "lip_tightener_r", "lips_toward",
    "lower_lip_depressor_l", "lower_lip_depressor_r", "mouth_left", "mouth_right",
    "nose_wrinkler_l", "nose_wrinkler_r", "outer_brow_raiser_l", "outer_brow_raiser_r",
    "upper_lid_raiser_l", "upper_lid_raiser_r", "upper_lip_raiser_l", "upper_lip_raiser_r",
    "tongue_out", "tongue_left", "tongue_right", "tongue_up", "tongue_down",
]


def classify_openxr_region(name: str) -> str:
    n = name.lower()
    if "tongue" in n:
        return "tongue"
    if "brow" in n:
        return "brows"
    if "eye" in n or "lid" in n:
        return "eyes"
    if "jaw" in n or "chin" in n:
        return "jaw"
    if "cheek" in n or "dimpler" in n:
        return "cheeks"
    if "nose" in n:
        return "nose"
    return "mouth"


def build_shot_folders(root_dir: str, shot_name: str, version_tag: str = "") -> dict[str, str]:
    """Create a clean studio VFX directory tree inside `<root_dir>/<shot_name>/[<version_tag>/]`."""
    safe = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in (shot_name or "shot")).strip("_") or "shot"
    base = os.path.join(os.path.abspath(root_dir), safe)
    vt = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in (version_tag or "")).strip("_")
    if vt:
        base = os.path.join(base, vt)
    dirs = {
        "root": base,
        "plates": os.path.join(base, "plates"),
        "preview": os.path.join(base, "preview"),
        "passes_mask": os.path.join(base, "passes", "mask"),
        "passes_normals": os.path.join(base, "passes", "normals"),
        "passes_solid": os.path.join(base, "passes", "solid"),
        "passes_part_id": os.path.join(base, "passes", "part_id"),
        "passes_uv_stmap": os.path.join(base, "passes", "uv_stmap"),
        "passes_depth": os.path.join(base, "passes", "depth"),
        "animation": os.path.join(base, "animation"),
        "camera": os.path.join(base, "camera"),
        "geo": os.path.join(base, "geo"),
    }
    for p in dirs.values():
        os.makedirs(p, exist_ok=True)
    return dirs


def resolve_channel_names(names: Optional[list[str]] = None) -> list[str]:
    return list(names) if names and len(names) == 68 else list(DEFAULT_OPENXR_68_NAMES)


def apply_expression_edits(
    weights: np.ndarray,
    channel_names: list[str],
    region_gains: dict[str, float],
    overrides: Optional[dict[str, Any]] = None,
    clamp_max: float = 2.0,
) -> np.ndarray:
    """Apply region multipliers and per-channel JSON overrides to a 68-channel OpenXR vector.

    Each entry in `overrides` can be:
      - float: multiplier on that channel (e.g. `{"jaw_drop": 1.3}`)
      - dict: `{"scale": 1.2, "offset": 0.05, "set": null}` (if `set` is numeric, locks value)
    """
    out = np.asarray(weights, dtype=np.float32).copy()
    ov = overrides or {}
    for i, name in enumerate(channel_names[: len(out)]):
        region = classify_openxr_region(name)
        gain = float(region_gains.get(region, 1.0))
        val = float(out[i]) * gain
        if name in ov:
            spec = ov[name]
            if isinstance(spec, (int, float)):
                val *= float(spec)
            elif isinstance(spec, dict):
                if spec.get("set") is not None:
                    val = float(spec["set"])
                else:
                    val = val * float(spec.get("scale", 1.0)) + float(spec.get("offset", 0.0))
        out[i] = float(np.clip(val, 0.0, max(0.0, float(clamp_max))))
    return out


def find_peak_frame(
    records: list[dict[str, Any]],
    mode: str,
    channel_names: list[str],
) -> tuple[int, float, str]:
    """Return `(best_frame_idx, peak_score, human_readable_report)` for the sequence."""
    if not records:
        return 0, 0.0, "No frames loaded."

    ch_map = {n: i for i, n in enumerate(channel_names)}

    def _mean_ch(oxr: np.ndarray, names: list[str]) -> float:
        vals = [float(oxr[ch_map[n]]) for n in names if n in ch_map and ch_map[n] < len(oxr)]
        return float(np.mean(vals)) if vals else 0.0

    def _score(rec: dict[str, Any], m: str) -> float:
        oxr = np.asarray(rec.get("openxr_68", np.zeros(68)), dtype=np.float32)
        if m == "max_jaw_open":
            return _mean_ch(oxr, ["jaw_drop"])
        if m == "max_smile":
            return _mean_ch(oxr, ["lip_corner_puller_l", "lip_corner_puller_r"])
        if m == "max_blink":
            return _mean_ch(oxr, ["eyes_closed_l", "eyes_closed_r"])
        if m == "max_brow_raise":
            return _mean_ch(oxr, ["inner_brow_raiser_l", "inner_brow_raiser_r", "outer_brow_raiser_l", "outer_brow_raiser_r"])
        if m == "max_frown":
            return _mean_ch(oxr, ["brow_lowerer_l", "brow_lowerer_r", "lip_corner_depressor_l", "lip_corner_depressor_r"])
        if m == "max_tongue_out":
            return _mean_ch(oxr, ["tongue_out", "tongue_up", "tongue_down", "tongue_left", "tongue_right"])
        if m == "max_head_turn":
            rot = np.asarray(rec.get("rotations", np.zeros((4, 3))), dtype=np.float32)
            head = rot[1] if rot.shape[0] > 1 else np.zeros(3, dtype=np.float32)
            return float(np.linalg.norm(head))
        return float(np.max(oxr)) if len(oxr) else 0.0

    best_idx = 0
    best_score = -1.0
    if mode != "none":
        for i, rec in enumerate(records):
            s = _score(rec, mode)
            if s > best_score:
                best_score = s
                best_idx = i
    else:
        best_score = _score(records[0], "max_jaw_open")

    # Sequence-wide peak stats for every key action
    all_oxr = np.stack([np.asarray(r.get("openxr_68", np.zeros(68)), dtype=np.float32) for r in records], axis=0)
    peak_per_ch = all_oxr.max(axis=0)
    arg_per_ch = all_oxr.argmax(axis=0)
    top_indices = np.argsort(-peak_per_ch)[:10]

    lines = [
        f"Frames: {len(records)} | Peak mode: {mode} -> idx {best_idx} (score {best_score:.3f})",
        "",
        "Top 10 Active OpenXR Channels:",
    ]
    for ci in top_indices:
        cname = channel_names[ci] if ci < len(channel_names) else f"ch_{ci}"
        lines.append(f"  {cname:26s}  peak={peak_per_ch[ci]:.3f}  @ idx {int(arg_per_ch[ci])}")
    return best_idx, float(best_score), "\n".join(lines)


def export_openxr_csv(
    output_path: str,
    frames_openxr: list[list[float]],
    frames_rotations: list[list[list[float]]],
    frames_translation: list[list[float]],
    fps: float,
    channel_names: Optional[list[str]] = None,
    start_frame: int = 0,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ch_names = resolve_channel_names(channel_names)
    pose_cols = [
        "neck_rot_x", "neck_rot_y", "neck_rot_z",
        "head_rot_x", "head_rot_y", "head_rot_z",
        "left_eye_rot_x", "left_eye_rot_y", "left_eye_rot_z",
        "right_eye_rot_x", "right_eye_rot_y", "right_eye_rot_z",
        "trans_x", "trans_y", "trans_z",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_sec"] + ch_names + pose_cols)
        for i, weights in enumerate(frames_openxr):
            fnum = start_frame + i
            rot = frames_rotations[i] if i < len(frames_rotations) else [[0.0] * 3] * 4
            trans = frames_translation[i] if i < len(frames_translation) else [0.0] * 3
            flat_rot = [float(rot[j][k]) if (j < len(rot) and k < len(rot[j])) else 0.0 for j in range(4) for k in range(3)]
            w.writerow(
                [fnum, f"{i / float(max(fps, 1e-3)):.6f}"]
                + [f"{float(v):.6f}" for v in weights[:68]]
                + [f"{v:.6f}" for v in flat_rot]
                + [f"{float(v):.6f}" for v in trans[:3]]
            )
    return os.path.abspath(output_path)


def export_openxr_json(
    output_path: str,
    frames_openxr: list[list[float]],
    frames_rotations: list[list[list[float]]],
    frames_translation: list[list[float]],
    fps: float,
    channel_names: Optional[list[str]] = None,
    source_video: str = "",
    start_frame: int = 0,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ch_names = resolve_channel_names(channel_names)
    frames_payload = []
    for i, weights in enumerate(frames_openxr):
        rot = frames_rotations[i] if i < len(frames_rotations) else [[0.0] * 3] * 4
        trans = frames_translation[i] if i < len(frames_translation) else [0.0] * 3
        frames_payload.append(
            {
                "frame": start_frame + i,
                "time_sec": round(i / float(max(fps, 1e-3)), 6),
                "blendshapes": {n: round(float(v), 6) for n, v in zip(ch_names, weights[:68])},
                "rotations_axis_angle": [[round(float(v), 6) for v in r] for r in rot],
                "translation": [round(float(v), 6) for v in trans[:3]],
            }
        )
    payload = {
        "schema": "openxr_xr_android_face_tracking_68",
        "generator": "ComfyUI-GNM-Prediction-v5-DIRECTOR",
        "source_plate": os.path.basename(source_video) if source_video else "",
        "fps": round(float(fps), 4),
        "start_frame": int(start_frame),
        "frame_count": len(frames_openxr),
        "channel_count": 68,
        "channel_names": ch_names,
        "joint_order": ["neck", "head", "left_eye", "right_eye"],
        "frames": frames_payload,
    }
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return os.path.abspath(output_path)


def export_crop_transform_json(
    output_path: str,
    transforms: list[dict[str, float]],
    fps: float,
    source_width: int,
    source_height: int,
    start_frame: int = 0,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    payload = {
        "generator": "ComfyUI-GNM-Prediction-v5-DIRECTOR",
        "fps": round(float(fps), 4),
        "start_frame": int(start_frame),
        "source_size": [int(source_width), int(source_height)],
        "frame_count": len(transforms),
        "frames": [
            {"frame": start_frame + i, **{k: round(float(v), 4) for k, v in t.items()}}
            for i, t in enumerate(transforms)
        ],
    }
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return os.path.abspath(output_path)
