"""VFX image-sequence loader supporting OpenEXR (.exr) and standard plates."""

from __future__ import annotations

import glob
import os
import re
from typing import Any, Iterator

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np

_ACESCG_TO_LINEAR_SRGB = np.array(
    [
        [1.70505099, -0.62179212, -0.08325887],
        [-0.13025642, 1.14080474, -0.01054832],
        [-0.02400336, -0.12896898, 1.15297233],
    ],
    dtype=np.float32,
)

SUPPORTED_EXTS = (".exr", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


def _natural_key(text: str) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def resolve_sequence_files(
    path_or_pattern: str,
    start_frame: int = 0,
    end_frame: int = 0,
    frame_stride: int = 1,
) -> list[str]:
    """Resolve an EXR/image sequence path or pattern into an ordered file list."""
    raw = (path_or_pattern or "").strip().strip('"').strip("'")
    if not raw:
        raise ValueError("Input sequence path or pattern is empty.")

    candidates: list[str] = []
    if os.path.isdir(raw):
        candidates = [
            os.path.join(raw, name)
            for name in os.listdir(raw)
            if name.lower().endswith(SUPPORTED_EXTS)
        ]
    elif "%" in raw:
        candidates = glob.glob(re.sub(r"%0?\d*d", "*", raw))
    elif "#" in raw:
        candidates = glob.glob(re.sub(r"#+", "*", raw))
    elif any(ch in raw for ch in ("*", "?")):
        candidates = glob.glob(raw)
    elif os.path.isfile(raw):
        return [raw]

    candidates = [p for p in candidates if os.path.isfile(p) and p.lower().endswith(SUPPORTED_EXTS)]
    candidates.sort(key=_natural_key)

    if not candidates:
        raise FileNotFoundError(f"No sequence frames found matching: {path_or_pattern}")

    if start_frame > 0 or end_frame > 0:
        filtered: list[str] = []
        for fp in candidates:
            nums = re.findall(r"\d+", os.path.splitext(os.path.basename(fp))[0])
            if not nums:
                filtered.append(fp)
                continue
            fnum = int(nums[-1])
            if start_frame > 0 and fnum < start_frame:
                continue
            if end_frame > 0 and fnum > end_frame:
                continue
            filtered.append(fp)
        candidates = filtered

    if not candidates:
        raise FileNotFoundError(
            f"No frames in range [{start_frame}, {end_frame}] for: {path_or_pattern}"
        )
    return candidates[:: max(1, int(frame_stride))]


def _read_exr_openexr(file_path: str) -> np.ndarray:
    import Imath  # type: ignore
    import OpenEXR  # type: ignore

    exr = OpenEXR.InputFile(file_path)
    header = exr.header()
    dw = header["dataWindow"]
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    channels = header.get("channels", {})
    planes = []
    for ch in ("R", "G", "B"):
        key = ch if ch in channels else next((k for k in channels if k.endswith(f".{ch}")), None)
        if key is None:
            raise RuntimeError(f"Missing channel '{ch}' in EXR: {file_path}")
        planes.append(np.frombuffer(exr.channel(key, pt), dtype=np.float32).reshape((height, width)))
    return np.stack(planes, axis=-1)


def read_frame_rgb_float(file_path: str) -> np.ndarray:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".exr":
        img = cv2.imread(file_path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        if img is not None:
            if img.ndim == 2:
                img = np.stack([img, img, img], axis=-1)
            elif img.shape[2] == 4:
                img = img[:, :, :3]
            return cv2.cvtColor(img.astype(np.float32), cv2.COLOR_BGR2RGB)
        try:
            return _read_exr_openexr(file_path)
        except ImportError as exc:
            raise RuntimeError(
                "Could not decode OpenEXR frame. Install `OpenEXR` (`pip install OpenEXR`) "
                "or ensure OpenCV is built with OpenEXR support (OPENCV_IO_ENABLE_OPENEXR=1)."
            ) from exc

    img = cv2.imread(file_path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read frame: {file_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _linear_to_srgb(linear_rgb: np.ndarray) -> np.ndarray:
    x = np.clip(linear_rgb, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def apply_colorspace_to_uint8(
    rgb_float: np.ndarray,
    colorspace: str = "linear_to_srgb",
    exposure_stops: float = 0.0,
) -> np.ndarray:
    img = rgb_float.astype(np.float32)
    if exposure_stops != 0.0:
        img = img * float(2.0 ** exposure_stops)

    if colorspace == "acescg_to_srgb":
        img = _linear_to_srgb(img @ _ACESCG_TO_LINEAR_SRGB.T)
    elif colorspace == "linear_to_srgb":
        img = _linear_to_srgb(img)
    elif colorspace == "srgb_passthrough":
        img = np.clip(img, 0.0, 1.0)
    else:
        img = _linear_to_srgb(img)

    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def iter_exr_sequence_chunks(
    path_or_pattern: str,
    chunk_size: int = 24,
    start_frame: int = 0,
    end_frame: int = 0,
    frame_stride: int = 1,
    colorspace: str = "linear_to_srgb",
    exposure_stops: float = 0.0,
    fps: float = 24.0,
) -> tuple[dict[str, Any], Iterator[tuple[int, list[np.ndarray]]]]:
    files = resolve_sequence_files(
        path_or_pattern=path_or_pattern,
        start_frame=start_frame,
        end_frame=end_frame,
        frame_stride=frame_stride,
    )
    first = apply_colorspace_to_uint8(
        read_frame_rgb_float(files[0]), colorspace=colorspace, exposure_stops=exposure_stops
    )
    h, w = first.shape[:2]
    meta = {
        "fps": float(fps),
        "width": w,
        "height": h,
        "total_frames": len(files),
        "first_file": files[0],
        "last_file": files[-1],
    }

    def _gen() -> Iterator[tuple[int, list[np.ndarray]]]:
        chunk: list[np.ndarray] = [first]
        start_idx = 0
        if len(chunk) >= max(1, chunk_size):
            yield start_idx, chunk
            chunk = []
            start_idx = 1

        for idx in range(1, len(files)):
            frame = apply_colorspace_to_uint8(
                read_frame_rgb_float(files[idx]),
                colorspace=colorspace,
                exposure_stops=exposure_stops,
            )
            if not chunk:
                start_idx = idx
            chunk.append(frame)
            if len(chunk) >= max(1, chunk_size):
                yield start_idx, chunk
                chunk = []
        if chunk:
            yield start_idx, chunk

    return meta, _gen()
