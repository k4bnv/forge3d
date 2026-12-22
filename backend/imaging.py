"""Image preparation: background removal and shadow lift. CPU only, no torch."""
from __future__ import annotations

import gc
import hashlib
import os
import threading
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import MODELS_DIR

REMBG_DIR = MODELS_DIR / "rembg"
os.environ["U2NET_HOME"] = str(REMBG_DIR)
MAX_SIDE = 1536
NEURAL = {"birefnet": "birefnet-general-lite", "isnet": "isnet-general-use"}

_sessions: dict[str, object] = {}
_lock = threading.Lock()


RELEASES = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
ASSETS = {   # file name expected by rembg, release asset, md5
    "birefnet": ("birefnet-general-lite.onnx", "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
                 "4fab47adc4ff364be1713e97b7e66334"),
    "isnet": ("isnet-general-use.onnx", "isnet-general-use.onnx", "fc16ebd8b0c10d971d3513d564d01e29"),
}
_download_lock = threading.Lock()


def ensure_model(mode: str, hub) -> None:
    """Fetch a background-removal network with progress, verified by md5."""
    name, asset, md5 = ASSETS[mode]
    path = REMBG_DIR / name
    with _download_lock:
        if path.exists():
            return
        REMBG_DIR.mkdir(parents=True, exist_ok=True)
        part, digest, key = path.with_suffix(".part"), hashlib.md5(), f"rembg-{mode}"
        title = f"Background removal: {NEURAL[mode]}"
        hub.log(f"Downloading: {title}", "stage")
        try:
            with urllib.request.urlopen(RELEASES + asset, timeout=60) as r, open(part, "wb") as f:
                total, done, t0, shown = int(r.headers.get("Content-Length", 0)), 0, time.time(), 0.0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if time.time() - shown > 0.5:
                        shown = time.time()
                        hub.push({"type": "download", "key": key, "title": title, "status": "active",
                                  "done": done, "total": total, "speed": done / max(shown - t0, 0.1)})
            if digest.hexdigest() != md5:
                raise ValueError("checksum mismatch")
            part.replace(path)
        except (OSError, ValueError) as exc:
            part.unlink(missing_ok=True)
            hub.push({"type": "download", "key": key, "title": title, "status": "error", "message": str(exc)})
            raise ValueError(f"Could not download the background removal model: {exc}") from exc
        hub.push({"type": "download", "key": key, "title": title, "status": "done"})


def release() -> None:
    """Free the RAM held by the background-removal network."""
    with _lock:
        _sessions.clear()
    gc.collect()


def load_image(path, limit: int = MAX_SIDE) -> Image.Image:
    with Image.open(path) as f:         # closes the file even if the data is damaged
        img = ImageOps.exif_transpose(f).convert("RGBA")
    if max(img.size) > limit:
        img.thumbnail((limit, limit), Image.LANCZOS)
    return img


def detect_mode(img: Image.Image) -> str:
    """Pick the cheapest method that fits the picture."""
    arr = np.asarray(img)
    if (arr[..., 3] < 250).mean() > 0.01:
        return "alpha"
    rim = np.concatenate([arr[:4, :, :3].reshape(-1, 3), arr[-4:, :, :3].reshape(-1, 3),
                          arr[:, :4, :3].reshape(-1, 3), arr[:, -4:, :3].reshape(-1, 3)])
    if (rim.max(axis=1) < 14).mean() > 0.97:
        return "black"
    return "birefnet"


def key_black(rgb: np.ndarray, threshold: int) -> np.ndarray:
    """Alpha for an object on black.

    Only black that is connected to the picture border counts as background, so
    dark panels and shadows enclosed by the object stay opaque.
    """
    lum = cv2.GaussianBlur(rgb.max(axis=2), (3, 3), 0)
    solid = (lum > threshold).astype(np.uint8)
    r = max(1, round(max(rgb.shape[:2]) / 256))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    pad = 4 * r   # keep closing away from the image edge
    closed = cv2.morphologyEx(cv2.copyMakeBorder(solid, pad, pad, pad, pad, cv2.BORDER_CONSTANT),
                              cv2.MORPH_CLOSE, kernel)
    count, labels = cv2.connectedComponents(1 - closed, connectivity=4)
    outside = labels == labels[0, 0] if count > 1 else np.zeros_like(closed, bool)
    mask = (~outside).astype(np.uint8)[pad:-pad, pad:-pad]
    # drop stars and compression noise
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 2:
        area = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.flatnonzero(area >= area.max() * 0.01)
        mask = np.isin(lab, keep).astype(np.uint8)
    return cv2.GaussianBlur(mask * 255, (3, 3), 0)


def neural_alpha(img: Image.Image, mode: str) -> np.ndarray:
    from rembg import new_session, remove
    name = NEURAL[mode]
    with _lock:
        if name not in _sessions:
            _sessions.clear()
            _sessions[name] = new_session(name, providers=["CPUExecutionProvider"])
        mask = remove(img.convert("RGB"), session=_sessions[name], only_mask=True)
    return np.asarray(mask.convert("L"))


def cutout(img: Image.Image, mode: str = "auto", threshold: int = 10) -> tuple[Image.Image, str]:
    used = detect_mode(img) if mode == "auto" else mode
    arr = np.asarray(img).copy()
    if used == "none":
        arr[..., 3] = 255
    elif used == "black":
        arr[..., 3] = key_black(arr[..., :3], threshold)
    elif used in NEURAL:
        arr[..., 3] = neural_alpha(img, used)
    elif used != "alpha":
        raise ValueError(f"unknown background mode {used}")
    if (arr[..., 3] > 127).sum() < 64:
        raise ValueError("Nothing is left after background removal. Choose another method or lower the threshold.")
    return Image.fromarray(arr, "RGBA"), used


def lift_shadows(img: Image.Image, lift: float = 0.0, gamma: float = 1.0) -> Image.Image:
    """Brighten shadows while keeping midtones, highlights and hue.

    lift 0..1 raises dark areas; the small neutral floor matters because TRELLIS
    composites the object on black, where a pure black shadow looks like a hole.
    """
    if lift <= 0 and abs(gamma - 1) < 1e-3:
        return img
    arr = np.asarray(img).astype(np.float32)
    rgb = arr[..., :3] / 255.0
    # mixing in the brightest channel stops dark saturated colours from being over-lifted
    y = 0.5 * rgb.max(axis=2) + 0.5 * (rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32))
    weight = (1.0 - y) ** 3
    target = y + lift * weight * (np.power(y, 0.6) - y) + lift * 0.10 * weight
    target = np.power(np.clip(target, 0, 1), 1.0 / max(gamma, 0.05))
    gain = np.minimum(target / np.maximum(y, 1e-4), 1.8)[..., None]
    # a capped gain keeps the hue; the rest is added as neutral light
    out = rgb * gain + np.maximum(target[..., None] - y[..., None] * gain, 0)
    result = np.concatenate([np.clip(out, 0, 1) * 255.0, arr[..., 3:]], axis=2)
    return Image.fromarray(result.round().astype(np.uint8), "RGBA")


def square_crop(img: Image.Image, ratio: float, size: int | None = None) -> Image.Image:
    """Centre the object on a transparent square; `ratio` = canvas side / object side."""
    alpha = np.asarray(img)[..., 3]
    ys, xs = np.nonzero(alpha > 200)
    if len(xs) == 0:
        ys, xs = np.nonzero(alpha > 0)
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) + 1
    cx, cy = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
    half = side * ratio / 2
    out = img.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half)))
    return out.resize((size, size), Image.LANCZOS) if size else out
