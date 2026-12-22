"""Sheets with several views of one object: cutting them up and projecting their colors onto a mesh. CPU only."""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np
from PIL import Image

NAMES = ("front", "left", "back", "right", "top", "bottom")
SHAPE = NAMES[:4]           # what Hunyuan3D-2mv understands
TOLERANCE = 22              # difference from the background color, 0..255
RENDER = 1024               # pixels along the longest side of the depth maps

# right, up and towards the camera in glTF axes (Y up, the front looks along +Z).
# "left" is the left side of the object itself: in the picture its front points to the left.
CAMERAS = {
    "front": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "back": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "left": ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    "right": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    "top": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "bottom": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
}


# --------------------------------------------------------------- cutting the sheet
def _mask(img: Image.Image) -> np.ndarray | None:
    """Everything that is not the flat background, or None if the background is not flat."""
    arr = np.asarray(img)
    if (arr[..., 3] < 250).mean() > 0.01:
        return arr[..., 3] > 127
    rgb = arr[..., :3].astype(np.int16)
    rim = np.concatenate([rgb[:4].reshape(-1, 3), rgb[-4:].reshape(-1, 3), rgb[:, :4].reshape(-1, 3), rgb[:, -4:].reshape(-1, 3)])
    base = np.median(rim, axis=0)
    noise = np.abs(rim - base).max(axis=1)
    if (noise > TOLERANCE).mean() > 0.03:
        return None
    limit = float(np.clip(np.percentile(noise, 99) + 4, 6, TOLERANCE))
    soft = cv2.GaussianBlur(arr[..., :3], (3, 3), 0).astype(np.float32)
    r = max(1, round(max(img.size) / 800))
    empty = np.abs(soft - base).max(axis=2) <= limit
    empty = cv2.copyMakeBorder(empty.astype(np.uint8), 4 * r, 4 * r, 4 * r, 4 * r, cv2.BORDER_CONSTANT, value=1)
    # A panel may have the color of the background. Only what a round brush reaches from the border is empty,
    # so a leak through a pinhole in the outline does not eat the panel.
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    _, labels = cv2.connectedComponents(cv2.erode(empty, brush), connectivity=4)
    outside = cv2.dilate((labels == labels[0, 0]).astype(np.uint8), brush) & empty
    return outside[4 * r:-4 * r, 4 * r:-4 * r] == 0


def split(img: Image.Image) -> list[dict]:
    """Views on a sheet in reading order: [{"box": [x0, y0, x1, y1], "name": guess}]. Empty if it is no sheet."""
    mask = _mask(img)
    if mask is None:
        return []
    gap = max(3, round(max(img.size) / 250))        # loose antennas belong to their view
    near = cv2.dilate(mask.astype(np.uint8), np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(near)
    found = []
    for i in range(1, count):
        x, y, w, h, _ = stats[i]
        own = mask[y:y + h, x:x + w] & (labels[y:y + h, x:x + w] == i)
        if own.sum() < 0.004 * mask.size:
            continue
        ys, xs = np.nonzero(own)
        found.append((int(own.sum()), [int(x + xs.min()), int(y + ys.min()), int(x + xs.max() + 1), int(y + ys.max() + 1)]))
    # captions and scale figures are much smaller than the views
    boxes = [box for area, box in found if area > 0.12 * max(a for a, _ in found)]
    if not 2 <= len(boxes) <= 8:
        return []
    rows: list[list] = []
    for box in sorted(boxes, key=lambda b: b[1] + b[3]):
        if rows and (box[1] + box[3]) / 2 < max(b[3] for b in rows[-1]):
            rows[-1].append(box)
        else:
            rows.append([box])
    boxes = [b for row in rows for b in sorted(row)]
    return [{"box": b, "name": n} for b, n in zip(boxes, _guess([mask[b[1]:b[3], b[0]:b[2]] for b in boxes]))]


def _guess(masks: list[np.ndarray]) -> list[str]:
    """Names by silhouette: the sides mirror each other, front and back are as tall as the sides."""
    n = len(masks)
    if n < 4:
        return [["front", "back"], ["front", "left", "back"]][n - 2]
    small = [cv2.resize(m.astype(np.uint8), (96, 96), interpolation=cv2.INTER_AREA) > 0 for m in masks]

    def same(a, b):
        return (a & b).sum() / max((a | b).sum(), 1)

    shape = [np.log(m.shape[1] / m.shape[0]) for m in masks]
    height = [np.log(m.shape[0]) for m in masks]

    def as_sides(i, j):
        own = (same(small[i], small[i][:, ::-1]) + same(small[j], small[j][:, ::-1])) / 2
        return same(small[i], small[j][:, ::-1]) - 0.7 * own - abs(shape[i] - shape[j])

    sides = max(combinations(range(n), 2), key=lambda p: as_sides(*p))
    rest = [i for i in range(n) if i not in sides]
    tall = (height[sides[0]] + height[sides[1]]) / 2
    faces = min(combinations(rest, 2), key=lambda p: (
        abs(height[p[0]] - tall) + abs(height[p[1]] - tall) + abs(shape[p[0]] - shape[p[1]]), p))
    names = ["skip"] * n
    for pair, titles in ((sides, ("left", "right")), (faces, ("front", "back")),
                         ([i for i in rest if i not in faces][:2], ("top", "bottom"))):
        for i, title in zip(pair, titles):
            names[i] = title
    return names


def cut(img: Image.Image, boxes: list) -> list[Image.Image]:
    """The views one by one, with a transparent background and a small margin."""
    arr, mask, pad, out = np.asarray(img).copy(), _mask(img), 4, []
    arr[..., 3] = np.minimum(arr[..., 3], mask.astype(np.uint8) * 255)
    for x0, y0, x1, y1 in boxes:
        own = cv2.copyMakeBorder(arr[y0:y1, x0:x1], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
        out.append(Image.fromarray(own, "RGBA"))
    return out


def problem(names: list[str]) -> str | None:
    """Why these names cannot be used, or None."""
    used = [n for n in names if n != "skip"]
    if len(set(used)) < len(used):
        return "Two views have the same name"
    if "front" not in used:
        return "Choose the front view"
    if len(set(used) & set(SHAPE)) < 2:
        return "The shape needs at least one more view: left, back or right"
    return None


# ----------------------------------------------------- fitting the views to a mesh
SPAN = 2.3                  # units shown by a map; the object is 2 units long


def _axes(name: str) -> np.ndarray:
    return np.array(CAMERAS[name], np.float64)


def _pixels(p: np.ndarray, size: int) -> np.ndarray:
    """Right and up in units to x and y in pixels."""
    return np.stack([p[..., 0] / SPAN + 0.5, 0.5 - p[..., 1] / SPAN], -1) * size


def _depth(v, f, axes, size: int) -> np.ndarray:
    """Distance towards the camera per pixel, -10 where there is nothing."""
    from .raster import rasterize_clip
    p = v @ axes.T
    clip = np.column_stack([p[:, 0] / SPAN * 2, -p[:, 1] / SPAN * 2, -p[:, 2] / 4, np.ones(len(p))])
    face, bary = rasterize_clip(clip, f, size, size)
    out = np.full((size, size), -10.0, np.float32)
    hit = face > 0
    out[hit] = np.einsum("ij,ij->i", bary[hit], p[:, 2][f[face[hit] - 1]])
    return out


def _pick(image: np.ndarray, xy: np.ndarray, mode=cv2.INTER_LINEAR) -> np.ndarray:
    """Values of an image at arbitrary points. In parts: OpenCV takes at most 32767 per row."""
    xy = xy.astype(np.float32)
    return np.concatenate([
        cv2.remap(image, xy[i:i + 30000, 0][None], xy[i:i + 30000, 1][None], mode, borderMode=cv2.BORDER_REPLICATE)[0]
        for i in range(0, len(xy), 30000)])


def _box(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float64)


def _place(picture: np.ndarray, box: np.ndarray, size: int) -> np.ndarray:
    """Outline of the picture stretched into `box` of a map."""
    x0, y0, x1, y1 = _box(picture[..., 3] > 127)
    m = np.array([[(box[2] - box[0]) / (x1 - x0), 0, 0], [0, (box[3] - box[1]) / (y1 - y0), 0]])
    m[:, 2] = box[0] - m[0, 0] * x0, box[1] - m[1, 1] * y0
    return cv2.warpAffine(picture[..., 3], m, (size, size), flags=cv2.INTER_AREA) > 127


def _outline(mask: np.ndarray):
    """Outline points and their outward directions."""
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    ring = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    ys, xs = np.nonzero(ring)
    n = -np.stack([gx[ys, xs], gy[ys, xs]], 1)
    return np.stack([xs, ys], 1).astype(np.float32), n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)


def follow(source: np.ndarray, target: np.ndarray, reach: float = 0.08) -> np.ndarray:
    """Smooth shift per pixel that moves the outline of `source` onto the outline of `target`."""
    from scipy.spatial import cKDTree
    size = source.shape[0]
    shift = np.zeros((size, size, 2), np.float32)
    here, facing = _outline(source)
    there, wanted = _outline(target)
    tree = cKDTree(there)
    at = here.astype(int)
    for sigma in (0.08, 0.06, 0.04, 0.03, 0.02, 0.015):
        moved = here + shift[at[:, 1], at[:, 0]]
        dist, near = tree.query(moved, k=12, distance_upper_bound=reach * size)
        near = np.where(np.isfinite(dist), near, 0)
        fits = np.isfinite(dist) & (np.einsum("ijk,ik->ij", wanted[near], facing) > 0.6)
        first = fits.argmax(1)
        ok = fits.any(1)
        step = there[near[np.arange(len(near)), first]] - moved
        total = np.zeros((size, size, 3), np.float32)
        total[at[ok, 1], at[ok, 0]] = np.column_stack([step[ok], np.ones(ok.sum())])
        # blurring small maps is much faster and just as smooth
        small = cv2.resize(total, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma * size / 4)
        floor = 0.05 * small[..., 2].max() + 1e-9           # fades out far from the outline
        shift += cv2.resize(small[..., :2] / (small[..., 2:] + floor), (size, size), interpolation=cv2.INTER_LINEAR)
    return shift


def _overlap(a, b) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def turned(v, f, name: str, picture: np.ndarray) -> tuple[np.ndarray, float]:
    """Top and bottom views come in any rotation: pick the one whose outline fits best."""
    axes = _axes(name)
    best = None
    for quarter in range(4 if name in ("top", "bottom") else 1):
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][quarter]
        turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) @ axes
        seen = _depth(v, f, turn, 256) > -9
        box = _box(seen)
        x0, y0, x1, y1 = _box(picture[..., 3] > 127)
        stretch = abs(np.log((box[2] - box[0]) / (box[3] - box[1]) * (y1 - y0) / (x1 - x0)))
        score = _overlap(seen, _place(picture, box, 256)) - stretch
        if best is None or score > best[1] + 0.01:
            best = (turn, score)
    return best


def paint(v, f, uv, pictures: dict[str, np.ndarray], size: int, log=lambda s: None, check=lambda: None,
          scale: int = 1) -> Image.Image:
    """Texture from the views themselves. What no view shows takes the color of the nearest painted spot.

    `scale`: how many times the pictures were enlarged.
    """
    from scipy.spatial import cKDTree
    from .meshops import dilate
    from .postprocess import vertex_normals
    from .raster import rasterize_uv
    v, f = np.asarray(v, np.float64), np.asarray(f, np.int64)
    # vertices doubled along UV seams share one normal
    _, first, weld = np.unique(np.round(v * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    weld = weld.reshape(-1)
    normals = vertex_normals(v[first], weld[f])[weld]
    face, bary = rasterize_uv(uv, f, size, True)
    mask = face > 0
    corners = f[face[mask] - 1]
    points = np.einsum("ij,ijk->ik", bary[mask], v[corners])
    normal = np.einsum("ij,ijk->ik", bary[mask], normals[corners])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    color, trust = np.zeros((len(points), 3), np.float32), np.zeros(len(points), np.float32)
    for name, picture in pictures.items():
        check()
        axes, _ = turned(v, f, name, picture)
        depth = _depth(v, f, axes, RENDER)
        seen = depth > -9
        box = _box(seen)
        shift = follow(seen, _place(picture, box, RENDER), 0.05)
        # trust fades towards outlines and depth steps, where picture and mesh disagree most
        steps = cv2.dilate(depth, np.ones((3, 3), np.uint8)) - cv2.erode(depth, np.ones((3, 3), np.uint8)) > 0.04
        inner = cv2.distanceTransform((seen & ~steps).astype(np.uint8), cv2.DIST_L2, 5) / (0.012 * RENDER)
        facing = np.clip((normal @ axes[2] - 0.15) / 0.85, 0, 1)
        ours = np.flatnonzero(facing > 0)
        facing = facing[ours]
        p = points[ours] @ axes.T
        at = _pixels(p, RENDER)
        front = _pick(cv2.dilate(depth, np.ones((3, 3), np.uint8)), at, cv2.INTER_NEAREST) - p[:, 2] < 0.012 + 0.02 * (1 - facing)
        ours, facing, at = ours[front], facing[front], at[front]
        if not len(ours):
            continue
        to = at + _pick(shift, at)
        x0, y0, x1, y1 = _box(picture[..., 3] > 127)
        to = np.stack([x0 + (to[:, 0] - box[0]) * (x1 - x0) / (box[2] - box[0]),
                       y0 + (to[:, 1] - box[1]) * (y1 - y0) / (box[3] - box[1])], 1).astype(np.float32) - 0.5
        # the outermost pixels are mixed with the background of the sheet
        inside = cv2.distanceTransform((picture[..., 3] > 127).astype(np.uint8), cv2.DIST_L2, 5) - 1.5 * scale
        inside /= max(0.006 * max(x1 - x0, y1 - y0), 1.5 * scale)
        weight = (facing ** 4 * np.clip(_pick(inner, at), 0.05, 1) * np.clip(_pick(inside, to), 0, 1)).astype(np.float32)
        color[ours] += _pick(picture[..., :3], to, cv2.INTER_CUBIC).astype(np.float32) * weight[:, None]
        trust[ours] += weight
    good = trust > 1e-3
    if (trust > 0.02).sum() < 6:
        raise RuntimeError("The views do not fit the shape. Check their names.")
    color[good] /= trust[good, None]
    log(f"Views cover {100 * good.mean():.0f}% of the surface")
    if not good.all():
        source = np.flatnonzero(trust > 0.02)
        source = source[::max(1, len(source) // 400_000)]
        check()
        # Searched for the vertices only: a large texture has millions of hidden texels.
        # The normal keeps colors from crossing thin walls.
        dist, near = cKDTree(np.column_stack([points[source], 0.1 * normal[source]])).query(
            np.column_stack([v, 0.1 * normals]), k=min(6, len(source)), workers=-1)
        w = 1 / np.maximum(dist, 1e-4) ** 2
        fill = np.einsum("ij,ijk->ik", w / w.sum(1, keepdims=True), color[source[near]])
        color[~good] = np.einsum("ij,ijk->ik", bary[mask][~good], fill[corners[~good]])
    tex = np.zeros((size, size, 3), np.uint8)
    tex[mask] = np.clip(color + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(dilate(tex, mask))
