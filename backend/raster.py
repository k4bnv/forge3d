"""Triangle rasterizer on the CPU (Numba, multi-threaded).

Replaces nvdiffrast / custom_rasterizer / texture_baker, which all need a C++
or CUDA compiler on Windows. It uses no video memory.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

BANDS = 64


@njit(parallel=True, fastmath=False, cache=True)
def _raster(pts, faces, width, height, use_z):
    """pts: [V,3] pixel x, pixel y, depth. Returns face index + 1 and barycentrics."""
    findex = np.zeros((height, width), np.int32)
    bary = np.zeros((height, width, 3), np.float32)
    nf = faces.shape[0]
    for band in prange(BANDS):
        y_lo = height * band // BANDS
        y_hi = height * (band + 1) // BANDS
        zbuf = np.full((y_hi - y_lo, width), np.inf)
        for f in range(nf):
            ax, ay, az = pts[faces[f, 0], 0], pts[faces[f, 0], 1], pts[faces[f, 0], 2]
            bx, by, bz = pts[faces[f, 1], 0], pts[faces[f, 1], 1], pts[faces[f, 1], 2]
            cx, cy, cz = pts[faces[f, 2], 0], pts[faces[f, 2], 1], pts[faces[f, 2], 2]
            y0 = max(y_lo, int(np.floor(min(ay, by, cy) - 0.5)))
            y1 = min(y_hi - 1, int(np.ceil(max(ay, by, cy) - 0.5)))
            if y0 > y1:
                continue
            area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if area == 0.0:
                continue
            x0 = max(0, int(np.floor(min(ax, bx, cx) - 0.5)))
            x1 = min(width - 1, int(np.ceil(max(ax, bx, cx) - 0.5)))
            inv = 1.0 / area
            for y in range(y0, y1 + 1):
                py = y + 0.5
                for x in range(x0, x1 + 1):
                    px = x + 0.5
                    b = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) * inv
                    if b < -1e-9:
                        continue
                    c = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) * inv
                    if c < -1e-9:
                        continue
                    a = 1.0 - b - c
                    if a < -1e-9:
                        continue
                    z = a * az + b * bz + c * cz if use_z else 0.0
                    if z < zbuf[y - y_lo, x]:
                        zbuf[y - y_lo, x] = z
                        findex[y, x] = f + 1
                        bary[y, x, 0] = a
                        bary[y, x, 1] = b
                        bary[y, x, 2] = c
    return findex, bary


def rasterize_clip(pos: np.ndarray, tri: np.ndarray, height: int, width: int):
    """Clip-space rasterization with the conventions of Hunyuan's custom_rasterizer."""
    pos = pos.astype(np.float64)
    w = pos[:, 3:4]
    ndc = pos[:, :3] / w
    pts = np.empty_like(ndc)
    pts[:, 0] = (ndc[:, 0] * 0.5 + 0.5) * (width - 1) + 0.5
    pts[:, 1] = (ndc[:, 1] * 0.5 + 0.5) * (height - 1) + 0.5
    pts[:, 2] = ndc[:, 2] * 0.49999 + 0.5
    tri = np.ascontiguousarray(tri, dtype=np.int32)
    findex, bary = _raster(pts, tri, width, height, True)
    if not np.allclose(w, w[0]):  # perspective-correct interpolation
        mask = findex > 0
        persp = bary[mask] / w[:, 0][tri[findex[mask] - 1]]
        bary[mask] = (persp / persp.sum(1, keepdims=True)).astype(np.float32)
    return findex, bary


def rasterize_uv(uv: np.ndarray, tri: np.ndarray, size: int, flip_v: bool):
    """Rasterize a UV atlas; returns (face index + 1, barycentrics) per texel."""
    pts = np.zeros((len(uv), 3), np.float64)
    pts[:, 0] = uv[:, 0].astype(np.float64) * size
    v = uv[:, 1].astype(np.float64)
    pts[:, 1] = (1.0 - v if flip_v else v) * size
    return _raster(pts, np.ascontiguousarray(tri, dtype=np.int32), size, size, False)


@njit(cache=True)
def vertex_inpaint(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx):
    """Fast equivalent of Hunyuan's meshVerticeInpaint ("smooth")."""
    h, w, ch = texture.shape
    nv, nf = vtx_pos.shape[0], uv_idx.shape[0]
    seen = np.zeros(nv, np.uint8)
    color = np.zeros((nv, ch), np.float32)
    todo = np.empty(nf * 3, np.int64)
    n_todo = 0
    start = np.zeros(nv + 1, np.int64)
    for f in range(nf):
        for k in range(3):
            start[pos_idx[f, k] + 1] += 1
    for i in range(nv):
        start[i + 1] += start[i]
    fill = start.copy()
    neighbour = np.empty(nf * 3, np.int64)
    for f in range(nf):
        for k in range(3):
            ui, vi = uv_idx[f, k], pos_idx[f, k]
            col = int(round(vtx_uv[ui, 0] * (w - 1)))
            row = int(round((1.0 - vtx_uv[ui, 1]) * (h - 1)))
            if mask[row, col] > 0:
                seen[vi] = 1
                for c in range(ch):
                    color[vi, c] = texture[row, col, c]
            else:
                todo[n_todo] = vi
                n_todo += 1
            neighbour[fill[vi]] = pos_idx[f, (k + 1) % 3]
            fill[vi] += 1
    smooth, last = 2, 0
    while smooth > 0:
        missing = 0
        for t in range(n_todo):
            vi = todo[t]
            acc = np.zeros(ch, np.float64)
            total = 0.0
            for e in range(start[vi], start[vi + 1]):
                ni = neighbour[e]
                if seen[ni]:
                    d2 = 0.0
                    for c in range(3):
                        d2 += (vtx_pos[vi, c] - vtx_pos[ni, c]) ** 2
                    weight = 1.0 / max(d2, 1e-8)
                    for c in range(ch):
                        acc[c] += color[ni, c] * weight
                    total += weight
            if total > 0:
                for c in range(ch):
                    color[vi, c] = acc[c] / total
                seen[vi] = 1
            else:
                missing += 1
        smooth += -1 if missing == last else 1
        last = missing
    new_tex, new_mask = texture.copy(), mask.copy()
    for f in range(nf):
        for k in range(3):
            ui, vi = uv_idx[f, k], pos_idx[f, k]
            if seen[vi]:
                col = int(round(vtx_uv[ui, 0] * (w - 1)))
                row = int(round((1.0 - vtx_uv[ui, 1]) * (h - 1)))
                for c in range(ch):
                    new_tex[row, col, c] = color[vi, c]
                new_mask[row, col] = 255
    return new_tex, new_mask
