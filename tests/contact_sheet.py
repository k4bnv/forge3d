"""Render a GLB from four sides with the built-in rasterizer:  python -m tests.contact_sheet in.glb out.png"""
import sys

import numpy as np
import trimesh
from PIL import Image

from backend.raster import rasterize_clip


def view(mesh, azim, elev, size=480, textured=True):
    a, e = np.radians(azim), np.radians(elev)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    rot = (rx @ ry)
    p = np.asarray(mesh.vertices) @ rot.T
    clip = np.column_stack([p[:, 0] / 1.5, -p[:, 1] / 1.5, -p[:, 2] / 3, np.ones(len(p))])
    idx, bary = rasterize_clip(clip, mesh.faces, size, size)
    m = idx > 0
    tri = mesh.faces[idx[m] - 1]
    n = np.einsum("ij,ijk->ik", bary[m], np.asarray(mesh.vertex_normals)[tri]) @ rot.T
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    shade = 0.35 + 0.65 * np.clip(n @ np.array([0.4, 0.5, 0.77]), 0, 1)
    col = np.full((m.sum(), 3), 0.75)
    tex = mesh.visual.material.baseColorTexture
    if textured and tex is not None:
        img = np.asarray(tex.convert("RGB")) / 255
        uv = np.einsum("ij,ijk->ik", bary[m], np.asarray(mesh.visual.uv)[tri])
        h, w = img.shape[:2]
        col = img[np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]
    out = np.full((size, size, 3), 0.22)
    out[m] = col * shade[:, None] if not (textured and tex is not None) else col * (0.5 + 0.5 * shade[:, None])
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


if __name__ == "__main__":
    mesh = trimesh.load(sys.argv[1], force="mesh", process=False)
    angles = [(0, 15), (-40, 25), (180, 15), (90, 15)]
    rows = [np.hstack([view(mesh, a, e, textured=t) for a, e in angles]) for t in (True, False)]
    Image.fromarray(np.vstack(rows)).save(sys.argv[2])
