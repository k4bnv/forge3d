"""Smooth out shallow dents and leave the edges alone.

Shape networks leave broad waves on large plain surfaces. Their normals differ from the
surroundings by a few degrees, while real edges and panels differ by much more. So the normals
are averaged over a wide area, but only with similar ones, and the mesh is then
bent to follow them (screened Poisson equation).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

SAMPLES = 80_000
NEIGHBORS = 160


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _average(points, normals, tree, ref, ref_n, radius, spread, check):
    """Mean of the similar normals around every point."""
    out = np.empty_like(normals)
    for s in range(0, len(points), 50_000):
        check()
        part = slice(s, s + 50_000)
        d, i = tree.query(points[part], k=min(NEIGHBORS, len(ref)), workers=-1)
        near = ref_n[i]
        differ = np.einsum("nkc,nc->nk", near, normals[part])
        limit = np.minimum(radius, d[:, -1:])      # where samples are dense, fade out before the last one
        w = np.exp(-2 * (d / limit) ** 2 - (1 - np.clip(differ, -1, 1)) / (1 - np.cos(spread)))
        out[part] = _unit(np.einsum("nk,nkc->nc", w, near) + 1e-9 * normals[part])
    return out


def flatten(v, f, strength: float, check=lambda: None):
    """strength 0..1. The model is expected to be about 2 units long."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import cg
    v, f = np.asarray(v, np.float64), np.asarray(f, np.int64)
    if strength <= 0 or not len(f):
        return v, f
    radius, spread = 0.03 + 0.07 * strength, np.radians(6 + 10 * strength)
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(cross, axis=1)
    normals, centers = _unit(cross), tri.mean(1)
    pick = np.random.default_rng(0).choice(len(f), SAMPLES, p=size / size.sum())
    ref, ref_n = centers[pick], normals[pick]
    tree = cKDTree(ref)
    for _ in range(3):
        ref_n = _average(ref, ref_n, tree, ref, ref_n, radius, spread, check)
    target = _average(centers, normals, tree, ref, ref_n, radius, spread, check)

    # turn every triangle from its old normal to the new one
    axis = np.cross(normals, target)
    cos = np.einsum("ij,ij->i", normals, target)[:, None]
    turn = lambda x: x * cos + np.cross(axis, x) + axis * np.einsum("ij,ij->i", axis, x)[:, None] / (1 + np.maximum(cos, -0.9))
    n = len(v)
    lap, rhs = sp.csr_matrix((n, n)), np.zeros((n, 3))
    for k in range(3):
        a, b, c = f[:, k], f[:, (k + 1) % 3], f[:, (k + 2) % 3]
        edge = v[a] - v[b]
        w = np.clip(np.einsum("ij,ij->i", v[a] - v[c], v[b] - v[c]) / np.maximum(size, 1e-12), 0.02, 5) / 2
        new = turn(edge) * w[:, None]
        for col in range(3):
            rhs[:, col] += np.bincount(a, new[:, col], n) - np.bincount(b, new[:, col], n)
        lap = lap + sp.coo_matrix((np.r_[w, w, -w, -w], (np.r_[a, b, a, b], np.r_[a, b, b, a])), (n, n)).tocsr()
    area = np.bincount(f.ravel(), np.repeat(size / 6, 3), n) + 1e-12
    hold = area / radius ** 2 * 0.05             # keeps the shape where it was
    system = lap + sp.diags(hold)
    scale = sp.diags(1 / system.diagonal())
    out = v.copy()
    for col in range(3):
        check()
        out[:, col] = cg(system, rhs[:, col] + hold * v[:, col], x0=v[:, col], rtol=1e-6, maxiter=400, M=scale)[0]
    return out, f
