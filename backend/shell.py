"""One closed outer surface from the voxels of TRELLIS.2.

Its raw mesh is a stack of open sheets: a visible one, dark hidden ones a voxel
or two behind it, and pinholes. Decimated as it is, the sheets fuse and the inner
colors show through. Here air is poured around the object instead, gaps are
sealed, and the border of the air becomes the mesh. Runs on the CPU.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree

EMPTY, MATTER, AIR, MARGIN = 0, 1, 2, 3
GRID = 1024         # cells along the longest side at most: about 1 GB in the worst case
VIEWS = 48


@njit(parallel=True, cache=True)
def _spread(g, r, source, over, to):
    """Cells equal to `over` in the box of radius r around any `source` become `to`."""
    nx, ny, nz = g.shape
    m = np.zeros((nx, ny, nz), np.uint8)
    far = 1 << 30
    for x in prange(nx):
        for y in range(ny):
            last = -far
            for z in range(nz):
                if g[x, y, z] == source:
                    last = z
                if z - last <= r:
                    m[x, y, z] = 1
            last = far
            for z in range(nz - 1, -1, -1):
                if g[x, y, z] == source:
                    last = z
                if last - z <= r:
                    m[x, y, z] = 1
        for step in (1, -1):
            last_y = np.full(nz, -far)
            for i in range(ny):
                y = i if step == 1 else ny - 1 - i
                for z in range(nz):
                    if m[x, y, z] & 1:
                        last_y[z] = i
                    if i - last_y[z] <= r:
                        m[x, y, z] |= 2
    for y in prange(ny):
        for step in (1, -1):
            last_x = np.full(nz, -far)
            for i in range(nx):
                x = i if step == 1 else nx - 1 - i
                for z in range(nz):
                    if m[x, y, z] & 2:
                        last_x[z] = i
                    if i - last_x[z] <= r and g[x, y, z] == over:
                        g[x, y, z] = to


@njit(cache=True)
def _pour(g):
    """Fill the empty space connected to the corner with air, one run along z at a time."""
    nx, ny, nz = g.shape
    stack = np.empty(1 << 20, np.int64)
    stack[0], top = 0, 1
    g[0, 0, 0] = AIR
    while top:
        top -= 1
        x, y, z = stack[top] // (ny * nz), stack[top] // nz % ny, stack[top] % nz
        a = b = z
        while a > 0 and g[x, y, a - 1] == EMPTY:
            a -= 1
            g[x, y, a] = AIR
        while b < nz - 1 and g[x, y, b + 1] == EMPTY:
            b += 1
            g[x, y, b] = AIR
        if top + 4 * nz > len(stack):
            bigger = np.empty(2 * len(stack) + 4 * nz, np.int64)
            bigger[:top] = stack[:top]
            stack = bigger
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            i, j = x + dx, y + dy
            if i < 0 or j < 0 or i >= nx or j >= ny:
                continue
            inside = False
            for k in range(a, b + 1):
                if g[i, j, k] != EMPTY:
                    inside = False
                elif not inside:
                    inside = True
                    g[i, j, k] = AIR
                    stack[top] = (i * ny + j) * nz + k
                    top += 1
                    # the rest of this run is filled when it is taken from the stack
    return


@njit(parallel=True, cache=True)
def _touches_air(g, cells):
    out = np.zeros(len(cells), np.bool_)
    for i in prange(len(cells)):
        x, y, z = cells[i]
        for a in range(x - 1, x + 2):
            for b in range(y - 1, y + 2):
                for c in range(z - 1, z + 2):
                    if g[a, b, c] == AIR:
                        out[i] = True
    return out


@njit(parallel=True, cache=True)
def _halve(g):
    """Solid if any of the eight cells is not air."""
    nx, ny, nz = (g.shape[0] + 1) // 2, (g.shape[1] + 1) // 2, (g.shape[2] + 1) // 2
    out = np.zeros((nx, ny, nz), np.int8)
    for x in prange(nx):
        for y in range(ny):
            for z in range(nz):
                out[x, y, z] = (g[2 * x:2 * x + 2, 2 * y:2 * y + 2, 2 * z:2 * z + 2] != AIR).any()
    return out


def surface_net(solid: np.ndarray):
    """Surface nets of a 0/1 volume with an empty border. Faces look outwards."""
    nx, ny, nz = solid.shape
    stride = np.array([ny * nz, nz, 1])
    quads = []
    for axis in range(3):
        step = np.diff(solid, axis=axis)
        u, w = stride[(axis + 1) % 3], stride[(axis + 2) % 3]
        for sign in (1, -1):
            p = np.stack(np.nonzero(step == sign), 1) @ stride
            ring = [p, p - u, p - u - w, p - w]
            quads.append(np.stack(ring if sign < 0 else ring[::-1], 1))
    quads = np.concatenate(quads)
    used = np.zeros(solid.size, bool)
    used[quads.reshape(-1)] = True
    cubes = np.flatnonzero(used)
    number = np.zeros(solid.size, np.int32)
    number[cubes] = np.arange(len(cubes))
    quads = number[quads]
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    value = solid.reshape(-1)[cubes[:, None] + corners @ stride]
    total, count = np.zeros((len(cubes), 3)), np.zeros((len(cubes), 1))
    for i in range(8):
        for j in range(i + 1, 8):
            if np.abs(corners[i] - corners[j]).sum() == 1:
                crossed = (value[:, i] != value[:, j])[:, None]
                total += crossed * (corners[i] + corners[j]) / 2
                count += crossed
    base = np.stack([cubes // stride[0], cubes // nz % ny, cubes % nz], 1)
    return base + total / count + 0.5, np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


@njit(cache=True)
def _depth(x, y, z, size):
    out = np.full((size, size), -1e9, np.float32)
    for i in range(len(x)):
        if z[i] > out[y[i], x[i]]:
            out[y[i], x[i]] = z[i]
    return out


def visible(v, f, spacing: float):
    """Vertices seen from outside. The mesh is so dense that dots one spacing wide hide what is behind."""
    normal = np.zeros_like(v)
    flat = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for i in range(3):
        for axis in range(3):
            normal[:, axis] += np.bincount(f[:, i], flat[:, axis], minlength=len(v))
    v, normal = v.astype(np.float32), normal.astype(np.float32)
    seen = np.zeros(len(v), bool)
    turn = np.arange(VIEWS) * np.pi * (3 - 5 ** 0.5)
    height = 1 - (np.arange(VIEWS) + 0.5) * 2 / VIEWS
    ring = np.sqrt(1 - height ** 2)
    size = int(3.5 / spacing) + 3                   # the object fits a sphere of radius sqrt(3)
    for eye in np.column_stack([np.cos(turn) * ring, height, np.sin(turn) * ring]):
        side = np.cross(eye, np.eye(3)[np.abs(eye).argmin()])
        side /= np.linalg.norm(side)
        p = v @ np.stack([side, np.cross(eye, side), eye], 1).astype(np.float32)
        x, y = (((p[:, i] + 1.75) / spacing).astype(np.int32) + 1 for i in (0, 1))
        front = normal @ eye.astype(np.float32) > 0
        depth = _depth(x, y, p[:, 2], size)
        depth = np.maximum(depth, minimum_filter(maximum_filter(depth, 3), 3))
        seen |= front & (p[:, 2] > depth[y, x] - 2 * spacing)
    return seen


def outer_shell(points: np.ndarray, cell: float, target_faces: int, log=lambda s: None, check=lambda: None):
    """Mesh the outside of a voxel cloud whose longest side is 2 units.

    Returns vertices, faces and a mask of the points that lie on the outside.
    """
    import fast_simplification
    cell = max(cell, 2 / GRID)
    seal = 3 if cell < 3 / GRID else 2              # gaps up to twice this many cells are closed
    low = points.min(axis=0) - cell * (2 * seal + 4)
    cells = np.floor((points - low) / cell).astype(np.int32)
    grid = np.zeros(cells.max(axis=0) + 2 * seal + 6, np.uint8)
    grid[tuple(cells.T)] = MATTER
    _spread(grid, seal, MATTER, EMPTY, MARGIN)
    check()
    _pour(grid)
    check()
    _spread(grid, seal, AIR, MARGIN, AIR)
    outside = _touches_air(grid, cells)
    check()
    v, f = surface_net(_halve(grid))
    del grid
    v = v * 2 * cell + low
    check()

    keep = visible(v, f, 2.4 * cell)
    keep[f[keep[f].any(axis=1)]] = True             # one ring more, or grooves would get holes
    f = f[keep[f].any(axis=1)]
    check()
    # back onto the real surface; a small rest keeps the two sides of thin walls apart
    surface = points[outside]
    dist, idx = cKDTree(surface, balanced_tree=False, compact_nodes=False).query(
        v, k=4, distance_upper_bound=4 * cell, workers=-1)
    found = np.isfinite(dist)
    weight = np.where(found, 1 / np.maximum(dist, 0.2 * cell) ** 2, 0)
    total = weight.sum(axis=1)
    near = np.einsum("ij,ijk->ik", weight, surface[np.where(found, idx, 0)])
    hit = total > 0
    v[hit] = 0.8 * near[hit] / total[hit, None] + 0.2 * v[hit]
    check()
    log(f"Outer shell: {len(f):,} faces")
    middle = max(300_000, 4 * target_faces)         # MeshLab is more exact, but slow on millions of faces
    if len(f) > middle:
        v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_count=middle, agg=3)
    return np.asarray(v, np.float64), np.asarray(f, np.int64), outside
