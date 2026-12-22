"""Optional last steps on the CPU: quad topology and a normal map with the detail lost in decimation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import meshops
from .raster import rasterize_uv

PUFF = 0.3              # of the quad size
MIDDLE = 300_000        # faces kept for the exact but slow MeshLab, and for rebuilding a finished model


@dataclass
class Detail:
    """The dense surface behind a finished model."""
    vertices: np.ndarray        # moderately dense mesh, input for a rebuild
    faces: np.ndarray
    points: np.ndarray          # dense surface points and their normals
    normals: np.ndarray

    @classmethod
    def of(cls, v, f, target_faces: int = 0) -> "Detail":
        import fast_simplification
        v, f = np.asarray(v, np.float32), np.asarray(f, np.int32)
        points, normals = v, vertex_normals(v, f)
        for _ in range(3):          # evens out the steps of the voxel grid
            total = np.stack([sum(np.bincount(f[:, i], normals[f].sum(1)[:, axis], minlength=len(v)) for i in range(3))
                              for axis in range(3)], 1)
            normals = _unit(total).astype(np.float32)
        middle = max(MIDDLE, 4 * target_faces)
        if len(f) > middle:
            v, f = fast_simplification.simplify(v, f, target_count=middle, agg=3)
        return cls(v, f, points, normals)

    def flattened(self, strength: float, check=lambda: None) -> "Detail":
        """The same surface without shallow dents. The original stays as it is, so the strength can be changed later."""
        from .dents import flatten
        return Detail.of(*flatten(self.vertices, self.faces, strength, check), len(self.faces))

    def save(self, path: Path) -> None:
        # everything fits a cube of 2 units, so 16 bits are exact to 0.00004
        np.savez(path, v=self.vertices.astype(np.float32), f=self.faces.astype(np.int32),
                 p=np.round(np.clip(self.points, -1.2, 1.2) * 27000).astype(np.int16),
                 n=np.round(self.normals * 32767).astype(np.int16))

    @classmethod
    def load(cls, path: Path) -> "Detail":
        with np.load(path) as d:
            return cls(d["v"], d["f"], d["p"].astype(np.float32) / 27000, d["n"].astype(np.float32) / 32767)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def vertex_normals(v, f):
    flat = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.stack([sum(np.bincount(f[:, i], flat[:, axis], minlength=len(v)) for i in range(3))
                    for axis in range(3)], 1)
    return _unit(out).astype(np.float32)


def winding(points, normals, size: int = 256):
    """How much of the view around each cell is covered by the inner side of the surface: 1 inside, 0 outside.

    Openings get a smooth cover at 0.5. `normals` are scaled by the area they stand for.
    Returns the grid, the center of its first cell and the cell size.
    """
    from scipy import fft
    h = float(np.ptp(points, axis=0).max()) / (size * 0.75)     # the rest keeps periodic copies away
    low = (points.min(axis=0) + points.max(axis=0)) / 2 - h * size / 2
    at = np.ravel_multi_index(np.floor((points - low) / h).astype(np.int64).T, (size,) * 3)
    k = [2 * np.pi * fft.fftfreq(size, h).astype(np.float32), 2 * np.pi * fft.rfftfreq(size, h).astype(np.float32)]
    k = [k[0][:, None, None], k[0][None, :, None], k[1][None, None, :]]
    square = k[0] ** 2 + k[1] ** 2 + k[2] ** 2
    total = np.zeros(square.shape, np.complex64)
    for axis in range(3):
        flux = np.bincount(at, normals[:, axis], minlength=size ** 3).reshape((size,) * 3).astype(np.float32) / h ** 3
        total += 1j * k[axis] * fft.rfftn(flux, workers=-1)
    square[0, 0, 0] = 1
    total *= np.exp(-square * (0.7 * h) ** 2 / 2) / square
    total[0, 0, 0] = 0
    grid = fft.irfftn(total, (size,) * 3, workers=-1)
    return grid - grid[0, 0, 0], low + h / 2, h


def inflate(v, f, distance: float, cell: float):
    """Closed surface at `distance` outside of the mesh, without anything hidden inside."""
    from scipy.ndimage import distance_transform_edt, label
    from skimage.measure import marching_cubes
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    flat = np.cross(b - a, c - a)
    area = np.linalg.norm(flat, axis=1) / 2
    rng = np.random.default_rng(0)
    face = rng.choice(len(f), int(6 * area.sum() / cell ** 2), p=area / area.sum())
    r = rng.random((2, len(face), 1))
    r = np.where(r.sum(0) > 1, 1 - r, r)
    points = a[face] + r[0] * (b - a)[face] + r[1] * (c - a)[face]
    pad = int(np.ceil(distance / cell)) + 3
    low = v.min(axis=0) - pad * cell
    at = np.floor((points - low) / cell).astype(np.int32)
    empty = np.ones(at.max(axis=0) + pad + 1, bool)
    empty[tuple(at.T)] = False
    field = distance_transform_edt(empty).astype(np.float32) * cell
    # the mesh may be open where nobody can look, so the inside is walled off by the direction of the faces
    band = np.argwhere((field > distance) & (field < distance + 2.5 * cell))
    away = (band + 0.5) * cell + low
    near = cKDTree(points[::2], balanced_tree=False, compact_nodes=False).query(away, workers=-1)[1] * 2
    wall = band[np.einsum("ij,ij->i", away - points[near], flat[face[near]]) < 0]
    field[tuple(wall.T)] = distance * 0.9
    around, start, h = winding(points, flat[face] / np.linalg.norm(flat[face], axis=1, keepdims=True) * area.sum() / len(face))
    x, y, z = ((((np.arange(n) + 0.5) * cell + low[i] - start[i]) / h).round().astype(int).clip(0, len(around) - 1)
               for i, n in enumerate(field.shape))
    for layer, row in zip(field, x):            # one layer at a time, the whole grid would take gigabytes
        layer[(layer >= distance + 2 * cell) & (around[row][np.ix_(y, z)] > 0.5)] = distance * 0.9
    del around
    parts, _ = label(field > distance)
    field[parts != parts[0, 0, 0]] = np.minimum(field[parts != parts[0, 0, 0]], distance * 0.9)
    nv, nf, _, _ = marching_cubes(field, distance)
    return (nv + 0.5) * cell + low, nf


def fill_holes(v, f, longest: int = 40):
    """Fans over the small holes of a consistently oriented mesh: new vertices and triangles."""
    edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    n = len(v)
    open_edges = edges[~np.isin(edges[:, 0] * n + edges[:, 1], edges[:, 1] * n + edges[:, 0])]
    after: dict[int, list[int]] = {}
    for a, b in open_edges.tolist():
        after.setdefault(b, []).append(a)       # the filling runs the other way
    centers, triangles = [], []
    for start in list(after):
        while after.get(start):
            path, seen = [start], {start: 0}
            while after.get(path[-1]):
                step = after[path[-1]].pop()
                if step in seen:                # a loop is closed, whatever led to it is dropped
                    loop = path[seen[step]:]
                    if 3 <= len(loop) <= longest:
                        center = n + len(centers)
                        centers.append(v[loop].mean(axis=0))
                        triangles += [[loop[i - 1], loop[i], center] for i in range(len(loop))]
                    break
                seen[step] = len(path)
                path.append(step)
            else:
                break
    return (np.concatenate([v, np.reshape(centers, (-1, 3))]),
            np.array(triangles, np.int64).reshape(-1, 3))


def quads(detail: Detail, target_faces: int, log=lambda s: None):
    """Instant Meshes. Returns vertices, triangles and the number of quads.

    Triangles 2i and 2i+1 are the halves of quad i; what is left at the end are real triangles.
    It mixes up two sides of a wall that are closer than one quad, so the object is
    inflated first and the result is pulled back onto the surface.
    """
    import pynanoinstantmeshes
    v, f = np.asarray(detail.vertices, np.float64), np.asarray(detail.faces, np.int64)
    want = target_faces / 2
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2
    edge = (area / want) ** 0.5
    distance, cell = PUFF * edge, max(edge / 5, 2 / 450)
    distance = max(distance, 1.5 * cell)
    v, f = inflate(v, f, distance, cell)
    v, f = np.asarray(v, np.float32), np.asarray(f, np.uint32)
    ask = want / 3.4            # every face it finds is split into quads afterwards
    for _ in range(3):
        nv, q = pynanoinstantmeshes.remesh(v, f, -1, face_count=max(int(ask), 50), smooth_iter=2, deterministic=True)
        if len(q) <= want * 1.05:
            break
        ask *= want / len(q) * 0.97
    nv, q = np.array(nv, np.float64), np.array(q, np.int64)
    if len(q) == 0:
        raise RuntimeError("Instant Meshes returned nothing. Choose Triangles for this model.")
    same = np.stack([q[:, i] == q[:, (i + 1) % 4] for i in range(4)], 1)
    good = (q[:, 0] != q[:, 2]) & (q[:, 1] != q[:, 3]) & (same.sum(1) < 2)
    q, same = q[good], same[good]
    broken, at = q[same.any(1)], same[same.any(1)].argmax(1)
    q = q[~same.any(1)]
    rows = np.arange(len(broken))
    rest = np.stack([broken[rows, (at + i) % 4] for i in (1, 2, 3)], 1)

    def split(q):
        return np.stack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 1).reshape(-1, 3)

    def flat(f):
        return np.cross(nv[f[:, 1]] - nv[f[:, 0]], nv[f[:, 2]] - nv[f[:, 0]])

    # its orientation is arbitrary, that of the inflated surface is known
    tree, normals = cKDTree(v), vertex_normals(v, f.astype(np.int64))
    facing = normals[tree.query(nv, workers=-1)[1]]
    side = np.einsum("ij,ij->i", flat(split(q)), facing[split(q)].sum(1)).reshape(-1, 2).sum(1)
    q[side < 0] = q[side < 0][:, ::-1]
    side = np.einsum("ij,ij->i", flat(rest), facing[rest].sum(1))
    rest[side < 0] = rest[side < 0][:, ::-1]
    nv, patch = fill_holes(nv, np.concatenate([split(q), rest]))
    rest = np.concatenate([rest, patch])
    faces = np.concatenate([split(q), rest])
    facing = normals[tree.query(nv, workers=-1)[1]]

    dist, near = cKDTree(detail.points).query(nv, k=16, workers=-1)
    fits = np.einsum("ijk,ik->ij", detail.normals[near], facing) > 0.3
    best = np.where(fits, dist, np.inf).min(1, keepdims=True)
    weight = np.where(fits & (dist < best * 1.1 + 1e-6), 1 / np.maximum(dist, 1e-6) ** 2, 0)
    ok = (weight.sum(1) > 0) & (best[:, 0] < 3 * distance)
    weight = weight[ok] / weight[ok].sum(1, keepdims=True)
    nv[ok] = np.einsum("ij,ijk->ik", weight, detail.points[near[ok]])

    # where sharp edges folded the mesh, spread the vertices between their neighbours
    for _ in range(8):
        folded = np.einsum("ij,ij->i", flat(faces), facing[faces].sum(1)) <= 0
        if not folded.any():
            break
        move = np.unique(faces[folded])
        a, b = faces[:, [0, 1, 2]].ravel(), faces[:, [1, 2, 0]].ravel()
        a, b = np.r_[a, b], np.r_[b, a]
        count = np.bincount(a, minlength=len(nv))[move, None]
        mean = np.stack([np.bincount(a, nv[b, axis], minlength=len(nv)) for axis in range(3)], 1)[move] / count
        nv[move] = 0.5 * nv[move] + 0.5 * mean
    log(f"Quads: {len(q):,}, triangles: {len(rest):,}")
    return nv, faces, len(q)


def bake_normals(mesh, detail: Detail, size: int) -> Image.Image:
    """Tangent space normal map (glTF, green up) for a mesh with UVs and final vertex normals."""
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    uv, vn = np.asarray(mesh.visual.uv, np.float64), np.asarray(mesh.vertex_normals)
    findex, bary = rasterize_uv(uv.astype(np.float32), f, size, flip_v=True)
    mask = findex > 0
    face, b = findex[mask] - 1, bary[mask].astype(np.float64)
    tri = f[face]
    pos = np.einsum("ij,ijk->ik", b, v[tri])
    normal = _unit(np.einsum("ij,ijk->ik", b, vn[tri]))

    dist, idx = cKDTree(detail.points, balanced_tree=False, compact_nodes=False).query(pos, k=6, workers=-1)
    dense = detail.normals[idx]
    scale = np.median(dist[:, 0]) + 1e-6
    # the other side of a thin wall may be nearer than the right one
    weight = np.where(np.einsum("ijk,ik->ij", dense, normal) > 0.2, 1 / (dist ** 2 + scale ** 2), 0)
    far = dist[:, 0] > 0.05
    found = (weight.sum(1) > 0) & ~far
    target = np.where(found[:, None], _unit(np.einsum("ij,ijk->ik", weight, dense)), normal)

    e1, e2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    d1, d2 = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    sign = np.where(det < 0, -1.0, 1.0)[:, None]
    along = (sign * (e1 * d2[:, 1:] - e2 * d1[:, 1:]))[face]
    tangent = _unit(along - normal * np.einsum("ij,ij->i", along, normal)[:, None])
    bitangent = np.cross(normal, tangent) * sign[face]
    local = np.stack([np.einsum("ij,ij->i", target, axis) for axis in (tangent, bitangent, normal)], 1)
    out = np.zeros((size, size, 3), np.float32)
    out[mask] = _unit(local)
    out = meshops.dilate(out, mask)
    return Image.fromarray(np.round((out * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8))


def texels(mesh, limit: int = 4096):
    """Colored surface points of a textured mesh: every texel, with metallic and roughness if it has them."""
    material = mesh.visual.material
    image = material.baseColorTexture.convert("RGB")
    size = min(image.width, limit)
    maps = [np.asarray(image.resize((size, size), Image.BOX))]
    if material.metallicRoughnessTexture is not None:
        surface = np.asarray(material.metallicRoughnessTexture.convert("RGB").resize((size, size), Image.BOX))
        maps.append(surface[..., [2, 1]])
    f = np.asarray(mesh.faces)
    findex, bary = rasterize_uv(np.asarray(mesh.visual.uv, np.float32), f, size, flip_v=True)
    mask = findex > 0
    points = np.einsum("ij,ijk->ik", bary[mask], np.asarray(mesh.vertices)[f[findex[mask] - 1]])
    return points, np.concatenate([m[mask] for m in maps], 1).astype(np.float32) / 255, 2 / size
