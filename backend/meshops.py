"""Mesh clean-up, decimation, UVs, colour transfer, normals and export."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pymeshlab
import trimesh
from numba import njit, prange
from PIL import Image
from scipy.spatial import cKDTree

from .raster import rasterize_uv


def _meshset(v: np.ndarray, f: np.ndarray) -> pymeshlab.MeshSet:
    ms = pymeshlab.MeshSet(verbose=False)
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(v, np.float64), face_matrix=np.asarray(f, np.int32)))
    return ms


def clean(v, f, min_component: float = 0.005):
    """Weld, drop degenerate faces and floating crumbs smaller than `min_component` of all faces."""
    ms = _meshset(v, f)
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_null_faces()
    if min_component > 0:
        size = max(10, int(ms.current_mesh().face_number() * min_component))
        backup = ms.current_mesh().face_number()
        ms.meshing_remove_connected_component_by_face_number(mincomponentsize=size)
        if ms.current_mesh().face_number() < backup * 0.2:   # the object is many small parts
            return clean(v, f, 0.0)
    ms.meshing_remove_unreferenced_vertices()
    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix()


def decimate(v, f, target_faces: int):
    if target_faces <= 0 or len(f) <= target_faces:
        return v, f
    ms = _meshset(v, f)
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=int(target_faces), qualitythr=0.5, preservenormal=True,
        preservetopology=False, planarquadric=True, planarweight=0.001, autoclean=True)
    ms.meshing_remove_unreferenced_vertices()
    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix()


def taubin(v, f, steps: int):
    if steps <= 0:
        return v, f
    ms = _meshset(v, f)
    ms.apply_coord_taubin_smoothing(stepsmoothnum=int(steps))
    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix()


def process_geometry(v, f, target_faces: int, smooth_steps: int, log=lambda s: None):
    n0 = len(f)
    v, f = clean(v, f)
    v, f = taubin(v, f, smooth_steps)
    v, f = decimate(v, f, target_faces)
    if len(f) == 0:
        raise RuntimeError("the mesh is empty after cleanup")
    log(f"Mesh: {n0:,} → {len(f):,} faces")
    return np.asarray(v, np.float64), np.asarray(f, np.int64)


def unwrap(v, f):
    """xatlas UVs. Returns vertices split along seams, faces, uv."""
    import xatlas
    remap, faces, uv = xatlas.parametrize(np.asarray(v, np.float32), np.asarray(f, np.uint32))
    return np.asarray(v)[remap], faces.astype(np.int64), uv.astype(np.float32)


def bake_from_points(v, f, uv, points, colors, size: int, cell: float = 0.0):
    """Bake a texture by looking up the nearest coloured source points for every texel.

    `cell` is the voxel size of the points, if they come from a grid: it evens out the voxel pattern.
    Returns the color image and, if the points carry metallic and roughness, a glTF surface image.
    """
    findex, bary = rasterize_uv(uv, f, size, flip_v=True)
    mask = findex > 0
    tri = f[findex[mask] - 1]
    pos = np.einsum("ij,ijk->ik", bary[mask], v[tri])
    dist, idx = cKDTree(points).query(pos, k=min(8 if cell else 4, len(points)), workers=-1)
    if dist.ndim == 1:
        dist, idx = dist[:, None], idx[:, None]
    w = 1.0 / (np.maximum(dist, 1e-9) ** 2 + cell ** 2)
    w /= w.sum(axis=1, keepdims=True)
    col = np.einsum("ij,ijk->ik", w, colors[idx].astype(np.float64))
    tex = np.zeros((size, size, colors.shape[1]), np.float32)
    tex[mask] = col
    tex = (np.clip(dilate(tex, mask), 0, 1) * 255).round().astype(np.uint8)
    surface = None
    if tex.shape[2] == 5:       # glTF: green = roughness, blue = metallic
        surface = Image.fromarray(np.dstack([np.zeros_like(tex[..., 0]), tex[..., 4], tex[..., 3]]))
    return Image.fromarray(tex[..., :3].copy()), surface


def dilate(tex: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill empty texels with the nearest filled one so mip-maps do not bleed at seams."""
    from scipy.ndimage import distance_transform_edt
    if mask.all():
        return tex
    ind = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return tex[ind[0], ind[1]]


@njit(parallel=True, cache=True)
def _corner_normals(tri_pos, tri_weld, start, items, cos_limit):
    nf = tri_pos.shape[0]
    raw = np.zeros((nf, 3))
    unit = np.zeros((nf, 3))
    for i in prange(nf):
        a = tri_pos[i, 1] - tri_pos[i, 0]
        b = tri_pos[i, 2] - tri_pos[i, 0]
        n0 = a[1] * b[2] - a[2] * b[1]
        n1 = a[2] * b[0] - a[0] * b[2]
        n2 = a[0] * b[1] - a[1] * b[0]
        ln = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
        raw[i, 0], raw[i, 1], raw[i, 2] = n0, n1, n2
        if ln > 0:
            unit[i, 0], unit[i, 1], unit[i, 2] = n0 / ln, n1 / ln, n2 / ln
    out = np.zeros((nf, 3, 3))
    for i in prange(nf):
        for c in range(3):
            s0 = s1 = s2 = 0.0
            w = tri_weld[i, c]
            for e in range(start[w], start[w + 1]):
                j = items[e]
                d = unit[i, 0] * unit[j, 0] + unit[i, 1] * unit[j, 1] + unit[i, 2] * unit[j, 2]
                if j == i or d >= cos_limit:
                    s0 += raw[j, 0]
                    s1 += raw[j, 1]
                    s2 += raw[j, 2]
            ln = np.sqrt(s0 * s0 + s1 * s1 + s2 * s2)
            if ln > 0:
                out[i, c, 0], out[i, c, 1], out[i, c, 2] = s0 / ln, s1 / ln, s2 / ln
            else:
                out[i, c, 2] = 1.0
    return out


def smooth_normals(mesh: trimesh.Trimesh, angle: float) -> trimesh.Trimesh:
    """Auto-smooth: average normals across edges flatter than `angle`, split sharper ones.

    Positions are welded first, so UV seams do not show up as shading seams.
    """
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    scale = max(float(np.ptp(v, axis=0).max()), 1e-9)
    _, weld = np.unique(np.round(v / scale * 1e6).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    tri_weld = weld[f]
    order = np.argsort(tri_weld.reshape(-1), kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(tri_weld.reshape(-1), minlength=weld.max() + 1))])
    limit = -2.0 if angle >= 180 else float(np.cos(np.radians(angle)))
    normals = _corner_normals(v[f], tri_weld, start.astype(np.int64), (order // 3).astype(np.int64), limit)
    key = np.column_stack([f.reshape(-1), np.round(normals.reshape(-1, 3) * 512).astype(np.int64)])
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    src = f.reshape(-1)[first]
    visual = None
    uv = getattr(mesh.visual, "uv", None)
    if uv is not None:
        visual = trimesh.visual.TextureVisuals(uv=np.asarray(uv)[src], material=mesh.visual.material)
    elif mesh.visual.kind == "vertex":
        visual = trimesh.visual.ColorVisuals(vertex_colors=np.asarray(mesh.visual.vertex_colors)[src])
    return trimesh.Trimesh(vertices=v[src], faces=inverse.reshape(-1, 3),
                           vertex_normals=normals.reshape(-1, 3)[first], visual=visual, process=False)


def textured(v, f, uv, image: Image.Image, roughness=0.75, metallic=0.0, surface=None) -> trimesh.Trimesh:
    if surface is not None:
        roughness = metallic = 1.0      # factors multiply the texture
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=image, metallicRoughnessTexture=surface, roughnessFactor=roughness, metallicFactor=metallic)
    return trimesh.Trimesh(vertices=v, faces=f, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, material=mat))


def plain(v, f) -> trimesh.Trimesh:
    mat = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[104, 108, 114, 255], roughnessFactor=0.6, metallicFactor=0.0)
    return trimesh.Trimesh(vertices=v, faces=f, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=np.zeros((len(v), 2)), material=mat))


def normalize_size(mesh: trimesh.Trimesh) -> None:
    """Centre on the origin and make the longest side 2 units, whichever engine produced it."""
    lo, hi = mesh.bounds
    mesh.apply_translation(-(lo + hi) / 2)
    mesh.apply_scale(2.0 / max(float((hi - lo).max()), 1e-9))


def normalized(v: np.ndarray) -> np.ndarray:
    lo, hi = v.min(axis=0), v.max(axis=0)
    return (np.asarray(v, np.float64) - (lo + hi) / 2) * (2.0 / max(float((hi - lo).max()), 1e-9))


def sample_surface(mesh: trimesh.Trimesh, count: int, seed: int = 0):
    """Random coloured points on a textured mesh: (positions, rgb 0..1)."""
    rng = np.random.default_rng(seed)
    tri = np.asarray(mesh.vertices)[mesh.faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    face = rng.choice(len(area), size=count, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    b = np.column_stack([1 - r1, r1 * (1 - r2), r1 * r2])
    pos = np.einsum("ij,ijk->ik", b, tri[face])
    uv = np.einsum("ij,ijk->ik", b, np.asarray(mesh.visual.uv)[mesh.faces[face]])
    img = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"))
    h, w = img.shape[:2]
    x = np.clip((uv[:, 0] * w).astype(int), 0, w - 1)
    y = np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1)
    return pos, img[y, x].astype(np.float32) / 255.0


def to_glb(mesh: trimesh.Trimesh) -> bytes:
    return trimesh.exchange.gltf.export_glb(trimesh.Scene(mesh), include_normals=True)


def _obj(mesh: trimesh.Trimesh, name: str, quads: int) -> tuple[str, str, dict[str, Image.Image]]:
    """OBJ text, MTL text and the images. Vertices are welded, so seams stay joined in editors."""
    v, f, uv = np.asarray(mesh.vertices), np.asarray(mesh.faces), np.asarray(mesh.visual.uv)
    _, first, weld = np.unique(np.round(v * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    _, uv_first, uv_weld = np.unique(np.round(uv * 1e7).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    ids = np.stack([weld.reshape(-1), uv_weld.reshape(-1), np.arange(len(v))], 1) + 1
    lines = [f"mtllib {name}.mtl", f"o {name}"]
    lines += ["v %.6f %.6f %.6f" % tuple(x) for x in v[first].tolist()]
    lines += ["vt %.7f %.7f" % tuple(x) for x in uv[uv_first].tolist()]
    lines += ["vn %.4f %.4f %.4f" % tuple(x) for x in np.asarray(mesh.vertex_normals).tolist()]
    lines.append(f"usemtl {name}")
    corners = ids[f]                                    # face, corner, (v, vt, vn)
    a, b = corners[0:2 * quads:2], corners[1:2 * quads:2]
    # the halves of a quad are (0, 1, 2) and (0, 2, 3); a UV seam on the diagonal keeps them apart
    whole = (a[:, 0, :2] == b[:, 0, :2]).all(1) & (a[:, 2, :2] == b[:, 1, :2]).all(1)
    lines += ["f %d/%d/%d %d/%d/%d %d/%d/%d %d/%d/%d" % tuple(x)
              for x in np.concatenate([a, b[:, 2:]], 1)[whole].reshape(-1, 12).tolist()]
    rest = np.concatenate([a[~whole], b[~whole], corners[2 * quads:]])
    lines += ["f %d/%d/%d %d/%d/%d %d/%d/%d" % tuple(x) for x in rest.reshape(-1, 9).tolist()]

    m, images = mesh.visual.material, {}
    mtl = [f"newmtl {name}", "Ns 50", "illum 2"]
    if m.baseColorTexture is None:
        mtl.append("Kd %.3f %.3f %.3f" % tuple(np.asarray(m.baseColorFactor[:3]) / 255))
    else:
        images[f"{name}_color.png"] = m.baseColorTexture
        mtl += ["Kd 1 1 1", f"map_Kd {name}_color.png"]
    if m.metallicRoughnessTexture is not None:
        _, rough, metal = m.metallicRoughnessTexture.convert("RGB").split()
        images[f"{name}_roughness.png"], images[f"{name}_metallic.png"] = rough, metal
        mtl += [f"map_Pr {name}_roughness.png", f"map_Pm {name}_metallic.png"]
    if m.normalTexture is not None:
        images[f"{name}_normal.png"] = m.normalTexture
        mtl += [f"norm {name}_normal.png", f"map_Bump -bm 1.0 {name}_normal.png"]
    return "\n".join(lines) + "\n", "\n".join(mtl) + "\n", images


def export(mesh: trimesh.Trimesh, folder: Path, name: str = "model", quads: int = 0) -> dict[str, str]:
    """Write model.glb and model_obj.zip (obj + mtl + png). Only OBJ can store quads."""
    folder.mkdir(parents=True, exist_ok=True)
    glb = folder / f"{name}.glb"
    glb.write_bytes(to_glb(mesh))
    text, mtl, images = _obj(mesh, name, quads)
    archive = folder / f"{name}_obj.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.obj", text)
        z.writestr(f"{name}.mtl", mtl)
        for file, image in images.items():
            buf = io.BytesIO()
            image.save(buf, "PNG")
            z.writestr(zipfile.ZipInfo(file), buf.getvalue(), zipfile.ZIP_STORED)
    return {"glb": glb.name, "obj": archive.name}
