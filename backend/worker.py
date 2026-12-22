"""GPU worker process.

All torch code runs here, not in the GUI server: a driver error or a hard crash
cannot take the interface down, and killing the process returns every byte of
VRAM and RAM.
"""
from __future__ import annotations

import json
import logging
import os
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

POST, EXPORT = "Mesh post-processing", "Exporting"
VIEWS = "Colors from the views"


def stages_for(job: dict) -> list[str]:
    from .engines import hunyuan, spar3d, trellis, trellis2
    p = job["params"]
    paint = list(hunyuan.PAINT_STAGES)
    if any(Path(job["out"]).glob("view-*.png")):
        paint = ([paint[0]] if p.get("delight") else []) + ([hunyuan.SHARPEN] if p.get("upscale") else []) + [VIEWS]
        if job["action"] == "rebuild":
            return [POST] + (paint if p["texture"] else []) + [EXPORT]
    elif p.get("upscale"):
        paint.insert(3, hunyuan.SHARPEN)
    if job["action"] == "paint":
        return paint + [EXPORT]
    if job["action"] == "rebuild":
        return [POST, EXPORT]
    if job["engine"] in ("hunyuan3d", "hunyuan3d_mv"):
        return hunyuan.SHAPE_STAGES + [POST] + (paint if p["texture"] else []) + [EXPORT]
    if job["engine"] == "trellis2":
        return trellis2.stages(p) + [POST, EXPORT]
    return (trellis if job["engine"] == "trellis" else spar3d).STAGES + [POST, EXPORT]


class Runner:
    def __init__(self, send, cancel):
        self.send, self.cancel = send, cancel
        self.engines: dict[str, object] = {}
        self.profile = {"keep": False, "cap_gb": None}

    def engine(self, key: str, ctx):
        from .engines.hunyuan import HunyuanEngine
        from .engines.spar3d import Spar3DEngine
        from .engines.trellis import TrellisEngine
        from .engines.trellis2 import Trellis2Engine
        if key == "hunyuan3d_mv":       # one engine, other weights
            key = "hunyuan3d"
        for other, eng in self.engines.items():
            if other != key and eng.parts:
                ctx.log(f"Unloading from RAM: {', '.join(eng.parts)}")
                eng.drop()
        if key not in self.engines:
            self.engines[key] = {"hunyuan3d": HunyuanEngine, "trellis": TrellisEngine,
                                 "trellis2": Trellis2Engine, "spar3d": Spar3DEngine}[key]()
        self.engines[key].bind(ctx)
        self.engines[key].mm.configure(**self.profile)
        return self.engines[key]

    def run(self, job: dict) -> dict:
        from PIL import Image
        from . import meshops, postprocess
        from .engines.base import Context

        ctx = Context(self.send, self.cancel, stages_for(job))
        self.profile = job.get("profile", self.profile)
        p, out = job["params"], Path(job["out"])
        image = Image.open(job["image"]).convert("RGBA")
        views = {f.stem[5:]: Image.open(f).convert("RGBA") for f in sorted(out.glob("view-*.png"))}
        t0 = time.time()
        self.detail, self.quads = None, 0

        if job["action"] in ("paint", "rebuild"):
            source = Path(job["source"])
            data = np.load(source / "geometry.npz")
            v, f = data["v"], data["f"]
            self.quads = int(data["quads"]) if "quads" in data else 0
            if (source / "detail.npz").exists():
                self.detail = postprocess.Detail.load(source / "detail.npz")
        if job["action"] == "paint":
            self.flatten(p, ctx)        # for the normal map
        if job["action"] == "paint" and views:
            mesh = self.project(v, f, views, p, ctx, out)
        elif job["action"] == "paint":
            mesh = meshops.textured(*self.engine("hunyuan3d", ctx).paint(v, f, image, p))
        elif job["action"] == "rebuild":
            ctx.stage(POST)
            mesh, v, f = self.rebuild(source, v, f, p, ctx, views, out)
        else:
            engine = self.engine(job["engine"], ctx)
            if views:
                from .views import SHAPE
                raw = engine.shape(None, p, {k: views[k] for k in SHAPE if k in views})
            else:
                raw = engine.shape(image, p)
            ctx.stage(POST)
            mesh, v, f = self.finish(raw, p, ctx)
            if views and p["texture"]:
                mesh = self.project(v, f, views, p, ctx, out)
            elif job["engine"] == "hunyuan3d" and p["texture"]:
                (out / "preview.glb").write_bytes(
                    meshops.to_glb(meshops.smooth_normals(mesh, p["smooth_angle"])))
                self.send({"type": "preview", "file": "preview.glb"})
                mesh = meshops.textured(*engine.paint(v, f, image, p))

        ctx.stage(EXPORT)
        mesh = meshops.smooth_normals(mesh, p["smooth_angle"])
        material = mesh.visual.material
        if p["normal_map"] and self.detail and material.baseColorTexture is not None and material.normalTexture is None:
            ctx.progress(0.1, "baking the normal map")
            material.normalTexture = postprocess.bake_normals(mesh, self.shown, int(p["texture_size"]))
            ctx.check()
        ctx.progress(0.5)
        files = meshops.export(mesh, out, quads=self.quads)
        np.savez_compressed(out / "geometry.npz", v=v.astype(np.float32), f=f.astype(np.int32), quads=self.quads)
        if self.detail:
            self.detail.save(out / "detail.npz")
        meta = {"id": job["id"], "engine": job["engine"], "action": job["action"], "params": p,
                "faces": len(mesh.faces), "vertices": len(mesh.vertices), "files": files, "quads": self.quads, "views": len(views),
                "textured": getattr(mesh.visual.material, "baseColorTexture", None) is not None,
                "seconds": round(time.time() - t0, 1), "created": time.time()}
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        ctx.progress(1.0)
        ctx.log(f"Done in {meta['seconds']:.0f} s: {meta['faces']:,} faces", "ok")
        return meta

    def flatten(self, p: dict, ctx) -> None:
        """self.shown is the surface the model follows, self.detail the untouched one that is saved."""
        self.shown = self.detail
        if p.get("flatten") and self.detail:
            ctx.progress(0.1, "smoothing out dents")
            self.shown = self.detail.flattened(p["flatten"] / 100, ctx.check)

    def simplify(self, v, f, p: dict, ctx):
        """Bring the mesh to the chosen size and topology."""
        from . import meshops, postprocess
        target, smooth = int(p["target_faces"]), int(p["taubin"])
        self.flatten(p, ctx)
        if self.shown is not self.detail:
            v, f = self.shown.vertices, self.shown.faces
        if p["topology"] == "triangles":
            self.quads = 0
            return meshops.process_geometry(v, f, target, smooth, ctx.log)
        ctx.progress(0.2, "building quads")
        v, f, self.quads = postprocess.quads(self.shown, target, ctx.log)
        ctx.check()
        return meshops.taubin(v, f, smooth)

    def project(self, v, f, views: dict, p: dict, ctx, out: Path):
        """Unwrap and take the color straight from the pictures."""
        from . import meshops
        from .engines.hunyuan import views_scale
        from .views import paint
        if p.get("delight") or p.get("upscale"):
            ready = {k: out / f"light-{k}.png" for k in views}       # evened out by an earlier run
            views = self.engine("hunyuan3d", ctx).views(views, p, ready)
        ctx.stage(VIEWS)
        ctx.progress(0.1, "UV unwrap (xatlas)")
        uv_v, uv_f, uv = meshops.unwrap(v, f)
        ctx.check()
        ctx.progress(0.5, "projecting the views")
        image = paint(uv_v, uv_f, uv, {k: np.asarray(im) for k, im in views.items()}, int(p["texture_size"]),
                      ctx.log, ctx.check, views_scale(p))
        return meshops.textured(uv_v, uv_f, uv, image)

    def rebuild(self, source: Path, v, f, p: dict, ctx, views: dict, out: Path):
        """New topology for a finished model. The color comes from its own texture."""
        import trimesh
        from . import meshops, postprocess
        if self.detail is None:
            ctx.log("This model was made before detail was saved. Its own faces are used, without a normal map", "warn")
            self.detail = postprocess.Detail.of(v, f)
            v, f = self.simplify(v, f, p, ctx)
            self.detail = None
        else:
            v, f = self.simplify(self.detail.vertices, self.detail.faces, p, ctx)
        old = next(iter(trimesh.load(source / "model.glb", process=False).geometry.values()))
        if old.visual.material.baseColorTexture is None:
            return meshops.plain(v, f), v, f
        if views:
            return self.project(v, f, views, p, ctx, out), v, f
        return self.bake(v, f, *postprocess.texels(old), p, ctx), v, f

    def bake(self, v, f, points, colors, cell: float, p: dict, ctx):
        from . import meshops
        ctx.check()
        ctx.progress(0.5, "UV unwrap (xatlas)")
        uv_v, uv_f, uv = meshops.unwrap(v, f)
        ctx.check()
        ctx.progress(0.8, "baking texture")
        image, surface = meshops.bake_from_points(uv_v, uv_f, uv, points, colors, int(p["texture_size"]), cell)
        return meshops.textured(uv_v, uv_f, uv, image, surface=surface)

    def finish(self, raw, p: dict, ctx):
        """Clean, decimate, unwrap and bake whatever the engine returned."""
        from . import meshops
        from .postprocess import Detail
        target, smooth = int(p["target_faces"]), int(p["taubin"])
        triangles = p["topology"] == "triangles"
        points = colors = None
        cell = 0.0
        if raw.mesh is not None:
            meshops.normalize_size(raw.mesh)
            src_v, src_f = np.asarray(raw.mesh.vertices), np.asarray(raw.mesh.faces)
            self.detail = Detail.of(*meshops.clean(src_v, src_f), target)
            v, f = self.simplify(src_v, src_f, p, ctx)
            if not p["texture"]:
                return meshops.plain(v, f), v, f
            if len(src_f) <= target and smooth == 0 and not p.get("flatten") and triangles:
                return raw.mesh, v, f       # keeps SPAR3D's own UVs and normal map
            ctx.progress(0.4, "transferring color")
            points, colors = meshops.sample_surface(raw.mesh, 1_500_000)
        else:
            src = meshops.normalized(raw.vertices)
            outside = slice(None)
            if raw.cell:
                from .shell import outer_shell
                cell = raw.cell * 2 / np.ptp(raw.vertices, axis=0).max()
                shape, faces, outside = outer_shell(src, cell, ctx.log, ctx.check)
                self.detail = Detail.of(shape, faces, target)
                ctx.check()
                v, f = self.simplify(self.detail.vertices, self.detail.faces, p, ctx)
            else:
                self.detail = Detail.of(*meshops.clean(src, raw.faces), target)
                ctx.check()
                v, f = self.simplify(src, raw.faces, p, ctx)
            if raw.vertex_colors is not None and p["texture"]:
                points, colors = src[outside], raw.vertex_colors[outside]
        if points is None:
            return meshops.plain(v, f), v, f
        return self.bake(v, f, points, colors, cell, p, ctx), v, f


def main(inbox, outbox, cancel) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")
    os.environ["HF_HUB_OFFLINE"] = "1"      # weights are already on disk
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    warnings.filterwarnings("ignore")
    logging.getLogger("xformers").setLevel(logging.CRITICAL)    # harmless "no triton" traceback
    runner = None
    while True:
        job = inbox.get()
        if job is None:
            return
        send = lambda m, _id=job["id"]: outbox.put({**m, "job": _id})  # noqa: E731
        cancelled = False
        try:
            if runner is None:
                send({"type": "log", "level": "info", "text": "Starting PyTorch"})
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is not available. Update the NVIDIA driver and run install.bat again.")
                torch.backends.cuda.matmul.allow_tf32 = True
                runner = Runner(send, cancel)
            runner.send = send
            send({"type": "done", "result": runner.run(job)})
            continue
        except BaseException as exc:
            if runner is None:      # PyTorch itself did not start, so nothing below can be imported
                send({"type": "error", "message": f"PyTorch could not start: {exc}",
                      "trace": traceback.format_exc()})
                continue
            from .engines.base import Cancelled
            import torch
            cancelled = isinstance(exc, Cancelled)
            if cancelled:
                send({"type": "cancelled"})
            else:
                text = str(exc) or type(exc).__name__
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    text = ("Out of video memory. Close games and other programs that use the GPU, "
                            "choose a smaller GPU memory profile, or lower Octree Resolution and Texture Size.")
                send({"type": "error", "message": text, "trace": traceback.format_exc()})
        # the traceback is gone here, so tensors it referenced can be freed
        from .memory import flush
        if runner is not None and not cancelled:
            for eng in runner.engines.values():
                eng.drop()
        flush()
