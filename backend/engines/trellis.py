"""TRELLIS image-large with sequential offload and no compiled renderers.

Upstream bakes colour by rendering 3D Gaussians with nvdiffrast and
diff-gaussian-rasterization. The mesh decoder already predicts a colour per
vertex, so that colour is baked instead.
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .. import imaging
from ..config import THIRD_PARTY, repo_dir
from .base import Engine, RawMesh, add_paths, fast_init, namespace

STAGES = ["Analyzing image", "Sparse structure", "Structured latents", "Decoding mesh"]
WEIGHTS = "microsoft/TRELLIS-image-large"


def _import_trellis():
    """Import only the inference parts of TRELLIS."""
    try:
        import xformers.ops  # noqa: F401
    except Exception as exc:
        raise RuntimeError(f"TRELLIS needs xformers: {exc}") from exc
    os.environ.update(ATTN_BACKEND="sdpa", SPARSE_ATTN_BACKEND="xformers", SPCONV_ALGO="native")
    add_paths("trellis")
    namespace("trellis", THIRD_PARTY / "trellis" / "trellis")
    from trellis import models
    from trellis.models.structured_latent_vae import decoder_mesh
    from trellis.modules import sparse
    from trellis.representations.mesh.cube2mesh import SparseFeatures2Mesh

    class DeferredExtractor(SparseFeatures2Mesh):
        """Only the feature layout; the dense 256³ grid is built later, on the CPU."""

        def __init__(self, res=64, use_color=True, **_):
            self.res, self.use_color = res, use_color
            self._calc_layout()

    decoder_mesh.SparseFeatures2Mesh = DeferredExtractor
    decoder_mesh.SLatMeshDecoder.to_representation = lambda self, x: x
    return models, sparse, SparseFeatures2Mesh


class TrellisEngine(Engine):
    def _model(self, key: str):
        def load():
            models, _, _ = _import_trellis()
            folder = repo_dir(WEIGHTS)
            path = json.loads((folder / "pipeline.json").read_text())["args"]["models"][key]
            with fast_init():
                return models.from_pretrained(str(folder / path)).eval().requires_grad_(False)
        return self.part(f"TRELLIS {key}", load)

    def _dino(self):
        from transformers import Dinov2WithRegistersModel
        return Dinov2WithRegistersModel.from_pretrained(
            repo_dir("facebook/dinov2-with-registers-large"), torch_dtype=torch.float32,
            local_files_only=True).eval().requires_grad_(False)

    def _sample(self, model, x, cond, steps: int, cfg: float, params: dict):
        """Euler flow sampler with a guidance interval (same maths as upstream)."""
        lo, hi = params["cfg_interval"]
        rescale = params["rescale_t"]
        seq = np.linspace(1, 0, steps + 1)
        seq = rescale * seq / (1 + (rescale - 1) * seq)
        zero = torch.zeros_like(cond)
        for i, (t, t_next) in enumerate(zip(seq[:-1], seq[1:])):
            ts = torch.tensor([1000 * t], device="cuda", dtype=torch.float32)
            v = model(x, ts, cond)
            if lo <= t <= hi and cfg > 0:
                v = (1 + cfg) * v - cfg * model(x, ts, zero)
            x = x - float(t - t_next) * v
            self.ctx.step(i + 1, steps)
        return x

    @torch.no_grad()
    def shape(self, image, p: dict) -> RawMesh:
        ctx, mm = self.ctx, self.mm
        steps, cfg = int(p["steps"]), float(p["guidance"])
        args = json.loads((repo_dir(WEIGHTS) / "pipeline.json").read_text())["args"]

        ctx.stage("Analyzing image")
        _, sparse, SparseFeatures2Mesh = _import_trellis()
        rgba = np.asarray(imaging.square_crop(image, 1.2, 518)).astype(np.float32) / 255
        rgb = torch.from_numpy(rgba[..., :3] * rgba[..., 3:]).permute(2, 0, 1)[None]
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        dino = self.part("DINOv2 ViT-L/14 reg", self._dino)
        with mm.on_gpu("DINOv2", dino):
            hidden = dino(((rgb - mean) / std).cuda(), output_hidden_states=True).hidden_states[-1]
            cond = F.layer_norm(hidden, hidden.shape[-1:])

        torch.manual_seed(int(p["seed"]))
        ctx.stage("Sparse structure")
        flow = self._model("sparse_structure_flow_model")
        r = flow.resolution
        noise = torch.randn(1, flow.in_channels, r, r, r)
        with mm.on_gpu("SS flow fp16", flow):
            z = self._sample(flow, noise.cuda(), cond, steps, cfg, args["sparse_structure_sampler"]["params"])
        decoder = self._model("sparse_structure_decoder")
        with mm.on_gpu("SS decoder", decoder):
            coords = torch.argwhere(decoder(z) > 0)[:, [0, 2, 3, 4]].int()
        if len(coords) == 0:
            raise RuntimeError("TRELLIS found no volume in this image. Try another seed.")
        ctx.log(f"Active voxels: {len(coords)}")

        ctx.stage("Structured latents")
        flow = self._model("slat_flow_model")
        noise = torch.randn(len(coords), flow.in_channels)
        with mm.on_gpu("SLat flow fp16", flow):
            slat = self._sample(flow, sparse.SparseTensor(feats=noise.cuda(), coords=coords), cond,
                                steps, cfg, args["slat_sampler"]["params"])
            norm = args["slat_normalization"]
            slat = slat * torch.tensor(norm["std"], device="cuda")[None] \
                + torch.tensor(norm["mean"], device="cuda")[None]

        ctx.stage("Decoding mesh")
        decoder = self._model("slat_decoder_mesh")
        with mm.on_gpu("Mesh decoder", decoder):
            out = decoder(slat)
            cubes = SimpleNamespace(coords=out.coords.cpu(), feats=out.feats.float().cpu())
            res = decoder.resolution * 4
            del out, slat
        self.make_room()
        ctx.check()
        ctx.progress(0.4, "FlexiCubes on the CPU")
        ctx.log("FlexiCubes 256³ runs in RAM so that its dense grid does not take VRAM")
        mesh = SparseFeatures2Mesh(device="cpu", res=res, use_color=True)(cubes)
        if not mesh.success:
            raise RuntimeError("TRELLIS returned an empty mesh. Try another seed.")
        rotate = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float32)   # z-up to y-up
        return RawMesh(vertices=mesh.vertices.numpy() @ rotate, faces=mesh.faces.numpy(),
                       vertex_colors=mesh.vertex_attrs[:, :3].clamp(0, 1).numpy())
