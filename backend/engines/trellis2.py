"""TRELLIS.2 4B on 8 GB cards, without its compiled extensions.

One network is in memory at a time. FlexGEMM, CuMesh, O-Voxel and nvdiffrast
are not used: neighbour tables are built with plain PyTorch, the mesh comes from
shell.py, decimation and baking are shared with the other engines.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

from .. import imaging
from ..config import THIRD_PARTY, repo_dir
from .base import Engine, RawMesh, add_paths, empty_linear, fast_init, namespace

WEIGHTS = "microsoft/TRELLIS.2-4B"
DINO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
MAX_TOKENS = 49152      # the 1536 grid is made coarser until it fits, as upstream does


def stages(p: dict) -> list[str]:
    return ["Analyzing image", "Sparse structure", "Shape"] + (["Shape detail"] if p["resolution"] > 512 else []) \
        + (["Texture"] if p["texture"] else []) + ["Decoding mesh"] + (["Decoding texture"] if p["texture"] else [])


def lookup(keys: torch.Tensor, wanted: torch.Tensor, order=None) -> torch.Tensor:
    """Row of every wanted key in `keys`, or -1. int32 keeps the tables small."""
    ordered, rows = order or keys.sort()
    out = torch.empty(wanted.shape, dtype=torch.int32, device=wanted.device)
    for part, res in zip(wanted.split(2_000_000), out.split(2_000_000)):
        at = torch.searchsorted(ordered, part).clamp_(max=len(ordered) - 1)
        res.copy_(torch.where(ordered[at] == part, rows[at], -1))
    return out


def grid_key(cells: torch.Tensor, side: int) -> torch.Tensor:
    """One integer per cell. The margin keeps neighbours outside the grid from wrapping around."""
    c = cells.long() + 1
    return (c[..., 0] * side + c[..., 1]) * side + c[..., 2]


def neighbour_map(coords, _shape, kernel, dilation) -> dict:
    """(N, 27) rows of the neighbours, x first: the order of the convolution weights."""
    side = int(coords[:, 1:].max()) + 3
    key = grid_key(coords[:, 1:], side)
    order = key.sort()
    offsets = itertools.product(*([(i - k // 2) * d for i in range(k)] for k, d in zip(kernel, dilation)))
    return {"neighbor_map": torch.stack([lookup(key, key + (x * side + y) * side + z, order) for x, y, z in offsets], 1)}


def _module(name: str, **members):
    mod = types.ModuleType(name)
    mod.__path__ = []
    mod.__dict__.update(members)
    return sys.modules.setdefault(name, mod)


def _import_trellis2():
    folder = THIRD_PARTY / "trellis2" / "trellis2"
    if not folder.exists():
        raise RuntimeError("The TRELLIS.2 code is missing. Close the app and run install.bat again.")
    os.environ.update(ATTN_BACKEND="sdpa", SPARSE_ATTN_BACKEND="xformers", SPARSE_CONV_BACKEND="flex_gemm")
    add_paths("trellis2")
    # the parts of the compiled packages that inference imports
    conv = _module("flex_gemm.ops.spconv", sparse_submanifold_conv3d=None, set_algorithm=lambda _: None,
                   Algorithm=types.SimpleNamespace(EXPLICIT_GEMM=0), set_hashmap_ratio=lambda _: None)
    _module("flex_gemm.ops.spconv.submanifold_conv3d",
            SubMConv3dFunction=types.SimpleNamespace(_compute_neighbor_cache=neighbour_map))
    _module("flex_gemm.ops.grid_sample", grid_sample_3d=None)
    _module("flex_gemm", ops=_module("flex_gemm.ops", spconv=conv))
    _module("cumesh")
    _module("o_voxel")
    _module("o_voxel.convert", flexible_dual_grid_to_mesh=None)
    namespace("trellis2", folder)
    from trellis2 import models
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    from trellis2.modules.sparse import SparseTensor
    from trellis2.pipelines.samplers import FlowEulerGuidanceIntervalSampler
    return models, SparseUnetVaeDecoder, SparseTensor, FlowEulerGuidanceIntervalSampler


class Trellis2Engine(Engine):
    def _model(self, name: str, repo: str = WEIGHTS):
        def load():
            from safetensors.torch import load_file
            models = _import_trellis2()[0]
            path = repo_dir(repo) / "ckpts" / name
            config = json.loads(path.with_name(name + ".json").read_text())
            with fast_init(), empty_linear():
                model = getattr(models, config["name"])(**config["args"])
            dtypes = {k: v.dtype for k, v in model.state_dict().items()}
            weights = {k: v.to(dtypes.get(k, v.dtype)) for k, v in load_file(f"{path}.safetensors").items()}
            result = model.load_state_dict(weights, strict=False, assign=True)
            missing = [k for k in result.missing_keys if k != "rope_phases"]     # computed, not stored
            if missing or result.unexpected_keys:
                raise RuntimeError(f"{name} does not match the code: {(missing + result.unexpected_keys)[:3]}")
            if result.missing_keys:         # its device followed the empty layers
                from trellis2.modules.attention import RotaryPositionEmbedder
                r = [torch.arange(model.resolution)] * 3
                cells = torch.stack(torch.meshgrid(*r, indexing="ij"), -1).reshape(-1, 3)
                model.rope_phases = RotaryPositionEmbedder(model.model_channels // model.num_heads, 3)(cells)
            return model.eval().requires_grad_(False)
        return self.part(f"TRELLIS.2 {name}", load, 3.0)

    def _condition(self, image, resolutions: list[int]) -> dict[int, torch.Tensor]:
        """Image tokens for each input size, on the CPU."""
        from .dinov3 import DinoV3
        dino = self.part("DINOv3 ViT-L/16", lambda: DinoV3.load(repo_dir(DINO)))
        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
        out = {}
        with self.mm.on_gpu("DINOv3", dino):
            for size in resolutions:
                rgba = np.asarray(imaging.square_crop(image, 1.0, size)).astype(np.float32) / 255
                rgb = torch.from_numpy(rgba[..., :3] * rgba[..., 3:]).permute(2, 0, 1)[None].cuda()
                tokens = dino((rgb - mean) / std)
                out[size] = F.layer_norm(tokens, tokens.shape[-1:]).cpu()
        self.drop("DINOv3 ViT-L/16")
        return out

    def _sample(self, name: str, x, cond, kind: str, steps: int, cfg: float | None = None, **extra):
        """Run one flow model from noise to latents. The model leaves RAM afterwards: each is 2.4 GB."""
        spec = self.args[f"{kind}_sampler"]
        s = {**spec["params"]}
        if cfg is not None:
            s["guidance_strength"] = cfg
        sampler = _import_trellis2()[3](**spec["args"])
        seq = np.linspace(1, 0, steps + 1)
        seq = s["rescale_t"] * seq / (1 + (s["rescale_t"] - 1) * seq)
        model = self._model(name)
        cond = cond.cuda()
        with self.mm.on_gpu(name, model):
            x = x.to("cuda")
            for i, (t, after) in enumerate(zip(seq[:-1].tolist(), seq[1:].tolist())):
                x = sampler.sample_once(model, x, t, after, cond, neg_cond=torch.zeros_like(cond),
                                        guidance_strength=s["guidance_strength"], guidance_rescale=s["guidance_rescale"],
                                        guidance_interval=s["guidance_interval"], **extra)
                self.ctx.step(i + 1, steps)
        del model
        if not self.mm.keep:
            self.drop(f"TRELLIS.2 {name}")
        return x

    def _norm(self, kind: str):
        n = self.args[f"{kind}_normalization"]
        return (torch.tensor(n[k], device="cuda")[None] for k in ("mean", "std"))

    @torch.inference_mode()
    def shape(self, image, p: dict) -> RawMesh:
        ctx, mm = self.ctx, self.mm
        steps, cfg, res = int(p["steps"]), float(p["guidance"]), int(p["resolution"])
        self.args = json.loads((repo_dir(WEIGHTS) / "pipeline.json").read_text())["args"]

        ctx.stage("Analyzing image")
        _, Decoder, SparseTensor, _ = _import_trellis2()
        cond = self._condition(image, [512, 1024] if res > 512 else [512])
        torch.manual_seed(int(p["seed"]))
        noise = lambda cells: SparseTensor(feats=torch.randn(len(cells), 32).cuda(), coords=cells)  # noqa: E731

        ctx.stage("Sparse structure")
        z = self._sample("ss_flow_img_dit_1_3B_64_bf16", torch.randn(1, 8, 16, 16, 16), cond[512],
                         "sparse_structure", steps, cfg)
        decoder = self._model("ss_dec_conv3d_16l8_fp16", "microsoft/TRELLIS-image-large")
        with mm.on_gpu("SS decoder", decoder):
            filled = F.max_pool3d((decoder(z) > 0).float(), 2) > 0.5
            cells = torch.argwhere(filled)[:, [0, 2, 3, 4]].int()
        if len(cells) == 0:
            raise RuntimeError("TRELLIS.2 found no volume in this image. Try another seed.")
        ctx.log(f"Active cells: {len(cells)}")

        ctx.stage("Shape")
        mean, std = self._norm("shape_slat")
        slat = self._sample("slat_flow_img2shape_dit_1_3B_512_bf16", noise(cells), cond[512], "shape_slat", steps, cfg)
        slat = slat * std + mean
        shape_decoder = "shape_dec_next_dc_f16c32_fp16"
        if res > 512:
            ctx.stage("Shape detail")
            decoder = self._model(shape_decoder)
            with mm.on_gpu("Shape decoder", decoder):
                fine = decoder.upsample(slat, upsample_times=4)
            while True:
                cells = torch.cat([fine[:, :1], ((fine[:, 1:] + 0.5) / 512 * (res // 16)).int()], 1).unique(dim=0)
                if len(cells) < MAX_TOKENS or res <= 1024:
                    break
                res -= 128
            if res != p["resolution"]:
                ctx.log(f"The object is too complex for {p['resolution']}, using {res}", "warn")
            del fine
            ctx.log(f"Active cells: {len(cells)}")
            slat = self._sample("slat_flow_img2shape_dit_1_3B_1024_bf16", noise(cells), cond[1024],
                                "shape_slat", steps, cfg) * std + mean

        color = None
        if p["texture"]:
            ctx.stage("Texture")
            mean_t, std_t = self._norm("tex_slat")
            shape_cond = (slat - mean) / std
            size = 1024 if res > 512 else 512
            color = self._sample(f"slat_flow_imgshape2tex_dit_1_3B_{size}_bf16",
                                 shape_cond.replace(torch.randn(len(cells), 32).cuda()), cond[size],
                                 "tex_slat", steps, concat_cond=shape_cond) * std_t + mean_t

        ctx.stage("Decoding mesh")
        decoder = self._model(shape_decoder)
        with mm.on_gpu("Shape decoder", decoder):
            grid, parts = Decoder.forward(decoder, slat, return_subs=True)
            grid._spatial_cache.clear()
            margin = decoder.voxel_margin
        parts = [s.to("cpu") for s in parts]
        # one surface point per voxel; the predicted faces are not needed, shell.py finds the outside itself
        inside = (1 + 2 * margin) * grid.feats[:, :3].float().sigmoid() - margin
        vertices = ((grid.coords[:, 1:] + inside) / res - 0.5).cpu().numpy()
        centers = grid.coords[:, 1:].cpu().numpy()
        del grid, inside, slat, decoder
        if len(vertices) == 0:
            raise RuntimeError("TRELLIS.2 returned an empty surface. Try another seed.")
        ctx.log(f"Grid {res}³: {len(vertices):,} surface voxels")

        colors = None
        if color is not None:
            ctx.stage("Decoding texture")
            decoder = self._model("tex_dec_next_dc_f16c32_fp16")
            with mm.on_gpu("Texture decoder", decoder):
                out = decoder(color, guide_subs=_OnDemand(parts))
                # base color, metallic, roughness; the voxels are the ones of the mesh, in the same order
                colors = (out.feats[:, :5].float() * 0.5 + 0.5).clamp(0, 1).cpu().numpy()
                if not np.array_equal(out.coords[:, 1:].cpu().numpy(), centers):
                    raise RuntimeError("the texture grid does not match the mesh")
            del out, color, decoder
        rotate = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float32)   # z-up to y-up
        return RawMesh(vertices=vertices @ rotate, faces=None, vertex_colors=colors, cell=1 / res)


class _OnDemand:
    """Subdivision tables wait in RAM and visit the GPU one at a time."""

    def __init__(self, tables):
        self.tables = tables

    def __getitem__(self, i):
        return self.tables[i].to("cuda")
