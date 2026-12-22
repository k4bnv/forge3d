"""SPAR3D: fast draft geometry. Weights stay in RAM, module groups visit the GPU in turn."""
from __future__ import annotations

import torch

from .. import imaging
from ..config import repo_dir
from ..memory import GB, flush, free_vram
from .base import Engine, RawMesh, add_paths

STAGES = ["Loading SPAR3D", "Point cloud and shape"]

GROUPS = {
    "pdiff": ["pdiff_image_tokenizer", "pdiff_camera_embedder", "pdiff_backbone"],
    "main": ["image_tokenizer", "point_embedder", "tokenizer", "camera_embedder", "backbone",
             "post_processor"],
}


class ConstantMaterial(torch.nn.Module):
    """Replaces the AlphaCLIP material estimator, which a draft preview does not need."""

    def __init__(self, *_):
        super().__init__()

    def forward(self, *_, **__):
        return {"decoder_roughness": torch.full((1, 1), 0.7, device="cuda"),
                "decoder_metallic": torch.zeros((1, 1), device="cuda")}


class Spar3DEngine(Engine):
    def _load(self):
        add_paths("spar3d")
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
        from spar3d import system
        from spar3d.models.tokenizers import image as tokenizer

        find = system.find_class
        system.find_class = lambda name: ConstantMaterial if "estimator" in name.lower() else find(name)
        # the config names DINOv2 by repository id; serve it from the local folder
        load = tokenizer.Dinov2Model.from_pretrained.__func__

        def local(cls, name, *a, **k):
            folder = repo_dir(str(name))
            return load(cls, str(folder) if folder.exists() else name, *a, **k)

        tokenizer.Dinov2Model.from_pretrained = classmethod(local)
        try:
            folder = repo_dir("stabilityai/stable-point-aware-3d")
            cfg = OmegaConf.load(folder / "config.yaml")
            OmegaConf.resolve(cfg)
            cfg.low_vram_mode = False
            model = system.SPAR3D(cfg)
            model.load_state_dict(load_file(folder / "model.safetensors"), strict=False)
        finally:
            tokenizer.Dinov2Model.from_pretrained = classmethod(load)
            system.find_class = find
        model.eval().requires_grad_(False)
        self._patch_offload(model)
        return model

    def _patch_offload(self, model) -> None:
        """Turn upstream's "rebuild modules" low-VRAM mode into RAM <-> VRAM moves."""
        def move(group: str, device: str) -> None:
            for name in GROUPS[group]:
                getattr(model, name).to(device)
            flush()
            if device == "cuda":
                self.ctx.check()
                self.ctx.progress(0.1 if group == "pdiff" else 0.5)
                self.ctx.log(f"VRAM ← SPAR3D {group}: {torch.cuda.memory_allocated() / GB:.2f} GB used, "
                             f"{free_vram():.2f} GB free")

        model.is_low_vram = True
        model._load_pdiff_modules = lambda: move("pdiff", "cuda")
        model._unload_pdiff_modules = lambda: move("pdiff", "cpu")
        model._load_main_modules = lambda: move("main", "cuda")
        model._unload_main_modules = lambda: move("main", "cpu")
        model._load_estimator_modules = lambda: None
        model._unload_estimator_modules = lambda: None

    def shape(self, image, p: dict) -> RawMesh:
        ctx = self.ctx
        ctx.stage("Loading SPAR3D")
        model = self.part("SPAR3D", self._load, 9)

        ctx.stage("Point cloud and shape")
        for name in ("decoder", "isosurface_helper", "baker", "image_processor"):
            getattr(model, name).to("cuda")
        model.dummy_param.data = model.dummy_param.data.cuda()
        model.bbox = model.bbox.cuda()
        model.sampler.guidance_scale = float(p["guidance"])
        torch.manual_seed(int(p["seed"]))
        torch.cuda.reset_peak_memory_stats()
        picture = imaging.square_crop(image, 1.3)
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                mesh, _ = model.run_image(picture, bake_resolution=int(p["texture_size"]), remesh="none")
        finally:
            model.to("cpu")
            flush()
        ctx.log(f"Peak VRAM {torch.cuda.max_memory_allocated() / GB:.2f} GB")
        if len(mesh.faces) == 0:
            raise RuntimeError("SPAR3D returned an empty mesh. Try another seed.")
        return RawMesh(mesh=mesh)
