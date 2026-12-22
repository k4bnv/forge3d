"""Paths and the model registry. Imports nothing heavy: the GUI server loads it."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("FORGE3D_MODELS", ROOT / "models"))
THIRD_PARTY = ROOT / "third_party"
SHIMS = ROOT / "backend" / "shims"
WORK_DIR = Path(os.environ.get("FORGE3D_WORKSPACE", ROOT / "workspace"))
UPLOADS = WORK_DIR / "uploads"
OUTPUTS = WORK_DIR / "outputs"
FRONTEND = ROOT / "frontend"

for _d in (MODELS_DIR, UPLOADS, OUTPUTS):
    _d.mkdir(parents=True, exist_ok=True)

GB = 1024 ** 3


def repo_dir(repo: str) -> Path:
    return MODELS_DIR / repo.replace("/", "--")


# A component is a set of files from one HuggingFace repository at a pinned revision,
# or a single file with a url and a checksum.
COMPONENTS: dict[str, dict] = {
    "hy_shape_turbo": {
        "title": "Hunyuan3D-2 Shape (turbo)", "gb": 4.6, "repo": "tencent/Hunyuan3D-2",
        "revision": "9cd649ba6913f7a852e3286bad86bfa9a2d83dcf",
        "files": ["hunyuan3d-dit-v2-0-turbo/config.yaml",
                  "hunyuan3d-dit-v2-0-turbo/model.fp16.safetensors"],
    },
    "hy_shape_full": {
        "title": "Hunyuan3D-2 Shape (full)", "gb": 4.6, "repo": "tencent/Hunyuan3D-2",
        "revision": "9cd649ba6913f7a852e3286bad86bfa9a2d83dcf",
        "files": ["hunyuan3d-dit-v2-0/config.yaml",
                  "hunyuan3d-dit-v2-0/model.fp16.safetensors"],
    },
    "hy_shape_mv": {
        "title": "Hunyuan3D-2mv Shape (several views)", "gb": 4.6, "repo": "tencent/Hunyuan3D-2mv",
        "revision": "3a761b539b29fe4ff64714813aa9560fd66f5de0",
        "files": ["hunyuan3d-dit-v2-mv-turbo/config.yaml",
                  "hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors"],
    },
    "hy_delight": {
        "title": "Hunyuan3D-2 Delight (removes light and shadows)", "gb": 4.0, "repo": "tencent/Hunyuan3D-2",
        "revision": "9cd649ba6913f7a852e3286bad86bfa9a2d83dcf", "files": ["hunyuan3d-delight-v2-0/*"],
    },
    "hy_paint": {
        "title": "Hunyuan3D-2 Texture Paint (turbo)", "gb": 7.2, "repo": "tencent/Hunyuan3D-2",
        "revision": "9cd649ba6913f7a852e3286bad86bfa9a2d83dcf",
        "files": ["hunyuan3d-paint-v2-0-turbo/scheduler/*",
                  "hunyuan3d-paint-v2-0-turbo/unet/config.json",
                  "hunyuan3d-paint-v2-0-turbo/unet/diffusion_pytorch_model.bin",
                  "hunyuan3d-paint-v2-0-turbo/vae/*"],
        # The .safetensors next to this .bin is a DIFFERENT checkpoint (weights differ by up to
        # 0.1); Tencent's own code loads the .bin. The text/image encoders of the
        # paint model are not used at inference (2.6 GB saved).
    },
    "esrgan": {
        "title": "Real-ESRGAN x4 (sharper Hunyuan3D-2 textures)", "gb": 0.07, "repo": "xinntao/Real-ESRGAN",
        "revision": "v0.1.0", "files": ["RealESRGAN_x4plus.pth"],
        # not on HuggingFace: one file from the author's GitHub release
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
    },
    "trellis": {
        "title": "TRELLIS image-large", "gb": 2.5, "repo": "microsoft/TRELLIS-image-large",
        "revision": "25e0d31ffbebe4b5a97464dd851910efc3002d96",
        "files": ["pipeline.json", "ckpts/ss_dec_*", "ckpts/ss_flow_*",
                  "ckpts/slat_flow_*", "ckpts/slat_dec_mesh_*"],
    },
    "trellis2": {
        "title": "TRELLIS.2 4B", "gb": 9.0, "repo": "microsoft/TRELLIS.2-4B",
        "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
        "files": ["pipeline.json", "ckpts/ss_flow_*", "ckpts/*_512_bf16.*", "ckpts/shape_dec_*", "ckpts/tex_dec_*"],
    },
    "trellis2_hd": {
        "title": "TRELLIS.2 4B, 1024 and 1536", "gb": 4.8, "repo": "microsoft/TRELLIS.2-4B",
        "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
        "files": ["ckpts/*_1024_bf16.*"],
    },
    "trellis2_ss": {
        "title": "TRELLIS structure decoder (for TRELLIS.2)", "gb": 0.14, "repo": "microsoft/TRELLIS-image-large",
        "revision": "25e0d31ffbebe4b5a97464dd851910efc3002d96", "files": ["ckpts/ss_dec_*"],
    },
    "dinov3": {
        "title": "DINOv3 ViT-L/16 (for TRELLIS.2)", "gb": 1.1, "repo": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "revision": "ea8dc2863c51be0a264bab82070e3e8836b02d51",
        "files": ["LICENSE.md", "config.json", "model.safetensors"], "gated": True,
    },
    "dinov2_reg": {
        "title": "DINOv2 ViT-L/14 (registers)", "gb": 1.1, "repo": "facebook/dinov2-with-registers-large",
        "revision": "e4c89a4e05589de9b3e188688a303d0f3c04d0f3",
        "files": ["config.json", "model.safetensors"],
    },
    "spar3d": {
        "title": "SPAR3D", "gb": 6.8, "repo": "stabilityai/stable-point-aware-3d",
        "revision": "5699918cb34f55cd7d828493d2725f3038313761",
        "files": ["config.yaml", "model.safetensors"], "gated": True,
    },
    "dinov2_large": {
        "title": "DINOv2 ViT-L/14", "gb": 1.1, "repo": "facebook/dinov2-large",
        "revision": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
        "files": ["config.json", "model.safetensors"],
    },
}

ENGINES: dict[str, dict] = {
    "hunyuan3d": {
        "title": "Hunyuan3D-2", "vendor": "Tencent",
        "tagline": "Hard-surface and fine detail. Shape and texture run separately.",
        "variants": {"turbo": "Turbo (5–10 steps)", "full": "Full (30–50 steps)"},
        "license": "Tencent Hunyuan Community License: not valid in the EU, the UK and South Korea",
    },
    "hunyuan3d_mv": {
        "title": "Hunyuan3D-2mv", "vendor": "Tencent",
        "tagline": "For a sheet with 2 to 6 views of one object. Closest to the drawings.",
        "variants": {}, "license": "Tencent Hunyuan Community License: not valid in the EU, the UK and South Korea",
    },
    "trellis": {
        "title": "TRELLIS", "vendor": "Microsoft",
        "tagline": "Volumetric and organic forms, color comes with the geometry.",
        "variants": {}, "license": "MIT (FlexiCubes: Apache 2.0)",
    },
    "trellis2": {
        "title": "TRELLIS.2", "vendor": "Microsoft",
        "tagline": "High-resolution geometry, with metal and roughness maps. Slower.",
        "variants": {}, "license": "MIT (image encoder: DINOv3 License, gated weights)",
    },
    "spar3d": {
        "title": "SPAR3D", "vendor": "Stability AI",
        "tagline": "Fast draft to check the silhouette.",
        "variants": {}, "license": "Stability AI Community License, gated weights",
    },
}


def paint_components(params: dict) -> list[str]:
    return ["hy_paint"] + views_components(params)


def views_components(params: dict) -> list[str]:
    """For colors taken from the pictures themselves."""
    return (["hy_delight"] if params.get("delight", True) else []) + (["esrgan"] if params.get("upscale") else [])


def required_components(engine: str, params: dict) -> list[str]:
    if engine == "hunyuan3d_mv":        # its colors come from the pictures
        return ["hy_shape_mv"] + (views_components(params) if params.get("texture", True) else [])
    if engine == "hunyuan3d":
        need = ["hy_shape_full" if params.get("variant") == "full" else "hy_shape_turbo"]
        if params.get("texture", True):
            need += paint_components(params)
        return need
    if engine == "trellis":
        return ["trellis", "dinov2_reg"]
    if engine == "trellis2":
        return ["trellis2", "trellis2_ss", "dinov3"] + (["trellis2_hd"] if params.get("resolution", 1024) > 512 else [])
    if engine == "spar3d":
        return ["spar3d", "dinov2_large"]
    raise ValueError(f"unknown engine {engine}")
