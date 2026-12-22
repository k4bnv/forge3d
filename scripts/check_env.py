"""Last step of install.bat: import everything and run a small job on the GPU."""
import importlib
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
logging.getLogger("xformers").setLevel(logging.CRITICAL)
failed = False


def check(name, fn):
    global failed
    try:
        print(f"  [ok]   {name}: {fn()}", flush=True)
    except Exception as exc:
        failed = True
        print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)


def cuda():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"torch {torch.__version__} sees no GPU. Update the NVIDIA driver (560 or newer, 570 for RTX 50).")
    x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    assert torch.isfinite((x @ x.T).float().sum())
    p = torch.cuda.get_device_properties(0)
    return f"torch {torch.__version__}, {p.name}, {p.total_memory / 1024 ** 3:.1f} GB"


def attention():
    import torch
    import xformers
    import xformers.ops as ops
    q = torch.randn(1, 64, 8, 64, device="cuda", dtype=torch.float16)
    ops.memory_efficient_attention(q, q, q)
    return xformers.__version__


def sparse():
    import torch
    sys.path.insert(0, str(ROOT / "backend" / "shims"))
    import spconv.pytorch as sp
    idx = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 2]], dtype=torch.int32, device="cuda")
    x = sp.SparseConvTensor(torch.randn(2, 4, device="cuda"), idx, [8, 8, 8], 1)
    return tuple(sp.SubMConv3d(4, 8, 3).cuda()(x).features.shape)


def trellis2():
    from backend.engines.trellis2 import _import_trellis2
    models = _import_trellis2()[0]
    return models.SparseUnetVaeDecoder.__name__


def decimation():
    import numpy as np
    import trimesh
    from backend import meshops
    s = trimesh.creation.icosphere(4)
    v, f = meshops.process_geometry(np.asarray(s.vertices), np.asarray(s.faces), 1000, 0, lambda *_: None)
    return f"{len(s.faces)} -> {len(f)} faces"


def quads():
    import numpy as np
    import trimesh
    from backend import postprocess
    s = trimesh.creation.icosphere(4)
    detail = postprocess.Detail.of(np.asarray(s.vertices), np.asarray(s.faces))
    return f"{postprocess.quads(detail, 2000)[2]} quads"


def rasterizer():
    import numpy as np
    from backend import raster
    importlib.import_module("xatlas")
    uv = np.array([[0, 0], [1, 0], [0, 1]], np.float32)
    raster.rasterize_uv(uv, np.array([[0, 1, 2]], np.int32), 32, True)
    return "numba + xatlas"


def packages():
    names = ["diffusers", "transformers", "rembg", "onnxruntime", "cv2", "skimage", "fastapi", "pynvml"]
    for n in names:
        importlib.import_module(n)
    return ", ".join(names)


if __name__ == "__main__":
    for title, fn in [("CUDA", cuda), ("xformers", attention), ("sparse conv (TRELLIS)", sparse),
                      ("TRELLIS.2 code", trellis2), ("pymeshlab", decimation), ("Instant Meshes", quads), ("CPU rasterizer", rasterizer), ("packages", packages)]:
        check(title, fn)
    sys.exit(1 if failed else 0)
