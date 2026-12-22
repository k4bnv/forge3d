"""GPU memory profiles: what each VRAM size gets by default. No torch here.

cap    hard limit for PyTorch in GB; None = use whatever is free
keep   leave networks in VRAM between stages while they fit (faster repeat runs)
"""
from __future__ import annotations

import copy

PROFILES: dict[int, dict] = {
    4: {"title": "4 GB", "cap": 3.4, "keep": False,
        "note": "Hunyuan3D-2 texture needs more than 4 GB, so it is off by default. TRELLIS fits with color."},
    6: {"title": "6 GB", "cap": 5.2, "keep": False, "note": "Lower octree resolution by default."},
    8: {"title": "8 GB", "cap": None, "keep": False, "note": "One network in VRAM at a time."},
    12: {"title": "12 GB", "cap": None, "keep": True, "note": "Networks stay in VRAM while they fit."},
    16: {"title": "16 GB", "cap": None, "keep": True, "note": "Networks stay in VRAM, higher defaults."},
    24: {"title": "24 GB or more", "cap": None, "keep": True, "note": "Everything stays in VRAM, highest defaults."},
}


def detect(total_bytes: int) -> int:
    """Largest profile that fits the card; cards report slightly less than their nominal size."""
    gb = total_bytes / 1024 ** 3 + 0.6
    return max((g for g in PROFILES if g <= gb), default=min(PROFILES))


def _hy(variant, steps, octree, texture=True, guidance=5.0):
    return {"variant": variant, "steps": steps, "guidance": guidance, "octree": octree, "texture": texture}


# per profile: (Hunyuan settings, target faces, texture size) for each preset
_TABLE = {
    4: {"draft": (_hy("turbo", 5, 192, False), 15000, 1024),
        "balanced": (_hy("turbo", 8, 256, False), 40000, 1024),
        "max": (_hy("turbo", 10, 384, False), 80000, 2048)},
    6: {"draft": (_hy("turbo", 5, 192, False), 15000, 1024),
        "balanced": (_hy("turbo", 8, 256), 40000, 1024),
        "max": (_hy("turbo", 10, 384), 70000, 2048)},
    8: {"draft": (_hy("turbo", 5, 192, False), 15000, 1024),
        "balanced": (_hy("turbo", 8, 320), 40000, 1024),
        "max": (_hy("full", 40, 512, guidance=5.5), 90000, 2048)},
    12: {"draft": (_hy("turbo", 5, 256, False), 20000, 1024),
         "balanced": (_hy("turbo", 8, 384), 60000, 2048),
         "max": (_hy("full", 40, 512, guidance=5.5), 120000, 2048)},
    16: {"draft": (_hy("turbo", 5, 256), 20000, 1024),
         "balanced": (_hy("turbo", 10, 448), 80000, 2048),
         "max": (_hy("full", 50, 512, guidance=5.5), 150000, 2048)},
    24: {"draft": (_hy("turbo", 5, 256), 20000, 1024),
         "balanced": (_hy("turbo", 10, 512), 90000, 2048),
         "max": (_hy("full", 50, 512, guidance=5.5), 200000, 2048)},
}
_TITLES = {"draft": "Quick draft", "balanced": "Balanced", "max": "Maximum detail"}
# steps, guidance, grid; the last one is limited by the profile
_TRELLIS2 = {"draft": (12, 7.5, 512), "balanced": (12, 7.5, 1024), "max": (20, 7.5, 1536)}
_TRELLIS2_LIMIT = {4: 512, 6: 1024, 8: 1024}
_TRELLIS = {"draft": (12, 5.0), "balanced": (25, 5.0), "max": (40, 6.0)}


def presets(profile: int) -> dict[str, dict]:
    out = {}
    for key, (hunyuan, faces, size) in _TABLE[profile].items():
        steps, guidance = _TRELLIS[key]
        out[key] = {
            "title": _TITLES[key],
            "common": {"target_faces": faces, "texture_size": size, "taubin": 0, "flatten": 0},
            "hunyuan3d": copy.copy(hunyuan),
            # exists only as a turbo model
            "hunyuan3d_mv": {**{k: v for k, v in hunyuan.items() if k != "variant"}, "steps": min(hunyuan["steps"], 20),
                             "flatten": 40},        # its large surfaces come out dented
            "trellis": {"steps": steps, "guidance": guidance, "texture": True},
            "trellis2": {"steps": _TRELLIS2[key][0], "guidance": _TRELLIS2[key][1], "texture": True,
                         "resolution": min(_TRELLIS2[key][2], _TRELLIS2_LIMIT.get(profile, 1536)),
                         "texture_size": size if key == "draft" else 2048},
            "spar3d": {"guidance": 3.0, "texture": True},
        }
    return out
