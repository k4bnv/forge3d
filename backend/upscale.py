"""Real-ESRGAN x4 for the painted views, so that 2K and 4K textures hold real edges.

The network is RRDBNet from Real-ESRGAN (BSD 3-Clause, Xintao Wang), written out
here because the original package pulls in basicsr, which no longer installs cleanly.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from .config import COMPONENTS, repo_dir

SCALE = 4
PAD = 16        # context around a tile, hides the seams


def _act(x):
    return F.leaky_relu(x, 0.2, inplace=True)


class _Dense(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        for i in range(5):
            setattr(self, f"conv{i + 1}", nn.Conv2d(nf + i * gc, gc if i < 4 else nf, 3, 1, 1))

    def forward(self, x):
        feats = [x]
        for i in range(1, 5):
            feats.append(_act(getattr(self, f"conv{i}")(torch.cat(feats, 1))))
        return self.conv5(torch.cat(feats, 1)) * 0.2 + x


class _RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = _Dense(), _Dense(), _Dense()

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, nf=64, blocks=23):
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[_RRDB() for _ in range(blocks)])
        self.conv_body, self.conv_up1, self.conv_up2, self.conv_hr = (nn.Conv2d(nf, nf, 3, 1, 1) for _ in range(4))
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)

    def forward(self, x):
        x = self.conv_first(x)
        x = x + self.conv_body(self.body(x))
        x = _act(self.conv_up1(F.interpolate(x, scale_factor=2, mode="nearest")))
        x = _act(self.conv_up2(F.interpolate(x, scale_factor=2, mode="nearest")))
        return self.conv_last(_act(self.conv_hr(x)))


def load() -> RRDBNet:
    spec = COMPONENTS["esrgan"]
    state = torch.load(repo_dir(spec["repo"]) / spec["files"][0], map_location="cpu", weights_only=True)
    net = RRDBNet()
    net.load_state_dict(state["params_ema"])
    return net.half().eval().requires_grad_(False)


@torch.no_grad()
def upscale(net: RRDBNet, image: Image.Image, tile: int, check=lambda: None) -> Image.Image:
    """Four times larger. Tiles overlap by PAD pixels; only their centres are kept."""
    x = torch.from_numpy(np.array(image.convert("RGB"))).cuda().half().permute(2, 0, 1)[None] / 255
    h, w = x.shape[-2:]
    out = torch.empty((h * SCALE, w * SCALE, 3), dtype=torch.uint8)
    x = F.pad(x, [PAD] * 4, mode="replicate")
    for top in range(0, h, tile):
        for left in range(0, w, tile):
            check()
            th, tw = min(tile, h - top), min(tile, w - left)
            y = net(x[..., top:top + th + 2 * PAD, left:left + tw + 2 * PAD])
            y = y[0, :, PAD * SCALE:(PAD + th) * SCALE, PAD * SCALE:(PAD + tw) * SCALE]
            out[top * SCALE:(top + th) * SCALE, left * SCALE:(left + tw) * SCALE] = \
                (y.float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu()
    return Image.fromarray(out.numpy())
