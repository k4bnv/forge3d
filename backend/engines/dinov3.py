"""DINOv3 ViT image encoder; module names follow the HuggingFace checkpoint.

The pinned transformers version does not know DINOv3, and a newer one would
break Hunyuan3D-2.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


def _rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class _Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads, d = c.num_attention_heads, c.hidden_size
        self.q_proj = nn.Linear(d, d, bias=c.query_bias)
        self.k_proj = nn.Linear(d, d, bias=c.key_bias)
        self.v_proj = nn.Linear(d, d, bias=c.value_bias)
        self.o_proj = nn.Linear(d, d, bias=c.proj_bias)

    def forward(self, x, cos, sin):
        q, k, v = (p(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)
                   for p in (self.q_proj, self.k_proj, self.v_proj))
        n = q.shape[2] - len(cos)       # class and register tokens have no position
        q, k = (torch.cat([t[:, :, :n], _rotate(t[:, :, n:], cos, sin)], 2) for t in (q, k))
        return self.o_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class _Scale(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * self.lambda1


class _Mlp(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=c.mlp_bias)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=c.mlp_bias)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x)))


class _Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.hidden_size
        self.norm1, self.norm2 = (nn.LayerNorm(d, eps=c.layer_norm_eps) for _ in range(2))
        self.attention, self.mlp = _Attention(c), _Mlp(c)
        self.layer_scale1, self.layer_scale2 = _Scale(d), _Scale(d)

    def forward(self, x, cos, sin):
        x = x + self.layer_scale1(self.attention(self.norm1(x), cos, sin))
        return x + self.layer_scale2(self.mlp(self.norm2(x)))


class _Embeddings(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.hidden_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        self.register_tokens = nn.Parameter(torch.zeros(1, c.num_register_tokens, d))
        self.patch_embeddings = nn.Conv2d(3, d, c.patch_size, c.patch_size)

    def forward(self, x):
        x = self.patch_embeddings(x).flatten(2).transpose(1, 2)
        n = len(x)
        return torch.cat([self.cls_token.expand(n, -1, -1), self.register_tokens.expand(n, -1, -1), x], 1)


DEFAULTS = {"patch_size": 16, "layer_norm_eps": 1e-5, "rope_theta": 100.0, "query_bias": True, "key_bias": False,
            "value_bias": True, "proj_bias": True, "mlp_bias": True, "use_gated_mlp": False, "hidden_act": "gelu"}


class DinoV3(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        c = self.config = SimpleNamespace(**{**DEFAULTS, **config})
        if c.use_gated_mlp or c.hidden_act != "gelu":
            raise ValueError("this DINOv3 variant is not supported")
        self.embeddings = _Embeddings(c)
        self.layer = nn.ModuleList(_Layer(c) for _ in range(c.num_hidden_layers))
        self.norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)   # in the checkpoint, unused by TRELLIS.2

    @classmethod
    def load(cls, folder: Path) -> "DinoV3":
        from safetensors.torch import load_file
        model = cls(json.loads((folder / "config.json").read_text()))
        model.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
        return model.eval().requires_grad_(False)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Normalized pixels (B, 3, H, W) to the tokens of the last layer, before its norm."""
        c, dev = self.config, pixels.device
        h, w = (torch.arange(0.5, s // c.patch_size, device=dev) / (s // c.patch_size) * 2 - 1 for s in pixels.shape[2:])
        yx = torch.stack(torch.meshgrid(h, w, indexing="ij"), -1).flatten(0, 1)
        freq = 1 / c.rope_theta ** torch.arange(0, 1, 4 / (c.hidden_size // c.num_attention_heads), device=dev)
        angle = (2 * math.pi * yx[:, :, None] * freq).flatten(1).tile(2)
        cos, sin = angle.cos().to(pixels.dtype), angle.sin().to(pixels.dtype)
        x = self.embeddings(pixels)
        for layer in self.layer:
            x = layer(x, cos, sin)
        return x
