"""Submanifold sparse convolution on plain torch ops, weight-compatible with spconv 2.x."""
from __future__ import annotations

import itertools

import torch
from torch import nn


class ConvAlgo:
    Native, MaskImplicitGemm, MaskSplitImplicitGemm = range(3)


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size, grid=None, voxel_num=None,
                 indice_dict=None, benchmark=False, **_):
        self._features, self.indices = features, indices
        self.spatial_shape, self.batch_size = spatial_shape, batch_size
        self.grid, self.voxel_num, self.benchmark = grid, voxel_num, benchmark
        self.indice_dict = {} if indice_dict is None else indice_dict   # neighbour tables
        self.benchmark_record, self.thrown_voxel_num = {}, None
        self.int_coords = self.force_algo = self.thrust_allocator = self._timer = self.int8_scale = None

    @property
    def features(self):
        return self._features

    def replace_feature(self, features):
        return SparseConvTensor(features, self.indices, self.spatial_shape, self.batch_size, self.grid,
                                self.voxel_num, self.indice_dict, self.benchmark)


def neighbours(indices: torch.Tensor, kernel, dilation) -> list[torch.Tensor]:
    """For every kernel cell: row of the neighbour of each voxel, or N where there is none."""
    idx = indices.long()
    n = len(idx)
    pad = max((k // 2) * d for k, d in zip(kernel, dilation))
    lo = idx[:, 1:].min(0).values - pad
    size = idx[:, 1:].max(0).values + pad + 1 - lo
    cell = idx[:, 1:] - lo
    key = ((idx[:, 0] * size[0] + cell[:, 0]) * size[1] + cell[:, 1]) * size[2] + cell[:, 2]
    ordered, rows = key.sort()
    out = []
    for offset in itertools.product(*(range(k) for k in kernel)):
        d = [(o - k // 2) * s for o, k, s in zip(offset, kernel, dilation)]
        wanted = key + (d[0] * size[1] + d[1]) * size[2] + d[2]
        at = torch.searchsorted(ordered, wanted).clamp_(max=n - 1)
        out.append(torch.where(ordered[at] == wanted, rows[at], n))
    return out


class SubMConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, bias=True, indice_key=None,
                 algo=None, **_):
        super().__init__()
        triple = lambda x: tuple(x) if isinstance(x, (list, tuple)) else (x,) * 3  # noqa: E731
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.dilation = triple(kernel_size), triple(dilation)
        self.weight = nn.Parameter(torch.empty(out_channels, *self.kernel_size, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        if self.kernel_size == (1, 1, 1):
            # spconv reads 1x1x1 weights as (in, out), not transposed; checkpoints were trained that way
            out = x.features @ self.weight.view(self.in_channels, self.out_channels)
            return x.replace_feature(out if self.bias is None else out + self.bias)
        name = (self.kernel_size, self.dilation)
        # TRELLIS replaces the coordinates but keeps sharing the dict, so check whose table it is
        owner, table = x.indice_dict.get(name, (None, None))
        if owner is not x.indices:
            table = neighbours(x.indices, self.kernel_size, self.dilation)
            x.indice_dict[name] = (x.indices, table)
        feats = torch.cat([x.features, x.features.new_zeros(1, self.in_channels)])
        kernels = self.weight.flatten(1, 3).unbind(1)       # one (out, in) matrix per cell
        # one cell at a time: memory stays at N x C instead of N x 27 x C
        out = x.features.new_zeros(len(x.features), self.out_channels)
        for rows, w in zip(table, kernels):
            out.addmm_(feats[rows], w.t())
        return x.replace_feature(out if self.bias is None else out + self.bias)


class _Unsupported(nn.Module):
    def __init__(self, *_, **__):
        raise NotImplementedError("strided sparse convolutions are not used by TRELLIS image-large")


SparseConv3d = SparseInverseConv3d = _Unsupported
