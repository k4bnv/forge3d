"""Stand-in for SPAR3D's compiled uv_unwrapper, using xatlas."""
import numpy as np
import torch
import torch.nn as nn


class Unwrapper(nn.Module):
    def forward(self, vertex_positions, vertex_normals, triangle_idxs, island_padding):
        import xatlas
        _, faces, uvs = xatlas.parametrize(
            vertex_positions.detach().cpu().numpy().astype(np.float32),
            triangle_idxs.detach().cpu().numpy().astype(np.uint32))
        dev = vertex_positions.device
        return (torch.from_numpy(uvs.astype(np.float32)).to(dev),
                torch.from_numpy(faces.astype(np.int64)).to(dev))
