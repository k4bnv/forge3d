"""Stand-in for Hunyuan3D-2's compiled custom_rasterizer, backed by backend.raster."""
import torch

from backend.raster import rasterize_clip


def rasterize(pos, tri, resolution, clamp_depth=None, use_depth_prior=0):
    findex, bary = rasterize_clip(pos[0].detach().float().cpu().numpy(), tri.cpu().numpy(),
                                  int(resolution[0]), int(resolution[1]))
    return torch.from_numpy(findex).to(pos.device), torch.from_numpy(bary).to(pos.device)


def interpolate(col, findices, barycentric, tri):
    f = findices - 1 + (findices == 0)
    vcol = col[0, tri.long()[f.long()]]
    result = (barycentric.unsqueeze(-1) * vcol).sum(dim=-2)
    return result.unsqueeze(0)
