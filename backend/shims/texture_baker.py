"""Stand-in for SPAR3D's compiled texture_baker, backed by backend.raster."""
import torch
import torch.nn as nn

from backend.raster import rasterize_uv


class TextureBaker(nn.Module):
    def rasterize(self, uv, face_indices, bake_resolution):
        findex, bary = rasterize_uv(uv.detach().float().cpu().numpy(), face_indices.cpu().numpy(),
                                    int(bake_resolution), flip_v=True)
        rast = torch.cat([torch.from_numpy(bary), torch.from_numpy(findex - 1).float().unsqueeze(-1)], dim=-1)
        return rast.to(uv.device)

    def get_mask(self, rast):
        return rast[..., -1] >= 0

    def interpolate(self, attr, rast, face_indices):
        tri = rast[..., -1].long().clamp(min=0)
        corners = attr[face_indices.long()[tri]]
        out = (rast[..., :3].unsqueeze(-1) * corners).sum(dim=-2)
        return out * self.get_mask(rast).unsqueeze(-1)
