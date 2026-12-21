"""Map one image's statistics to an RGB filter and a mixing weight."""

import torch
from torch import nn
from torch.nn import functional as F

from .operators import proj, unit


def _support(query, keys, magnitudes, densities):
    similarity = F.normalize(query, dim=1) @ keys.T
    values, ids = similarity.topk(20, dim=1)
    distance = (1.0 - values[:, :8].mean(1)).clamp_min(1e-7)
    local_density = densities[ids].mean(1)
    length = query.norm(dim=1, keepdim=True).clamp_min(1e-5)
    mismatch = (length / magnitudes[ids]).log().abs().mean(1)
    return torch.stack(
        [distance / local_density.sqrt(), distance * (0.30 + mismatch)], dim=1
    ).log()


class Calibration(nn.Module):
    """Compute the filter response S and the data-dependent interpolation weight alpha."""

    def __init__(self):
        super().__init__()
        # Fixed sizes of the released descriptor, reference dictionary and RGB filters.
        n, f, channels = 9832, 6204, 3 * 159
        shapes = {
            "mu": (f,),
            "sig": (f,),
            "origin": (f,),
            "axes": (f, 24),
            "center": (f,),
            "std": (f,),
            "shift": (4,),
            "spread": (4,),
            "linear": (8409, channels),
            "offset": (channels,),
            "radial": (n, channels),
            "limit18": (),
        }
        for dim in (18, 24):
            shapes[f"k{dim}"] = (n, dim)
            shapes[f"m{dim}"] = shapes[f"d{dim}"] = (n,)
        for name, size in shapes.items():
            self.register_buffer(name, torch.empty(size))

    def weight(self, t):
        support = torch.cat(
            [
                _support(t[:, :18], self.k18, self.m18, self.d18),
                _support(t, self.k24, self.m24, self.d24),
            ],
            dim=1,
        )
        z = (support - self.shift) / self.spread
        risk = 0.85 * z[:, 1::2].mean(1) + 0.15 * z.mean(1)
        return (0.5 + 3.0 * (self.limit18 - risk)).clamp(0.0, 1.0)

    def forward(self, total, features, maps):
        t = (((features - self.mu) / self.sig).clamp(-12, 12) - self.origin) @ self.axes
        x = ((features - self.center) / self.std).clamp(-5, 5)
        groups = (t, x[:, 1143:3171], x[:, -153:], x)
        code = torch.cat([F.normalize(group, dim=1) for group in groups], dim=1)
        similarity = (F.normalize(t[:, :18], dim=1) @ self.k18.T).clamp(-1, 1)
        coeff = (
            code @ self.linear
            + self.offset
            + torch.exp(1.6 * (similarity - 1)) @ self.radial
        )
        response = (coeff.view(len(total), 3, 159) @ maps).view_as(total)
        return unit(proj(total, response)), self.weight(t)
