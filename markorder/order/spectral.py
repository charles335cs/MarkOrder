"""Combine low, high and luminance components from two residual predictors."""

import torch
from torch import nn

from ..operators import pool
from .residuals import GeneralHead, PairedHead

M = 28


def basis(y, c, d, detail, general):
    x = y.float()
    hp = x - pool(x)
    vals = torch.cat(
        [
            detail[1],
            general[1],
            detail[0],
            general[0],
            c.float(),
            d.float(),
            hp / (1.0 + hp.abs() / 5.0),
        ],
        1,
    )
    b, _, h, w = vals.shape
    smooth = pool(vals, 5)
    high = vals - smooth

    # Seven RGB fields contribute two frequency bands each. The channel means
    # supply another fourteen fields, broadcast over RGB.
    def gray(a):
        a = a.reshape(b, 7, 3, h, w)
        return a.mean(2, keepdim=True).expand_as(a).reshape_as(vals)

    z = torch.cat([smooth, high, gray(smooth), gray(high)], 1).reshape(b, M, -1)
    return z


def dotmat(u, v):
    return torch.bmm(u, v.transpose(1, 2)) / u.shape[-1]


def attributes(gram, support):
    scale = (gram.diagonal(dim1=1, dim2=2).clamp_min(0.0) + 0.04).sqrt()
    corr = gram / (scale[:, :, None] * scale[:, None, :])
    return torch.cat([corr.flatten(1), scale.log(), support[:, None] * 3.0], 1)


class BandWeights(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(M * M + M + 1, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(160, 96),
            nn.SiLU(),
            nn.Linear(96, M),
        )
        core = torch.zeros(2, M)
        core[0, 0] = core[0, 7] = core[1, 1] = core[1, 8] = 1.0
        self.register_buffer("core", core)

    def forward(self, features, a):
        # The learned weights have no explicit output-energy constraint.
        prior = a[:, None] * self.core[0] + (1.0 - a[:, None]) * self.core[1]
        return prior + self.mlp(features)


P = M * M + M + 1


class Balance(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(6204 + P))
        self.register_buffer("deviation", torch.ones(6204 + P))
        self.texture = nn.Sequential(
            nn.Identity(),
            nn.Linear(6204, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(256, 128),
        )
        self.region = nn.Sequential(
            nn.Identity(),
            nn.Linear(P, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(224, 160),
        )
        self.combine = nn.Sequential(
            nn.Linear(288, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.coef = nn.Linear(128, M + 1)

    def forward(self, att, f, base):
        style = ((torch.cat([att, f], 1) - self.center) / self.deviation).clamp(
            -5.0, 5.0
        )
        h = self.combine(
            torch.cat([self.texture(style[:, P:]), self.region(style[:, :P])], 1)
        )
        adapt = self.coef(h)
        cr = base * (1.0 + 0.62 * torch.tanh(adapt[:, :1])) + 0.65 * torch.tanh(
            adapt[:, 1:]
        )
        return cr


class SpectralHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail = PairedHead(conditioned=False)
        self.general = GeneralHead()
        self.bands = BandWeights()
        self.balance = Balance()
        self.register_buffer("blend", torch.empty(3))

    def forward(self, y, c, d, t, f, a):
        det = self.detail(y, c, d, t, f)
        gen = self.general(y, c, d, t)
        z = basis(y, c, d, det, gen)
        att = attributes(dotmat(z, z), a)
        ref = self.bands(att, a)
        coeff = self.balance(att, f, ref)
        p = torch.bmm(torch.stack([ref, coeff], 1), z).reshape(len(y), 2, *c.shape[1:])
        low, high, gain = self.blend.unbind(0)
        w = (low + (high - low) * a.clamp(0.0, 1.0))[:, None, None, None]
        first = w * det[0] + (1.0 - w) * gain * gen[0]
        return first, p[:, 0], p[:, 1]
