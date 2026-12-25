"""Single-image spatial, color and residual descriptors for agreement scoring."""

import torch
from torch import nn
from torch.nn import functional as F

from ..decoder import ResidualBlock, conv
from ..operators import pool
from ..statistics import color_cycle
from .proposals import residual


def forensic(y):
    x = y.float()
    high = x - pool(x, 3)
    col = high - high.mean(1, keepdim=True)
    ed = torch.minimum(x, 255.0 - x)
    sg = torch.sign(x - 127.5)
    # Local curvature, cross-channel discrepancies, clipping, rounding and color quantization
    # are measured in the same coordinates for every source.
    v = F.pad(x, (1, 1, 1, 1), mode="replicate")
    dx = x - 0.5 * (v[:, :, 1:-1, 2:] + v[:, :, 1:-1, :-2])
    dy = x - 0.5 * (v[:, :, 2:, 1:-1] + v[:, :, :-2, 1:-1])
    z = high / (1.5 + pool(high.abs(), 5))
    cycle = x - color_cycle(y).float()
    return torch.cat(
        [
            (high * 0.62).tanh(),
            (col * 0.8).tanh(),
            (dx * 0.6).tanh(),
            (dy * 0.6).tanh(),
            z.clamp(-3, 3),
            (x.remainder(2) * 2.0 - 1.0),
            cycle,
            sg * (ed < 0.5).float(),
            sg * (1.0 - ed / 8.0).relu(),
            (high.abs() + 0.125).log() * 0.65,
        ],
        1,
    )


def moment(v):
    p = v.float()
    return torch.cat((p.mean((2, 3)), (p.square().mean((2, 3)) + 0.0001).sqrt()), 1)


class TraceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.s1 = nn.Sequential(
            nn.PixelUnshuffle(2), conv(120, 64, 1), ResidualBlock(64)
        )
        self.s2 = nn.Sequential(
            nn.PixelUnshuffle(2), conv(256, 96, 1), ResidualBlock(96), ResidualBlock(96)
        )
        self.s3 = nn.Sequential(
            nn.PixelUnshuffle(2),
            conv(384, 160, 1),
            ResidualBlock(160),
            ResidualBlock(160),
        )
        self.s4 = nn.Sequential(
            nn.PixelUnshuffle(2), conv(640, 192, 1), ResidualBlock(192)
        )
        self.ag = nn.Sequential(
            nn.BatchNorm1d(1024),
            nn.Linear(1024, 384),
            nn.BatchNorm1d(384),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(384, 192),
        )

    def forward(self, y):
        z = forensic(y).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=y.is_cuda):
            a = self.s1(z)
            b = self.s2(a)
            c = self.s3(b)
            d = self.s4(c)
            value = self.ag(torch.cat([moment(v) for v in (a, b, c, d)], 1))
        u, h = value.float().chunk(2, 1)
        out = torch.cat([F.normalize(u, dim=1), F.normalize(h, dim=1)], 1)
        return out


def inner(a, b):
    # Joint feature histograms, measuring how the last edit has affected the other channels.
    af = a.flatten(2)
    bf = b.flatten(2)
    return (af @ bf.transpose(1, 2)) / af.shape[2]


def observations(y):
    x = y.float()
    r = x - pool(x)
    mag = pool(r.abs(), 5)
    g = r / (mag + 1.0)
    h = r - r.mean(1, keepdim=True)
    edge = (x - 127.5).sign()
    val = torch.minimum(x, 255.0 - x)
    near = (1.0 - val / 16.0).relu()
    side = (1.0 - val / 4.0).relu()
    clipped = (val == 0).float()
    cy = color_cycle(y).float() - x
    z = F.pad(x, (1, 1, 1, 1), mode="replicate")
    dx = x - z[:, :, 1:-1, :-2]
    dy = x - z[:, :, :-2, 1:-1]
    mx = x - (z[:, :, 1:-1, :-2] + z[:, :, 1:-1, 2:]) * 0.5
    my = x - (z[:, :, :-2, 1:-1] + z[:, :, 2:, 1:-1]) * 0.5
    sign = lambda t: t.sign()
    soft = lambda t: (t / 2.0).tanh()

    def local(a):
        return torch.cat([a, a.abs()], 1)

    chi = 2 * (x % 2) - 1.0
    phases = [
        chi,
        cy,
        cy.abs(),
        sign(h),
        soft(h),
        soft(g),
        soft(r),
        soft(mx),
        soft(my),
        ((x % 4.0) - 1.5) / 1.5,
        (r / 12.0).tanh(),
        (x - 127.5) / 128.0,
        edge,
    ]
    # Smooth local neighborhoods; residual moments relative to the nearest image boundary.
    edges = [
        clipped,
        near,
        side,
        (val == 1).float(),
        (val == 2).float(),
        (val == 3).float(),
        near * edge,
        side * edge,
        clipped * edge,
        1.0 / (1.0 + mag),
        r.abs() / (1.0 + r.abs()),
        h.abs() / (1.0 + h.abs()),
        1.0 / (1.0 + h.square()),
        g.abs(),
        soft(mx).abs(),
        soft(my).abs(),
    ]
    desc = torch.cat(phases + edges, 1)
    m = inner(desc, desc)
    mu = desc.mean((2, 3))
    std = (m.diagonal(dim1=1, dim2=2) - mu.square()).clamp_min(0.0).add(0.00005).sqrt()
    cov = m - mu[:, :, None] * mu[:, None]
    cov = cov / (std[:, :, None] * std[:, None])
    ij = torch.triu_indices(desc.shape[1], desc.shape[1], 1, device=y.device)
    clip = torch.cat([(val == j).float() for j in range(10)], 1)
    smooth = 0.25 + pool(near, 5)
    weight = torch.cat(
        [
            1.0 / (1.0 + mag),
            smooth,
            pool(side, 3),
            soft(g) * edge,
            soft(h) * edge,
            cy * edge,
            chi * edge,
            soft(dx) * edge,
            soft(dy) * edge,
        ],
        1,
    )
    hist = inner(clip, weight) / (clip.mean((2, 3))[:, :, None] + 0.0001)
    # Signed co-occurrences in both directions; several thresholds capture nonlinear interactions.
    xc = torch.cat([local(soft(xi)) for xi in (mx, my, h, dx, dy, g, cy, chi)], 1)
    norm = xc - xc.mean((2, 3), keepdim=True)
    dual = torch.cat(
        [soft(h), soft(g), chi, cy, sign(mx), sign(my), soft(dx), soft(dy)], 1
    )
    corr = inner(norm[:, :, :, 1:], dual[:, :, :, :-1]) + inner(
        norm[:, :, 1:, :], dual[:, :, :-1, :]
    )
    # Adjacent signed residual bins, preserving exact integer information.
    hv = torch.cat(
        [
            dx,
            dy,
            (2.0 * mx),
            (2.0 * my),
            dx - dx.mean(1, keepdim=True),
            dy - dy.mean(1, keepdim=True),
        ],
        1,
    )
    f = hv.abs().round().clamp(0, 6)
    pairs = torch.cat([f[:, :9, :, :-1], f[:, 9:, :, :-1]], 1) * 7 + f[:, :, :, 1:]
    counts = torch.zeros((len(y), f.shape[1], 49), dtype=torch.int32, device=y.device)
    pos = pairs.long().flatten(2)
    counts.scatter_add_(2, pos, torch.ones_like(pos, dtype=torch.int32))
    freq = (counts.float() + 1.0).log()
    return torch.cat(
        [
            mu,
            std,
            cov[:, ij[0], ij[1]],
            hist.flatten(1),
            corr.flatten(1),
            freq.flatten(1),
        ],
        1,
    )


def fingerprints(r):
    a = r.float()
    low = pool(a, 5)
    high = a - low
    m = a - a.mean(1, keepdim=True)
    v = torch.cat([a, low, high, m, high - high.mean(1, keepdim=True)], 1)
    scale = (v.square().mean((2, 3), keepdim=True) + 0.0005).sqrt()
    x = v / scale
    mat = x.flatten(2)
    g = (mat @ mat.transpose(1, 2)) / mat.shape[2]
    vec = [scale.flatten(1).log(), v.mean((2, 3)), x.abs().mean((2, 3)), g.flatten(1)]
    for k in (1, 2, 4, 8, 16):
        vec.extend(
            [
                (x[:, :, :, k:] * x[:, :, :, :-k]).mean((2, 3)),
                (x[:, :, k:, :] * x[:, :, :-k, :]).mean((2, 3)),
                (x[:, :, k:, k:] * x[:, :, :-k, :-k]).mean((2, 3)),
            ]
        )
    p = x[:, :9].reshape(len(a), 9, 32, 8, 32, 8)
    for t in [p, p.abs()]:
        vec.append(t.mean((2, 4)).flatten(1))
    return torch.cat(vec, 1)


def fields_signature(terms, action):
    # The agreement score uses descriptors of the candidate, then the initial
    # late and early predictions, in that order.
    q = residual(terms, action)
    return torch.cat([fingerprints(r) for r in [q, terms[1], terms[2]]], dim=1)
