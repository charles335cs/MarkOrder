"""Construct the six residual fields and the context for direction correction."""

import torch
from torch import nn
from torch.nn import functional as F

from ..operators import pool
from .residuals import OrderFeatures, PairedHead, RankEstimator
from .spectral import SpectralHead

SPECTRAL_OPTIONS = 7
PROTECTED_OPTIONS = 8
DIM = 96 + 3 * (64 + 8)


def observable(y, c, d, order, fields):
    x = y.float()
    hp = x - pool(x)
    maps = torch.stack(
        [
            *fields,
            c.float(),
            d.float(),
            hp / (1.0 + hp.abs() / 5.0),
            (x - pool(x, 7)).tanh(),
        ],
        1,
    )

    def parts(b):
        b = b.flatten(2)
        g = torch.bmm(b, b.transpose(1, 2)) / b.shape[-1]
        w = (g.diagonal(dim1=1, dim2=2) + 0.01).sqrt()
        return (g / (w[:, None] * w[:, :, None])).flatten(1), w.log()

    smooth = pool(maps.flatten(0, 1), 5).view_as(maps)
    color = maps - maps.mean(2, keepdim=True)
    return torch.cat([order, *parts(smooth), *parts(maps - smooth), *parts(color)], 1)


class Risk(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(DIM))
        self.register_buffer("scale", torch.ones(DIM))
        self.body = nn.Sequential(
            nn.Identity(),
            nn.Linear(DIM, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, SPECTRAL_OPTIONS * 3),
        )

    def forward(self, x):
        z = self.body(((x - self.center) / self.scale).clamp(-4, 4)).reshape(
            -1, SPECTRAL_OPTIONS, 3
        )
        return z


def policy_value(logits):
    v = logits.sigmoid()
    return v[:, :, 0] + 0.50 * (v[:, :, 1] - v[:, :, 2])


def residual(fields, w):
    # Form one signal before subtraction and quantization.
    return sum(field * w[:, j, None, None, None] for j, field in enumerate(fields))


WIDTH = DIM + SPECTRAL_OPTIONS + 3 * (7 * 7 + 7)


def spatial_fields(first, second, prior):
    # Independent estimates of the two signals can still be correlated.
    # Use a regularized projection per spatial neighbourhood and frequency band.
    def remove_shared(p, q, r):
        terms = torch.cat([p * q, q.square(), p.square(), p * r], 1)
        s = F.avg_pool2d(terms, 16, 16).reshape(len(p), 4, 3, 16, 16).mean(2)
        pq, qq, pp, pr = s.split(1, 1)
        w = (pq / (qq + 0.50)).clamp(-0.8, 0.8)
        leak = ((pr - pq) / (pp + 0.75)).clamp(0.0, 0.9)
        aligned = F.interpolate(
            torch.cat([w, leak], 1),
            size=p.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        safe = p - aligned[:, :1] * q
        return safe, safe * aligned[:, 1:]

    v = torch.cat([first, second, prior], 1)
    smooth = pool(v, 5)
    p1, a1 = remove_shared(*smooth.chunk(3, 1))
    p2, a2 = remove_shared(*(v - smooth).chunk(3, 1))
    return p1 + p2, a1 + a2


def signatures(fields):
    b = torch.stack(fields, 1)

    def summary(z):
        m = z.flatten(2)
        g = torch.bmm(m, m.transpose(1, 2)) / m.shape[-1]
        w = (g.diagonal(dim1=1, dim2=2) + 0.02).sqrt()
        return torch.cat([(g / (w[:, None] * w[:, :, None])).flatten(1), w.log()], 1)

    lo = pool(b.flatten(0, 1), 5).view_as(b)
    return torch.cat(
        [summary(lo), summary(b - lo), summary(b - b.mean(2, keepdim=True))], 1
    )


class ResponseEstimator(nn.Module):
    """Predict credit, early/late bit agreement and the early bit loss relative to input."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.fc = nn.Sequential(
            nn.Identity(),
            nn.Linear(WIDTH, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(192, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(96, PROTECTED_OPTIONS * 4),
        )

    def forward(self, x):
        return self.fc(((x - self.center) / self.scale).clamp(-4.0, 4.0)).reshape(
            -1, PROTECTED_OPTIONS, 4
        )


def patches(y, terms):
    # Alignment with local brightness limits, texture, and colour. All inputs
    # here are available for the single observed image.
    x = y.float()
    high = x - pool(x, 3)
    flat = 1.0 / (1.0 + pool(high.abs(), 5))
    edges = high / (1.0 + high.abs())
    sat = (1.0 - torch.minimum(x, 255.0 - x) / 12.0).relu() * torch.sign(x - 127.5)
    col = torch.tanh((high - high.mean(1, keepdim=True)) / 2.0)
    low = (x - 127.5) / 128.0
    v = torch.stack(terms, 1)
    guide = torch.stack([flat, edges, sat, col, low], 1)
    factors = v.transpose(1, 2).flatten(3)
    obs = guide.transpose(1, 2).flatten(3)
    normalized = factors / (factors.square().mean(3, keepdim=True) + 0.05).sqrt()
    # residual moments per colour
    return ((normalized @ obs.transpose(2, 3)) / factors.shape[-1]).flatten(1)


class Proposals(nn.Module):
    """Score spectral candidates, protect the earlier field, then estimate the pair."""

    def __init__(self):
        super().__init__()
        self.spectral = SpectralHead()
        self.order = OrderFeatures()
        self.refined = PairedHead()
        self.risk = nn.ModuleList([Risk() for _ in range(3)])
        self.shield = PairedHead()
        self.response_est = nn.ModuleList([ResponseEstimator() for _ in range(4)])
        self.rank = RankEstimator()
        for key, shape in {
            "paths": (SPECTRAL_OPTIONS, 4),
            "default": (SPECTRAL_OPTIONS,),
            "bias": (SPECTRAL_OPTIONS,),
            "dynamic": (),
            "combos": (PROTECTED_OPTIONS, 5),
            "utility": (4,),
            "offset": (PROTECTED_OPTIONS,),
            "uncertainty": (),
        }.items():
            self.register_buffer(key, torch.empty(shape))

    def fields(self, y, c, d, t, f, a, code):
        first, base, adapt = self.spectral(y, c, d, t, f, a)
        r1, r2 = self.refined(y, c, d, t, f, code)
        keep = 0.65 * r1 + 0.35 * first
        fs = (base, adapt, r2, keep)
        return fs, observable(y, c, d, code, fs)

    def decision_values(self, x):
        return sum(policy_value(net(x)) for net in self.risk) / len(self.risk)

    def analysis(self, y, c, d, t, f, a, code):
        fs, x = self.fields(y, c, d, t, f, a, code=code)
        pred = self.decision_values(x) * self.dynamic + self.bias + self.default
        old = residual(fs, self.paths.index_select(0, pred.argmax(1)))
        first, second = self.shield(y, c, d, t, f, code)
        safe, leak = spatial_fields(first, second, old)
        terms = (old, second, first, safe, leak)
        evidence = signatures((*terms, fs[-1], c.float()))
        return terms, torch.cat([x, pred, evidence], 1)

    def forward(self, y, c, d, t, f, a):
        code = self.order(y, f)
        fs, x = self.analysis(y, c, d, t, f, a, code)
        pred = torch.stack([net(x).sigmoid() for net in self.response_est], 0)
        values = (pred * self.utility).sum(3)
        scores = (
            values.mean(0)
            - self.uncertainty * values.std(0, unbiased=False)
            + self.offset
        )
        old = residual(fs, self.combos.index_select(0, scores.argmax(1)))
        p, q, z = self.rank(y, c, d, t, f, code)
        # Direction weights index these fields in checkpoint order. The two pairs
        # each place the late estimate before the early estimate.
        signals = (old, q, p, fs[1], fs[2], c.float())
        obs = torch.cat(
            [
                x,
                z,
                pred.mean(0).flatten(1),
                signatures((*signals, d.float())),
                patches(y, signals),
            ],
            1,
        )
        return signals, obs
