"""Select one residual combination before subtracting anything from the input."""

import torch
from torch import nn
from torch.nn import functional as F

from ..operators import pool
from .proposals import residual

K = 8


def split_signals(fields):
    old, early, late, total = fields
    early = early.half().float()
    late = late.half().float()
    # Separate correlated early content in low and high bands over 16 x 16 windows.
    y = 0.56 * old + 0.44 * late
    low = pool(torch.cat([y, early], 1), 5)
    lo, pe = low.chunk(2, 1)
    hi, ph = y - lo, early - pe
    corr = (
        F.avg_pool2d(torch.cat([lo * pe, pe.square(), hi * ph, ph.square()], 1), 16, 16)
        .reshape(len(old), 4, 3, 16, 16)
        .mean(2)
    )
    num, den, numh, denh = corr.chunk(4, 1)
    a = (num / (den + 0.18)).clamp(-0.2, 0.92)
    b = (numh / (denh + 0.18)).clamp(-0.2, 0.92)
    u, v = F.interpolate(
        torch.cat([a, b], 1), size=y.shape[-2:], mode="bilinear", align_corners=False
    ).chunk(2, 1)
    extra_low = lo - pe * u
    extra_high = hi - ph * v
    return old, early, late, total, extra_low + extra_high, extra_high


WIDTH = 1281
OUTPUTS = 15


class ResponseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(WIDTH))
        self.register_buffer("sd", torch.ones(WIDTH))
        self.shared = nn.Sequential(
            nn.Identity(),
            nn.Linear(WIDTH, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(192, 112),
            nn.LayerNorm(112),
            nn.SiLU(),
        )
        self.detail = nn.Sequential(nn.Linear(216, 72), nn.LayerNorm(72), nn.SiLU())
        self.read = nn.Sequential(
            nn.Identity(), nn.Linear(184, 128), nn.SiLU(), nn.Linear(128, K * OUTPUTS)
        )

    def forward(self, x):
        v = ((x - self.mu) / self.sd).clamp(-5.0, 5.0)
        code = self.shared(v)
        local = self.detail(v[:, -216:])
        return self.read(torch.cat([code, local], 1)).reshape(-1, K, OUTPUTS)


def decode_scores(out):
    p = out[..., :3].softmax(-1)
    q = out[..., 3:8].sigmoid()
    return torch.cat(
        [
            p[..., :2],
            q[..., :4],
            out[..., 8:9].tanh(),
            q[..., 4:5],
            out[..., 9:].tanh(),
        ],
        -1,
    )


# Output vector [strict,tie,first,second,injury,margin,overlap,alignment,
#                coverage,d_acc,d_tie,d_first,d_second,d_injury]
def contrasts(pred):
    # Compare each option with the unmodified corrected residual in slot zero.
    z = pred - pred[:, :, :1]
    win = 0.55 * z[..., 0] + 0.45 * z[..., 9]
    tie = 0.55 * z[..., 1] + 0.45 * z[..., 10]
    first = 0.55 * z[..., 2] + 0.45 * z[..., 11]
    second = 0.55 * z[..., 3] + 0.45 * z[..., 12]
    harm = 0.55 * z[..., 4] + 0.45 * z[..., 13]
    select = first - 0.62 * harm
    return torch.stack(
        [win, -tie, select, -second, z[..., 5], -z[..., 6], z[..., 7], z[..., 8]], -1
    )


def choose(pred, weight, threshold, uncertainty, exposure):
    # All coefficients and safety thresholds are shared across the entire dataset.
    diff = contrasts(pred)
    score = (diff * weight).sum(-1)
    criterion = score.mean(0) - uncertainty * score.std(0, unbiased=False)
    criterion = criterion - exposure
    value, which = criterion.max(-1)
    return torch.where(value > threshold, which, 0), value


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.selectors = nn.ModuleList([ResponseNet() for _ in range(6)])
        for key, shape in {
            "effects": (8,),
            "guard": (),
            "discount": (),
            "effort": (K,),
            "gain_weights": (K, 6),
        }.items():
            self.register_buffer(key, torch.empty(shape))

    def forward(self, fields, x):
        pred = torch.stack([decode_scores(net(x)) for net in self.selectors])
        action, _ = choose(pred, self.effects, self.guard, self.discount, self.effort)
        return residual(
            split_signals(fields), self.gain_weights.index_select(0, action)
        )
