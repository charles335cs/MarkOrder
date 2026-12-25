"""Estimate early and late RGB residuals with and without order conditioning.

Identity layers preserve the frozen checkpoint's sequential layer indices.
"""

import torch
from torch import nn
from torch.nn import functional as F

from ..decoder import ResidualBlock, conv
from ..operators import pool


class ContrastGate(nn.Module):
    """Modulate local filter responses with within-image means and standard deviations."""

    def __init__(self, c):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(2 * c, c), nn.SiLU(), nn.Linear(c, 2 * c))

    def forward(self, z):
        h = z.float()
        mu = h.mean((2, 3))
        sd = (h.square().mean((2, 3)) - mu.square()).clamp_min(0.0001).sqrt()
        a, b = self.head(torch.cat([mu, sd], 1))[:, :, None, None].chunk(2, 1)
        return z * (1.0 + 0.5 * a.tanh()) + 0.35 * b.tanh()


class GeneralHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(120, 64, 1), ResidualBlock(64), ContrastGate(64))
        self.down = nn.Sequential(
            nn.PixelUnshuffle(2), conv(256, 96, 1), ResidualBlock(96)
        )
        self.down2 = nn.Sequential(
            nn.PixelUnshuffle(2), conv(384, 128, 1), ResidualBlock(128)
        )
        self.cond = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128)
        )
        self.body = nn.Sequential(
            ContrastGate(128),
            ResidualBlock(128),
            ResidualBlock(128),
            conv(128, 384, 1),
            nn.PixelShuffle(2),
        )
        self.up = nn.Sequential(
            conv(192, 96, 1),
            ResidualBlock(96),
            ContrastGate(96),
            conv(96, 256, 1),
            nn.PixelShuffle(2),
        )
        self.mix = nn.Sequential(
            conv(128, 64, 1),
            ResidualBlock(64),
            ResidualBlock(64),
            nn.Conv2d(64, 24, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def forward(
        self,
        y,
        c,
        d,
        t,
    ):
        x = y.float()
        hp = x - pool(x)
        band = x - pool(x, 7)
        chrom = hp - hp.mean(1, keepdim=True)
        magnitude = pool(hp.abs(), 5)
        clip = torch.sign(x - 127.5) * (1.0 - torch.minimum(x, 255.0 - x) / 7.0).relu()
        features = torch.cat(
            [
                (x - 127.5) / 128.0,
                (hp / 3.5).tanh(),
                (hp / 10.0).clamp(-4, 4),
                (chrom / 2.5).tanh(),
                (band / 6.0).tanh(),
                clip,
                hp / (magnitude + 2.0),
                4.0 / (magnitude + 4.0),
                c.float().clamp(-10, 10) / 2.0,
                d.float().clamp(-6, 6) / 3.0,
            ],
            1,
        )
        detail = F.pixel_unshuffle(features, 2).contiguous(
            memory_format=torch.channels_last
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=y.is_cuda):
            short = self.stem(detail)
            mid = self.down(short)
            z = self.down2(mid)
            hint = self.cond(t.float()).permute(0, 3, 1, 2)
            h = self.body(z + F.interpolate(hint, scale_factor=2, mode="nearest"))
            h = self.up(torch.cat([mid, h], 1))
            residual = self.mix(torch.cat([short, h], 1)).float()
        # Both estimates are unconstrained. A skip path carries the DINO total.
        p1, p2 = residual.chunk(2, 1)
        return 0.5 * c.float() + 2.5 * p1, 0.5 * c.float() + 2.5 * p2


class ContextRefinement(nn.Module):
    """Broaden the context of the 1/8 features with pooled attention over patches."""

    def __init__(self):
        super().__init__()
        self.pre = nn.LayerNorm(128)
        self.qkv = nn.Linear(128, 384)
        self.output = nn.Linear(128, 128)
        self.texture = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
        )
        self.gate = nn.Sequential(
            nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128), nn.Sigmoid()
        )
        self.mag = nn.Parameter(torch.full((1, 128, 1, 1), 0.025))

    def forward(self, x):
        B, _, H, W = x.shape
        s = F.avg_pool2d(x, 2, 2).flatten(2).transpose(1, 2)
        qkv = self.qkv(self.pre(s)).view(B, -1, 3, 4, 32).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(*qkv.unbind(0))
        a = self.output(a.transpose(1, 2).reshape(B, -1, 128))
        g = self.gate(s.mean(1))[:, :, None, None]
        z = F.interpolate(
            a.transpose(1, 2).reshape(B, 128, H // 2, W // 2),
            scale_factor=2,
            mode="nearest",
        )
        return x + self.mag.to(x.dtype) * (z + g * self.texture(x))


class PairedHead(nn.Module):
    """All inputs are computed from the observed image. Return r1, r2 in pixel units."""

    def __init__(self, conditioned=True):
        super().__init__()
        self.refinement = ContextRefinement()
        self.register_buffer("mu", torch.zeros(6204))
        self.register_buffer("sd", torch.ones(6204))
        self.context = nn.Sequential(
            nn.Identity(),
            nn.Linear(6204, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(256, 2 * (64 + 96 + 128 + 64) + 6),
        )
        self.tokens = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 128)
        )
        self.positions = nn.Parameter(0.01 * torch.randn(1, 128, 16, 16))
        self.start = nn.Sequential(conv(96, 64, 1), ResidualBlock(64))
        self.d1 = nn.Sequential(
            nn.PixelUnshuffle(2), conv(256, 96, 1), ResidualBlock(96)
        )
        self.d2 = nn.Sequential(
            nn.PixelUnshuffle(2), conv(384, 128, 1), ResidualBlock(128)
        )
        self.deep = nn.Sequential(
            ResidualBlock(128),
            ResidualBlock(128),
            conv(128, 384, 1),
            nn.PixelShuffle(2),
        )
        self.up = nn.Sequential(
            conv(192, 96, 1), ResidualBlock(96), conv(96, 256, 1), nn.PixelShuffle(2)
        )
        self.mix = nn.Sequential(conv(128, 64, 1), ResidualBlock(64))
        self.final = nn.Sequential(
            ResidualBlock(64), nn.Conv2d(64, 24, 3, padding=1), nn.PixelShuffle(2)
        )
        self.condition = None
        if conditioned:
            self.condition = nn.Sequential(
                nn.LayerNorm(96),
                nn.Linear(96, 192),
                nn.SiLU(),
                nn.Linear(192, 2 * (64 + 96 + 128 + 64) + 6),
            )

    def forward(self, y, c, d, t, f, order=None):
        # Inputs c and d summarize the frozen model's total and direction cues.
        x = y.float()
        hp = x - pool(x)
        chroma = hp - hp.mean(1, keepdim=True)
        coarse = x - pool(x, 7)
        near = (1.0 - torch.minimum(x, 255.0 - x) / 6.0).relu() * torch.sign(x - 127.5)
        inp = torch.cat(
            (
                (x - 127.5) / 128.0,
                (hp / 3.5).tanh(),
                (chroma / 2.0).tanh(),
                (hp / 12.0).clamp(-4, 4),
                (coarse / 4.0).tanh(),
                near,
                c.float() / 2.0,
                d.float().clamp(-8, 8) / 2.0,
            ),
            1,
        )
        inp = F.pixel_unshuffle(inp, 2).contiguous(memory_format=torch.channels_last)
        context = ((f - self.mu) / self.sd).clamp(-5.0, 5.0)
        pos = self.positions
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=y.is_cuda):
            embedding = self.context(context)
            if self.condition is not None:
                embedding = embedding + self.condition(order)
            mod = embedding.split([128, 192, 256, 128, 6], 1)

            def film(h, ab):
                scale, bias = ab[:, :, None, None].chunk(2, 1)
                return h * (1.0 + 0.45 * scale) + 0.45 * bias

            shallow = film(self.start(inp), mod[0])
            mid = film(self.d1(shallow), mod[1])
            low = self.d2(mid)
            v = self.tokens(t.float()).permute(0, 3, 1, 2)
            v = v + pos.to(v.dtype)
            low = film(low + F.interpolate(v, scale_factor=2, mode="nearest"), mod[2])
            low = self.refinement(low)
            z = self.up(torch.cat([mid, self.deep(low)], 1))
            z = film(self.mix(torch.cat([shallow, z], 1)), mod[3])
            out = self.final(z).float()
        # Common initial estimate C/2 with independent, unconstrained signed corrections.
        r1, r2 = (out * 3.0 + mod[4][:, :, None, None].float()).chunk(2, 1)
        prior = 0.5 * c.float()
        return prior + r1, prior + r2


class OrderFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(6204))
        self.register_buffer("sd", torch.ones(6204))
        self.stem = nn.Sequential(conv(240, 64, 1), ResidualBlock(64), conv(64, 64))
        self.mid = nn.Sequential(
            nn.PixelUnshuffle(2), conv(256, 96, 1), ResidualBlock(96), ResidualBlock(96)
        )
        self.large = nn.Sequential(
            nn.PixelUnshuffle(2),
            conv(384, 128, 1),
            ResidualBlock(128),
            ResidualBlock(128),
        )
        self.stats = nn.Sequential(
            nn.Identity(),
            nn.Linear(6204, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(192, 96),
        )
        self.merge = nn.Sequential(
            nn.BatchNorm1d(576),
            nn.Linear(576, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(256, 160),
        )
        self.combine = nn.Sequential(
            nn.Linear(256, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 96)
        )

    def forward(self, y, f):
        x = y.float()
        hp = x - pool(x)
        diff = x - pool(x, 5)
        col = hp - hp.mean(1, keepdim=True)
        near = (1.0 - torch.minimum(x, 255.0 - x) / 6.0).relu() * torch.sign(x - 127.5)
        local = torch.cat(
            [
                (hp / 2.0).tanh(),
                (diff / 7.0).tanh(),
                (col / 2.0).tanh(),
                near,
                (hp / (2.0 + pool(hp.abs(), 5))).clamp(-4.0, 4.0),
            ],
            1,
        )
        local = F.pixel_unshuffle(local, 4).contiguous(
            memory_format=torch.channels_last
        )

        def describe(v):
            v = v.float()
            return torch.cat(
                [v.mean((2, 3)), (v.square().mean((2, 3)) + 0.001).sqrt()], 1
            )

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=y.is_cuda):
            p = self.stem(local)
            q = self.mid(p)
            r = self.large(q)
            a = self.merge(torch.cat([describe(v) for v in (p, q, r)], 1))
            b = self.stats(((f - self.mu) / self.sd).clamp(-5, 5))
            z = self.combine(torch.cat([a, b], 1))
        embed = F.normalize(z.float(), dim=1)
        return embed


class RankEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.evidence = OrderFeatures()
        self.predictor = PairedHead()

    def forward(self, y, c, d, t, f, code):
        learned = self.evidence(y, f)
        # Both order embeddings come from the same image and its statistics.
        z = 0.35 * code + 0.65 * learned
        p, q = self.predictor(y, c, d, t, f, z)
        return p, q, learned
