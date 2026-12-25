"""Pixel detail encoder and cross-attention fusion decoder."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .operators import pool


class Evidence(NamedTuple):
    total: Tensor
    weighted: Tensor
    clipping: Tensor
    spatial: Tensor
    latent: Tensor
    amplitude: Tensor


def detail(x):
    """Build intensity, chroma and boundary features before pixel unshuffle."""
    h = x - pool(x)
    b = h - h.mean(1, keepdim=True)
    s = (x >= 128).float() * 2 - 1
    d = torch.minimum(x, 255 - x)
    at, inner, mid = d == 0, (d >= 1) & (d <= 2), (d >= 3) & (d <= 5)
    near = (1.0 - d / 9.0).relu()
    q = torch.cat(
        [
            (h / 3.5).tanh(),
            (b / 2).tanh(),
            (h / 11).clamp(-3, 3),
            1.0 / (1.0 + pool(h.abs(), 5) / 3.0),
            s * at,
            s * inner,
            s * mid,
            s * near,
            (x - 127.5) / 127.5,
            (x - pool(x, 5)).tanh(),
        ],
        1,
    )
    return (
        F.pixel_unshuffle(q, 2).contiguous(memory_format=torch.channels_last),
        s,
        d,
        near,
    )


def conv(a, b, k=3):
    return nn.Sequential(
        nn.Conv2d(a, b, k, padding=k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class ResidualBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.path = nn.Sequential(
            conv(d, d), nn.Conv2d(d, d, 3, padding=1, bias=False), nn.BatchNorm2d(d)
        )

    def forward(self, x):
        return F.silu(x + self.path(x))


class CrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.taps = nn.ModuleList(nn.Linear(768, 64) for _ in range(3))
        self.merge = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 128), nn.GELU())
        self.query = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 96))
        self.kv = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 192))
        self.join = nn.Sequential(
            nn.Linear(288, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(160, 144),
        )

    def forward(self, v, q):
        """Fuse three DINOv3 grids with pooled pixel features using four attention heads."""
        b, h, w, _ = v.shape
        u = torch.cat([f(z) for f, z in zip(self.taps, v.chunk(3, -1))], -1)
        t = self.merge(u).view(b, h * w, 128)
        patches = F.avg_pool2d(q, 8, 8).flatten(2).transpose(1, 2)

        def to_heads(s):
            return s.view(b, -1, 4, 24).transpose(1, 2)

        k, val = self.kv(patches).chunk(2, -1)
        a = F.scaled_dot_product_attention(
            to_heads(self.query(t)), to_heads(k), to_heads(val)
        )
        out = self.join(
            torch.cat([t, patches, a.transpose(1, 2).reshape(b, h * w, 96)], -1)
        )
        # The residual predictors reuse the projected patch tokens before attention.
        return out.transpose(1, 2).reshape(b, 144, h, w).float(), t.view(b, h, w, 128)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            conv(120, 64, 1), ResidualBlock(64), ResidualBlock(64)
        )
        self.fusion = CrossAttention()
        self.refine = nn.Sequential(
            ResidualBlock(64),
            conv(64, 64, 1),
            nn.Conv2d(64, 48, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def forward(self, y, v, *, return_context=False):
        """Return C and the dense evidence maps H at the original resolution."""
        x = y.float()
        inp, s, d, near = detail(x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=y.is_cuda):
            local = self.image(inp)
            tokens, context = self.fusion(v if y.is_cuda else v.float(), local)
            scale, bias, coef = tokens.split([64, 64, 16], 1)

            def resize(z, k):
                return F.interpolate(
                    z, scale_factor=k, mode="bilinear", align_corners=False
                )

            h = local * (1.0 + resize(0.65 * scale.tanh(), 8)) + resize(
                0.5 * bias.tanh(), 8
            )
            out = self.refine(h).float()
        r, w, edge, latent = out.chunk(4, 1)
        aw, mag, ga, gb, _ = resize(coef.tanh(), 16).split((3, 3, 3, 3, 4), 1)
        total = r * 4.0 * (1.0 + 0.30 * mag)
        amplitude = (F.softplus(w) + 0.03) * torch.exp(0.46 * aw)
        z = s * (
            (d == 0).float()
            - 0.35 * ((d > 0) & (d <= 2))
            - 0.20 * (d == 3)
            - 0.05 * ((d == 4) | (d == 5))
        )
        bounded = z * amplitude.clamp(0.01, 4.0)
        e = s * near * edge.tanh()
        base = z * (0.35 + 1.15 * amplitude.clamp(0.01, 3.0))
        conditioned = (
            base * (1.0 + 0.32 * ga)
            + pool(base * (1.0 + 0.32 * gb))
            + 0.6 * e
            + 0.45 * pool(e)
        )
        evidence = Evidence(total, bounded, z, conditioned, latent * 2.0, amplitude)
        return (evidence, context) if return_context else evidence
