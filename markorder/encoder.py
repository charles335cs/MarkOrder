# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted from DINOv3 under the agreement in LICENSES/DINOv3.md.
"""Inference path of DINOv3 ViT-B/16 for the 16 x 16 patch grid."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _rotate(x, sin, cos):
    # The class token and four storage tokens have no spatial coordinates.
    prefix, spatial = x.float().split((5, 256), dim=2)
    a, b = spatial.chunk(2, dim=-1)
    rotated = spatial * cos + torch.cat((-b, a), dim=-1) * sin
    return torch.cat((prefix, rotated), dim=2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 2304)
        self.qkv.register_buffer("bias_mask", torch.empty(2304))
        self.proj = nn.Linear(768, 768)

    def forward(self, x, angles):
        batch, n, width = x.shape
        bias = self.qkv.bias * self.qkv.bias_mask
        qkv = F.linear(x, self.qkv.weight, bias).reshape(batch, n, 3, 12, 64)
        q, k, v = (a.transpose(1, 2) for a in qkv.unbind(dim=2))
        features = F.scaled_dot_product_attention(
            _rotate(q, *angles), _rotate(k, *angles), v
        )
        return self.proj(features.transpose(1, 2).reshape(batch, n, width))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768)
        self.attn = Attention()
        self.ls1 = nn.Parameter(torch.empty(768))
        self.norm2 = nn.LayerNorm(768)
        self.mlp = nn.Sequential(nn.Linear(768, 3072), nn.GELU(), nn.Linear(3072, 768))
        self.ls2 = nn.Parameter(torch.empty(768))

    def forward(self, x, angles):
        x = x + self.attn(self.norm1(x), angles) * self.ls1
        return x + self.mlp(self.norm2(x)) * self.ls2


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.empty(1, 3, 1, 1))
        self.register_buffer("sd", torch.empty(1, 3, 1, 1))
        self.register_buffer("periods", torch.empty(16))
        self.cls_token = nn.Parameter(torch.empty(1, 1, 768))
        self.storage_tokens = nn.Parameter(torch.empty(1, 4, 768))
        self.patch_embed = nn.Conv2d(3, 768, kernel_size=16, stride=16)
        self.blocks = nn.ModuleList(Block() for _ in range(12))

    def _angles(self):
        grid = (
            torch.arange(0.5, 16, device=self.periods.device, dtype=torch.float32) / 16
        )
        points = torch.stack(torch.meshgrid(grid, grid, indexing="ij"), dim=-1)
        coords = 2.0 * points.flatten(0, 1) - 1.0
        angles = (2 * math.pi * coords[:, :, None] / self.periods).flatten(1, 2).tile(2)
        return angles.sin(), angles.cos()

    def forward(self, y):
        x = (y.float() / 255 - self.mean) / self.sd
        taps = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            patches = self.patch_embed(x).flatten(2).transpose(1, 2)
            prefix = torch.cat((self.cls_token, self.storage_tokens), dim=1)
            tokens = torch.cat((prefix.expand(len(x), -1, -1), patches), dim=1)
            angles = self._angles()
            for i, block in enumerate(self.blocks, start=1):
                tokens = block(tokens, angles)
                if i in (4, 8, 12):
                    # Preserve the half-precision feature boundary of the evaluated model.
                    taps.append(F.layer_norm(tokens[:, 5:].float(), (768,)).half())
        return torch.cat(taps, -1).reshape(len(y), 16, 16, 2304)
