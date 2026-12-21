"""Spatial averages and per-image projection used by both inference branches."""

import torch.nn.functional as F


def pool(a, k=3):
    return F.avg_pool2d(a, k, 1, k // 2, count_include_pad=False)


def dot(a, b):
    return (a * b).mean((1, 2, 3), keepdim=True)


def rms(a):
    return dot(a, a).clamp_min(1.0e-9).sqrt()


def unit(a):
    return a / rms(a)


def proj(c, a):
    return a - c * dot(a, c) / dot(c, c).clamp_min(1.0e-8)


def patchavg(x, k):
    return F.interpolate(F.avg_pool2d(x, k), scale_factor=k, mode="nearest")
