"""Color, neighborhood, phase and spectrum statistics for the calibration branch."""

import torch
from torch.nn import functional as F

from .operators import patchavg, pool


def color_cycle(y):
    # Integer RGB <-> YUV round trip with saturation, no external library dependency.
    r, g, b = y.to(torch.int32).chunk(3, 1)

    def shr(x):
        return (x + 8192) >> 14

    l = shr(4899 * r + 9617 * g + 1868 * b)
    u = shr(8061 * (b - l)).clamp(-128, 127)
    v = shr(14369 * (r - l)).clamp(-128, 127)
    return torch.cat(
        (l + shr(18678 * v), l + shr(-6472 * u - 9519 * v), l + shr(33292 * u)), 1
    ).clamp(0, 255)


def code_stats(x):
    # Correlations of co-located and neighboring highpass/color channels.
    _, d, h, w = x.shape
    q = x.flatten(2)
    v = []
    for dy, dx in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        a = q if dx + dy == 0 else x.roll((dy, dx), (2, 3)).flatten(2)
        z = (q @ a.transpose(1, 2)) / (h * w)
        if not dx + dy:
            i, j = torch.triu_indices(d, d, device=x.device)
            z = z[:, i, j]
        v.append(z.flatten(1))
    return torch.cat(v, 1)


def phase(z, n):
    s = z.reshape(len(z), z.shape[1], z.shape[2] // n, n, z.shape[3] // n, n).mean(
        (2, 4)
    )
    return (s - s.mean((2, 3), keepdim=True)).flatten(1)


def spectrum(x):
    z = torch.fft.fft2(x, norm="ortho").abs()
    z = torch.log(z + 0.15)
    a = F.avg_pool2d(z, 16)
    peak = F.max_pool2d(z, 32) - F.avg_pool2d(z, 32)
    return torch.cat([a.flatten(1), peak.flatten(1)], 1)


def analyze(y, c, extras):
    """Compute the 6,204 statistics and the normalized bank of 159 maps."""
    x = y.float()
    hp = x - pool(x)
    chrom = hp - hp.mean(1, keepdim=True)
    cyc = (color_cycle(y).float() - x).clamp(-2, 2)
    ed = torch.minimum(x, 255 - x)
    sign = (x >= 128).float() * 2 - 1
    clip = sign * (ed == 0)
    near = sign * (1 - ed / 5).clamp_min(0)
    a = (hp / 3).tanh()
    b = (chrom / 1.6).tanh()
    u = (c / 3).tanh()
    o2 = x - patchavg(x, 2)
    o4 = x - patchavg(x, 4)
    hp4 = patchavg(x, 2) - patchavg(x, 4)
    t = (hp4 / 4).tanh()
    z = torch.cat([a, b, u, cyc, (o2 / 4).tanh(), t], 1)
    # Quantization, joint pixel statistics, modulation by the pixel lattice.
    cols = [
        code_stats(z),
        code_stats(torch.cat([z.abs(), clip.abs(), near.abs()], 1)),
        phase(torch.cat([a, b, u, t], 1), 8),
        phase(torch.cat([a.abs(), b.abs(), u.abs(), cyc.abs()], 1), 4),
        spectrum(torch.cat([u, b], 1)),
    ]
    smooth = 1 / (1 + pool(hp.abs(), 5) / 3.0)
    soft = (x - 127.5) / 127.5
    par = x.remainder(2) * 2 - 1
    e = torch.cat([sign * (ed == v) for v in range(6)], 1)
    low = torch.cat(
        [clip, near, e, par, cyc, torch.sign(c), u, u * sign, b, t, smooth, a], 1
    )
    cols += [
        low.mean((2, 3)),
        low.abs().mean((2, 3)),
        (low.square().mean((2, 3)) + 1e-6).sqrt(),
    ]
    f = torch.cat(cols, 1)
    # Each scalar map may contribute to every output channel.
    bank = [
        a,
        b,
        u,
        cyc,
        clip,
        near,
        par,
        sign,
        soft,
        (o2 / 4).tanh(),
        (o4 / 5).tanh(),
        t,
        (hp / 12).clamp(-2, 2),
        c.clamp(-16, 16),
        hp.clamp(-1, 1),
        chrom.clamp(-1, 1),
        a * smooth,
        b * smooth,
        u * smooth,
        c - patchavg(c, 2),
        patchavg(c, 2),
        patchavg(c, 4),
        patchavg(c, 8),
        pool(c),
        a - pool(a),
        b - pool(b),
        a * cyc.abs(),
        b * cyc.abs(),
        u * cyc.abs(),
        a * near.abs(),
        u * near.abs(),
        sign * (ed == 1),
        sign * (ed == 2),
        sign * ((ed >= 3) & (ed < 6)),
        pool(clip),
        pool(near),
        pool(clip, 5),
        pool(clip, 9),
        pool(cyc),
        cyc - patchavg(cyc, 4),
        u * par,
        (c / 1.2).tanh(),
        (c - pool(c)).clamp(-3, 3),
        pool(a, 5),
        pool(b, 5),
    ]
    bank.extend(extras)
    mat = torch.cat(bank, 1).flatten(2)
    mat = mat * mat.square().mean(2, keepdim=True).clamp_min(0.0004).rsqrt()
    return f, mat


def bank(y, features):
    c, w, _, h, latent, amp = features
    return analyze(
        y,
        c,
        [
            h,
            w,
            latent,
            pool(w),
            pool(h),
            c * amp.clamp(0, 3),
            w - pool(w),
            c / (0.5 + amp),
        ],
    )
