"""Local evidence and frequency-specific projection."""

import torch

from .operators import dot, patchavg, pool, proj, rms, unit


def remove_common(c, d):
    smooth = pool(c)
    t = proj(c, smooth)
    x = proj(c, d)
    return x - t * dot(x, t) / (dot(t, t) + 0.25 * dot(smooth, smooth)).clamp_min(1e-7)


def residual_bands(c, d):
    d = remove_common(c, d)
    lp, lf = patchavg(c, 2), patchavg(d, 2)
    out = 0.0

    def mean(v):
        return v.mean((2, 3), keepdim=True)

    for base, z, r in ((c - lp, d - lf, 0.8660254), (lp, lf, 0.5)):
        w = mean(base * z) / mean(base * base).clamp_min(1.0e-7)
        z = z - base * w
        amp = (mean(base * base).clamp_min(1.0e-7).sqrt() / (r * rms(c))).clamp(
            0.22, 4.0
        )
        out = out + z * amp.sqrt()
    return proj(c, out)


def local_contrast(y, parts, theta, coef):
    """Remove common responses, then correct for shared structure and saturation."""
    c, w, z, h, _, amp = parts
    x = y.float()
    a, b, u, v, f = theta.unbind()
    evidence = a * z + b * w + pool(u * z + v * w) + f * h

    def field(m):
        return unit(proj(c, residual_bands(c, m)))

    d = field(evidence)
    mag = torch.minimum(x, 255.0 - x)
    near = (1.0 - mag / 10.0).relu()

    def avg(x):
        return x.mean((2, 3), keepdim=True)

    def residual(m):
        r = m - c * avg(c * m) / avg(c * c).clamp_min(1.0e-8)
        return -r * avg(d * r) / avg(r * r).clamp_min(1.0e-8)

    # De-emphasize flat saturated surroundings. Remove changes shared between the two slots.
    local, pixel, amplitude, mask, patch, band = coef.unbind()
    centered = (
        d
        + local * residual(c * pool(near, 5))
        + pixel * residual(c * near)
        + amplitude * residual(c * amp)
    )
    other = field(evidence / (0.5 + pool((mag == 0).float())))
    regional = (
        c * patchavg(c * d, 8) / (patchavg(c * c, 8) + 0.14 * avg(c * c) + 1.0e-6)
    )
    centered = (
        centered
        + mask * (other - d)
        - patch * regional
        + band * residual(patchavg(c, 8) - patchavg(c, 16))
    )
    return unit(proj(c, centered))
