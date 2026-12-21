"""Load exact RGB samples and render the estimated fields for inspection."""

import csv
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


def read_rgb(path):
    """Return one [3, 256, 256] RGB image. Never resize or convert inputs."""
    with Image.open(path) as img:
        if img.size != (256, 256) or img.mode != "RGB":
            raise ValueError(
                f"{path} must be 256 x 256 RGB. Got {img.size} {img.mode}."
            )
        if getattr(img, "n_frames", 1) != 1:
            raise ValueError(f"Expected a single image at {path}.")
        return torch.from_numpy(np.array(img, dtype=np.uint8, copy=True)).permute(
            2, 0, 1
        )


def manifest(path, *, scoring=False):
    """Read only id and image at inference. Paths are relative to the CSV."""
    path = Path(path)
    records = []
    ids = set()
    fields = ["image"]
    if scoring:
        fields.extend(["original", "intermediate"])
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row.get("id", "")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", key) or key.endswith(
                "."
            ):
                raise ValueError(f"Invalid example id {key!r}.")
            if key.casefold() in ids:
                raise ValueError(f"Duplicate example id {key!r}.")
            ids.add(key.casefold())
            if not all(row.get(k) for k in fields):
                raise ValueError(f"Expected columns id, {', '.join(fields)} in {path}.")
            records.append((key, *(path.parent / row[k] for k in fields)))
    if not records:
        raise ValueError(f"No image records in {path}.")
    return records


def render(pair):
    """Plot residual magnitude with the same intensity limits for both slots."""
    values = F.avg_pool2d(
        pair.abs().mean(1, keepdim=True), 3, 1, 1, count_include_pad=False
    )
    values = values.sqrt().squeeze(1).numpy()
    low, high = np.quantile(values, [0.012, 0.99])
    values = np.clip((values - low) / max(high - low, 1e-8), 0, 1)
    colors = np.array(
        [
            [23, 24, 58],
            [73, 37, 83],
            [166, 68, 72],
            [236, 118, 64],
            [255, 198, 109],
            [255, 244, 196],
        ]
    )
    stops = np.linspace(0, 1, len(colors))
    rgb = np.stack([np.interp(values, stops, ch) for ch in colors.T], axis=-1)
    return np.rint(rgb).astype(np.uint8)


def save_pair(pair, folder):
    """Save the signed RGB arrays and separate, display-only heatmaps."""
    pair = pair.detach().cpu().float().contiguous()
    if pair.shape != (2, 3, 256, 256) or not torch.isfinite(pair).all():
        raise ValueError("Expected two finite RGB residual estimates.")
    data = pair.permute(0, 2, 3, 1).contiguous().numpy()
    with (folder / "residuals.npz").open("xb") as stream:
        np.savez(stream, first=data[0], second=data[1])
    for slot, pixels in zip(("first", "second"), render(pair)):
        Image.fromarray(pixels).save(folder / (slot + ".png"))
