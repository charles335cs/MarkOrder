"""Score ordered residuals against reference images."""

import numpy as np
import torch

from .images import manifest, read_rgb


def margins(predicted, truth):
    """Mean cosine similarity in the recorded order minus the swapped order."""
    p, t = predicted.flatten(2).float(), truth.flatten(2).float()
    p2 = p.square().mean(2).clamp_min(1e-12)
    t2 = t.square().mean(2).clamp_min(1e-12)
    ordered = (p * t).mean(2) / (p2 * t2).sqrt()
    swapped = (p * t.flip(1)).mean(2) / (p2 * t2.flip(1)).sqrt()
    return (ordered - swapped).mean(1)


def read_example(path, image, original, intermediate):
    with np.load(path, allow_pickle=False) as arrays:
        pair = np.stack([arrays["first"], arrays["second"]])
    if pair.shape != (2, 256, 256, 3) or not np.isfinite(pair).all():
        raise ValueError(f"Invalid residual pair in {path}.")
    prediction = torch.from_numpy(pair).permute(0, 3, 1, 2).contiguous()
    y, x, m = (read_rgb(p).float() for p in (image, original, intermediate))
    return prediction, torch.stack([m - x, y - m])


def evaluate(manifest_path, predictions, device=None):
    """Print each assignment margin and the overall order accuracy."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    records = manifest(manifest_path, scoring=True)
    scores = []
    # Match the benchmark's reduction shape. Only scoring is batched.
    for start in range(0, len(records), 32):
        batch = records[start : start + 32]
        pairs = [
            read_example(predictions / key / "residuals.npz", *paths)
            for key, *paths in batch
        ]
        predicted, truth = (torch.stack(column).to(device) for column in zip(*pairs))
        values = margins(predicted, truth).tolist()
        for (key, *_), value in zip(batch, values):
            credit = 1 if value > 0 else 0.5 if value == 0 else 0
            scores.append(credit)
            print(f"{key:<24}  margin {value:+.8f}   credit {credit}")
    print(f"Order accuracy {sum(scores) / len(scores):.2%} on {len(scores)} examples")
