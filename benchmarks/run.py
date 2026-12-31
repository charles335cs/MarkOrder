"""Run the two-embedding experiment with user-supplied watermark codecs."""

import argparse
import csv
import hashlib
import importlib
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from markorder import load_order_model
from markorder.decision import _missing_reference

from .evaluate import evaluate, write_tables
from .protocol import DATASETS, METHODS, ORDERS, PAYLOADS, ROOT, manifest, messages

# Reset embedding RNGs at the source runs' boundaries. Message indexing
# continues across boundaries, including DIV2K image 0801.
BLOCKS = {"coco": (512, 512, 1024), "div2k": (800, 100)}


def cover(root, row):
    with Image.open(root / row["file"]) as image:
        rgb = ImageOps.fit(
            image.convert("RGB"), (256, 256), method=Image.Resampling.LANCZOS
        )
    pixels = np.asarray(rgb)
    digest = hashlib.sha256(pixels.transpose(2, 0, 1).tobytes()).hexdigest()
    if digest != row["sha256_rgb_chw_256"]:
        raise ValueError(f"Preprocessed pixels differ for {row['file']}")
    return pixels


def embedding_seeds():
    with (ROOT / "embedding_seeds.csv").open(encoding="utf-8", newline="") as f:
        return {
            (r["input"], m): int(r[m])
            for r in csv.DictReader(f)
            for m in METHODS
            if r[m]
        }


def embed(codecs, method, images, bits, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    size = 32 if method == "SSL" else 16
    result = np.empty_like(images)
    for i in range(0, len(images), size):
        s = slice(i, i + size)
        out = np.asarray(codecs.encode(method, images[s].copy(), bits[s].copy()))
        if out.dtype != np.uint8 or out.shape != images[s].shape:
            raise ValueError(
                f"{method} must return a uint8 RGB batch of the input shape"
            )
        result[s] = out
    return result


def _bit_batch(method, values, size):
    bits = np.asarray(values)
    expected = (size, PAYLOADS[method][0])
    if bits.shape != expected or not np.all((bits == 0) | (bits == 1)):
        raise ValueError(f"{method} requires binary messages of shape {expected}")
    return bits


def _reconstruct(model, batch):
    """Keep the model's numerical settings separate from the external codecs."""
    mm, conv = torch.backends.cuda.matmul, torch.backends.cudnn
    saved = mm.allow_tf32, conv.allow_tf32, conv.benchmark
    try:
        mm.allow_tf32 = conv.allow_tf32 = conv.benchmark = False
        return torch.cat([model.reconstruct(x) for x in batch.split(1)])
    finally:
        mm.allow_tf32, conv.allow_tf32, conv.benchmark = saved


def measure(model, codecs, images, order, references=None):
    """Decode missing references from each method's own doubly watermarked input."""
    counts = np.empty((2, len(images)), dtype=np.int16)
    for i in range(0, len(images), 64):
        s = slice(i, i + 64)
        batch = torch.from_numpy(images[s]).permute(0, 3, 1, 2).contiguous()
        batch = batch.to(model.profile.device)
        mid = _reconstruct(model, batch)
        rgb = mid.permute(0, 2, 3, 1).cpu().numpy()
        for j, method in enumerate(order):
            supplied = references.get(method) if references is not None else None
            if _missing_reference(supplied):
                ref = codecs.decode(method, images[s].copy())
                target = _bit_batch(method, ref, len(rgb)).copy()
            else:
                target = _bit_batch(method, supplied[s], len(rgb))
            decoded = _bit_batch(method, codecs.decode(method, rgb.copy()), len(rgb))
            counts[j, s] = np.count_nonzero(decoded == target, axis=1)
    return counts


def run(model, codecs, dataset, images, output, *, reference="embedded"):
    if reference not in ("embedded", "coexisting"):
        raise ValueError("Expected embedded or coexisting reference messages")
    rows = manifest(dataset)
    seeds = embedding_seeds()
    bits = {m: messages(m, len(rows)) for m in METHODS}
    counts = np.empty((len(ORDERS), 2, len(rows)), dtype=np.int16)
    start = 0
    for size in BLOCKS[dataset]:
        block = slice(start, start + size)
        originals = np.stack([cover(images, row) for row in rows[block]])
        payloads = {m: bits[m][block] for m in METHODS}
        refs = payloads if reference == "embedded" else None
        for a in METHODS:
            first = embed(codecs, a, originals, payloads[a], seeds["cover", a])
            for b in METHODS:
                if a == b:
                    continue
                both = embed(codecs, b, first, payloads[b], seeds[a, b])
                k = ORDERS.index((a, b))
                counts[k, :, block] = measure(model, codecs, both, (a, b), refs)
            print(
                f"{dataset} images {start + 1}-{start + size}, first method {a}",
                flush=True,
            )
        start += size
    if start != len(rows):
        raise ValueError("Run boundaries do not cover the manifest")
    archive = output / "counts.npz"
    np.savez_compressed(
        archive,
        ids=[r["id"] for r in rows],
        orders=ORDERS,
        matches=counts,
        reference=reference,
    )
    write_tables(evaluate(dataset, archive), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument(
        "--images", type=Path, required=True, help="Root of the dataset"
    )
    parser.add_argument(
        "--adapters", required=True, help="Importable module with encode and decode"
    )
    parser.add_argument(
        "--reference",
        choices=("embedded", "coexisting"),
        default="embedded",
        help="Compare against the embedded messages (default) or decode references from the doubly watermarked images.",
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output", type=Path, required=True, help="Root for new results"
    )
    args = parser.parse_args()
    output = args.output / args.dataset
    if output.exists():
        parser.error(f"Choose a new output location, {output} already exists")
    codecs = importlib.import_module(args.adapters)
    if not all(callable(getattr(codecs, name, None)) for name in ("encode", "decode")):
        parser.error("The adapter module must provide encode and decode")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = load_order_model(args.weights, device=args.device)
    output.mkdir(parents=True)
    run(model, codecs, args.dataset, args.images, output, reference=args.reference)


if __name__ == "__main__":
    main()
