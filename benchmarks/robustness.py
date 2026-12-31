"""Evaluate MarkOrder on COCO with one transformation between or after embeddings."""

import argparse
import importlib
import json
import math
from pathlib import Path

import numpy as np

from markorder import load_order_model
from markorder.weights import ORDER

from .evaluate import score_margins, score_tables, write_tables
from .protocol import DATASETS, METHODS, ORDERS, manifest, messages
from .run import BLOCKS, cover, embed, embedding_seeds, measure

TRANSFORMS = {
    **{f"jpeg{q}": ("jpeg", q) for q in (90, 70, 50)},
    **{f"resize{s}": ("resize", s / 100) for s in (90, 75, 50)},
    **{f"crop{r}": ("crop", r / 100) for r in (90, 80, 70)},
}


def transform(rgb, condition):
    """Apply one transformation to a 256 x 256 uint8 RGB image."""
    import cv2

    if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a 256 x 256 uint8 RGB image")
    kind, value = TRANSFORMS[condition]
    if kind == "jpeg":
        params = [
            cv2.IMWRITE_JPEG_QUALITY,
            value,
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420,
        ]
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), params)
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if kind == "resize":
        side = round(256 * value)
        small = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_CUBIC)
    else:
        # Convert the retained area fraction to a side length.
        side = round(256 * math.sqrt(value))
        offset = (256 - side) // 2
        small = rgb[offset : offset + side, offset : offset + side]
    return cv2.resize(small, (256, 256), interpolation=cv2.INTER_CUBIC)


def cases(setting, conditions):
    stages = ("between", "after") if setting == "both" else (setting,)
    return [("control", "clean")] + [
        (stage, condition) for stage in stages for condition in conditions
    ]


def inputs(first, encode_second, plan):
    """Apply each transformation independently and share one clean control."""
    both = encode_second(first)
    yield both
    for stage, condition in plan[1:]:
        source = first if stage == "between" else both
        changed = np.stack([transform(rgb, condition) for rgb in source])
        yield encode_second(changed) if stage == "between" else changed


def direction_counts(model, codecs, first, order, payload, seed, plan):
    b = order[1]

    def second(batch):
        return embed(codecs, b, batch, payload[b], seed)

    return np.stack(
        [
            measure(model, codecs, rgb, order, payload)
            for rgb in inputs(first, second, plan)
        ]
    )


def run(model, codecs, args):
    rows = manifest("coco")[: args.limit]
    methods = [m for m in METHODS if m in args.methods]
    orders = [(a, b) for a, b in ORDERS if a in methods and b in methods]
    plan = cases(args.setting, args.conditions)
    config = {
        "dataset": "coco",
        "ids": [row["id"] for row in rows],
        "orders": orders,
        "cases": plan,
        "reference": "embedded",
        "checkpoint": ORDER.checksum,
        "adapters": args.adapters,
        "device": str(model.profile.device),
    }
    folder = args.output
    metadata = folder / "protocol.json"
    settings = json.dumps(config, indent=2) + "\n"
    if args.resume:
        if not metadata.is_file() or metadata.read_text(encoding="utf-8") != settings:
            raise ValueError("Resume requires the original run configuration")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        metadata.write_text(settings, encoding="utf-8")
    parts = folder / "counts"
    parts.mkdir(exist_ok=True)
    seeds = embedding_seeds()
    bits = {m: messages(m, len(rows)) for m in methods}
    counts = np.empty((len(plan), len(orders), 2, len(rows)), dtype=np.int16)
    start = 0
    for size in BLOCKS["coco"]:
        if start >= len(rows):
            break
        stop = min(start + size, len(rows))
        s = slice(start, stop)
        covers = np.stack([cover(args.images, row) for row in rows[s]])
        payload = {m: bits[m][s] for m in methods}
        first = previous = None
        for k, (a, b) in enumerate(orders):
            path = parts / f"{start}-{stop}_{a}_{b}.npy"
            if path.exists():
                data = np.load(path, allow_pickle=False)
                if data.shape != (len(plan), 2, stop - start) or data.dtype != np.int16:
                    raise ValueError(f"Unexpected match counts in {path}")
            else:
                if first is None or previous != a:
                    first = embed(codecs, a, covers, payload[a], seeds["cover", a])
                    previous = a
                data = direction_counts(
                    model, codecs, first, (a, b), payload, seeds[a, b], plan
                )
                # Only a complete direction can be reused after an interruption.
                tmp = path.with_suffix(".partial")
                with tmp.open("wb") as stream:
                    np.save(stream, data, allow_pickle=False)
                tmp.replace(path)
            counts[:, k, :, s] = data
            print(
                f"COCO {start + 1}-{stop} | {k + 1}/{len(orders)} | {a} -> {b}",
                flush=True,
            )
        start = stop
    if start != len(rows):
        raise ValueError("Run boundaries do not cover the selected images")

    tables = {"summary": [], "pairs": []}
    for (stage, condition), data in zip(plan, counts, strict=True):
        margins = score_margins(data, orders, len(rows))
        result = score_tables("COCO", len(rows), margins, methods, include_all=False)
        for name, records in tables.items():
            records.extend(
                {"setting": stage, "condition": condition, **row}
                for row in result[name]
            )
    write_tables(tables, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images", type=Path, required=True, help="Parent of test2017/"
    )
    parser.add_argument("--adapters", required=True, help="Watermark codec module")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument(
        "--resume", action="store_true", help="Reuse completed directions"
    )
    parser.add_argument(
        "--setting", choices=("between", "after", "both"), default="between"
    )
    parser.add_argument(
        "--limit", type=int, help="Use the first N covers per direction"
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument(
        "--conditions", nargs="+", choices=TRANSFORMS, default=list(TRANSFORMS)
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= DATASETS["coco"][1]:
        parser.error("The limit must be positive and fit the COCO manifest")
    if len(args.methods) < 2 or len(set(args.methods)) != len(args.methods):
        parser.error("Choose at least two distinct methods without duplicates")
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("Pass each transformation once")
    if not args.resume and args.output.exists():
        parser.error("Choose a new directory or pass --resume for a matching run")
    try:
        import cv2
    except ImportError:
        parser.error("Install opencv-python-headless to run the robustness benchmark")
    cv2.setNumThreads(1)
    codecs = importlib.import_module(args.adapters)
    if not all(callable(getattr(codecs, name, None)) for name in ("encode", "decode")):
        parser.error("The adapter module must provide encode and decode")
    model = load_order_model(args.weights, device=args.device)
    run(model, codecs, args)


if __name__ == "__main__":
    main()
