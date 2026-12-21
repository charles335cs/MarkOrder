"""Recompute embedding-order accuracy from the published assignment margins."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "results" / "per_image.csv"


def aggregate(path, breakdown="split"):
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            a, b = row["first"], row["second"]
            key = row["split"]
            if breakdown == "direction":
                key += f" / {a} -> {b}"
            elif breakdown == "pair":
                key += " / " + " + ".join(sorted((a, b)))
            value = float(row["margin"])
            if not -2.0001 <= value <= 2.0001:
                raise ValueError(f"Invalid cosine margin {value}")
            groups[key].append(1 if value > 0 else 0.5 if value == 0 else 0)
    if not groups:
        raise ValueError("No measurements found")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT)
    parser.add_argument("--by", choices=["split", "pair", "direction"], default="split")
    args = parser.parse_args()
    print(f"{'Methods':51} {'Images':>7} {'Correct':>8} {'Ties':>6} {'Accuracy':>10}")
    for key, values in sorted(aggregate(args.csv, args.by).items()):
        acc = sum(values) / len(values)
        print(
            f"{key:51} {len(values):7d} {values.count(1):8d} {values.count(0.5):6d} {acc:10.2%}"
        )


if __name__ == "__main__":
    main()
