"""Recompute both decoder benchmarks from per-image bit match counts."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .protocol import DATASETS, METHODS, ORDERS, PAIRS, PAYLOADS, ROOT, SEEN, manifest


def margins(dataset, archive):
    """Return first minus second bit accuracy scaled by the two lengths."""
    ids = [row["id"] for row in manifest(dataset)]
    with np.load(archive, allow_pickle=False) as data:
        if data["ids"].tolist() != ids or not np.array_equal(data["orders"], ORDERS):
            raise ValueError(f"Image IDs or method order do not match {dataset}")
        counts = data["matches"]
    return score_margins(counts, ORDERS, len(ids))


def score_margins(counts, orders, n):
    """Compare match fractions exactly, including for a subset of method pairs."""
    if counts.shape != (len(orders), 2, n) or counts.dtype.kind not in "iu":
        raise ValueError("Expected two integer match counts per direction and image")
    lengths = np.array([[PAYLOADS[a][0], PAYLOADS[b][0]] for a, b in orders])
    if np.any(counts < 0) or np.any(counts > lengths[:, :, None]):
        raise ValueError("Match count outside the message length")
    first, second = counts.astype(np.int64).transpose(1, 0, 2)
    delta = first * lengths[:, 1, None] - second * lengths[:, 0, None]
    return dict(zip(orders, delta))


def auroc(positive, negative):
    """Integrate the empirical ROC at each distinct threshold for one pair."""
    levels, bins = np.unique(np.concatenate((positive, negative)), return_inverse=True)
    pos, neg = np.split(bins, [len(positive)])
    tp = np.cumsum(np.bincount(pos, minlength=len(levels))[::-1], dtype=np.int64)
    fp_step = np.bincount(neg, minlength=len(levels))[::-1]
    area = np.dot(fp_step, np.r_[0, tp[:-1]] + tp)
    return float(area) / (2 * len(positive) * len(negative))


def group(a, b):
    return "-".join("Seen" if m in SEEN else "Unseen" for m in (a, b))


def evaluate(dataset, archive):
    label, n = DATASETS[dataset]
    return score_tables(label, n, margins(dataset, archive))


def score_tables(label, n, scores, methods=METHODS, *, include_all=True):
    """Use the protocol's A/B orientation even when given a subset of methods."""
    correct = {key: int(np.count_nonzero(v > 0)) for key, v in scores.items()}
    pairs = []
    for a, b in PAIRS:
        if a not in methods or b not in methods:
            continue
        ab, ba = correct[a, b], correct[b, a]
        # Use a fixed A-minus-B score in both directions for this ROC.
        auc = auroc(scores[a, b], -scores[b, a])
        pairs.append(
            {
                "group": group(a, b),
                "A": a,
                "B": b,
                "n_each": n,
                "AB_correct": ab,
                "BA_correct": ba,
                "AB_pct": 100 * ab / n,
                "BA_pct": 100 * ba / n,
                "order_acc_pct": 100 * (ab + ba) / (2 * n),
                "order_gap_pp": 100 * abs(ab - ba) / n,
                "AUROC": auc,
            }
        )

    summary = []
    for name in ("Seen-Seen", "Seen-Unseen", "Unseen-Unseen", "All"):
        if name == "All" and not include_all:
            continue
        rows = [r for r in pairs if name == "All" or r["group"] == name]
        if not rows:
            continue
        total = 2 * n * len(rows)
        hits = sum(r["AB_correct"] + r["BA_correct"] for r in rows)
        summary.append(
            {
                "dataset": label,
                "method_pairs": name,
                "pairs": len(rows),
                "n": total,
                "correct": hits,
                "order_acc_pct": 100 * hits / total,
                "order_gap_pp": sum(r["order_gap_pp"] for r in rows) / len(rows),
                "AUROC": sum(r["AUROC"] for r in rows) / len(rows),
            }
        )

    matrix = []
    for a in methods:
        row = {"First / second (%)": a}
        for b in methods:
            row[b] = "" if a == b else f"{100 * correct[a, b] / n:.2f}"
        matrix.append(row)
    return {"summary": summary, "pairs": pairs, "matrix": matrix}


def write_tables(tables, output):
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: f"{v:.10f}" if isinstance(v, float) else v
                        for k, v in row.items()
                    }
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, help="Default: both datasets")
    parser.add_argument(
        "--input", type=Path, default=ROOT, help="Root of the count archives"
    )
    parser.add_argument(
        "--output", type=Path, help="Optional output root for CSV tables"
    )
    args = parser.parse_args()
    print("Dataset  Method pairs   Pairs   Samples  Order Acc.  Gap (pp)   AUROC")
    for ds in [args.dataset] if args.dataset else DATASETS:
        tables = evaluate(ds, args.input / ds / "counts.npz")
        for r in tables["summary"]:
            print(
                f"{r['dataset']:<8} {r['method_pairs']:<14} {r['pairs']:>5} "
                f"{r['n']:>9,} {r['order_acc_pct']:>10.2f}% "
                f"{r['order_gap_pp']:>9.2f} {r['AUROC']:>7.4f}"
            )
        if args.output:
            write_tables(tables, args.output / ds)


if __name__ == "__main__":
    main()
