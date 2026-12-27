"""Fixed method order, payloads and image lists for the two benchmarks."""

import csv
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATASETS = {"coco": ("COCO", 2048), "div2k": ("DIV2K", 900)}
SEEN = (
    "CIN",
    "VINE",
    "WAM",
    "MBRS",
    "SepMark",
    "RivaGAN",
    "TrustMark",
    "DWT-DCT",
    "StegaStamp",
    "Robust-Wide",
)
UNSEEN = ("SSL", "HiDDeN", "InvisMark")
METHODS = SEEN + UNSEEN
PAIRS = tuple(combinations(METHODS, 2))
ORDERS = tuple(permutations(METHODS, 2))

# Number of message bits and NumPy seed for synthetic evaluation payloads.
PAYLOADS = {
    "CIN": (30, 18251614),
    "VINE": (100, 18250614),
    "WAM": (32, 18251613),
    "MBRS": (256, 18250611),
    "SepMark": (128, 18251611),
    "RivaGAN": (32, 18251615),
    "TrustMark": (100, 18251612),
    "DWT-DCT": (64, 18250612),
    "StegaStamp": (56, 18251616),
    "Robust-Wide": (64, 18250613),
    "SSL": (30, 2026122503),
    "HiDDeN": (48, 2026122502),
    "InvisMark": (100, 2026122505),
}


def messages(method, size):
    """The same cover and method use the same bits in both directions."""
    bits, seed = PAYLOADS[method]
    bank = np.random.default_rng(seed).integers(0, 2, (512, bits), dtype=np.uint8)
    return bank[np.arange(size) % len(bank)]


def manifest(dataset):
    with (ROOT / dataset / "images.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    size = DATASETS[dataset][1]
    if len(rows) != size or len({r["id"] for r in rows}) != size:
        raise ValueError(f"Expected {size} distinct image IDs for {dataset}")
    return rows
