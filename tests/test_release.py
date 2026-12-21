"""Offline checks. The CPU inference test runs once the weights are installed."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate import margins
from markorder import load_model
from markorder.images import manifest, read_rgb, save_pair
from markorder.weights import DEFAULT, verify
from tools.summarize import aggregate

ROOT = Path(__file__).resolve().parents[1]


class TestRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    def test_input_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "bad.png"
            for mode, size in (
                ("L", (256, 256)),
                ("RGB", (512, 256)),
                ("RGBA", (256, 256)),
            ):
                Image.new(mode, size).save(p)
                with self.assertRaises(ValueError):
                    read_rgb(p)

    def test_reject_changed_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "weights.pt"
            p.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                verify(p)

    def test_manifest(self):
        path = ROOT / "examples/test.csv"
        records = manifest(path)
        self.assertEqual(len(records), 6)
        self.assertEqual(records, [row[:2] for row in manifest(path, scoring=True)])
        for key, final, clean, intermediate in manifest(path, scoring=True):
            images = list(map(read_rgb, [final, clean, intermediate]))
            self.assertTrue(
                all(v.shape == (3, 256, 256) and v.dtype == torch.uint8 for v in images)
            )
            self.assertFalse(torch.equal(images[1], images[2]))
            self.assertFalse(torch.equal(images[0], images[2]))
            for slot in ("first", "second"):
                self.assertTrue(
                    (ROOT / "examples/reference" / key / f"{slot}.png").exists()
                )

    def test_unsafe_paths_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "test.csv"
            for rows in ("../x,x.png", "X,x.png\nx,y.png", "x,"):
                p.write_text("id,image\n" + rows, encoding="utf-8")
                with self.assertRaises(ValueError):
                    manifest(p)

    def test_assignment(self):
        truth = torch.eye(2).unsqueeze(0)
        self.assertEqual(margins(truth, truth).item(), 1)
        self.assertEqual(margins(truth.flip(1), truth).item(), -1)
        self.assertEqual(margins(torch.ones_like(truth), truth).item(), 0)

    def test_published_scores(self):
        records = ROOT / "results/per_image.csv"
        groups = aggregate(records)
        with (ROOT / "results/benchmark.csv").open(encoding="utf8") as f:
            for entry in csv.DictReader(f):
                rows = groups[entry["split"]]
                self.assertEqual(len(rows), int(entry["images"]))
                self.assertEqual(rows.count(1), int(entry["correct"]))
                self.assertEqual(rows.count(0.5), int(entry["ties"]))
                self.assertEqual(
                    f"{100 * sum(rows) / len(rows):.2f}", entry["accuracy_percent"]
                )
        self.assertEqual(len(aggregate(records, "pair")), 21)
        directions = aggregate(records, "direction")
        self.assertEqual(len(directions), 42)
        self.assertEqual({len(rows) for rows in directions.values()}, {512})

    @unittest.skipUnless(
        DEFAULT.is_file(), "Install the checkpoint for the inference check"
    )
    def test_inference(self):
        net = load_model(device="cpu")
        x = read_rgb(ROOT / "examples/test/monarch-1.png")
        pair = net(x.unsqueeze(0))[0]
        self.assertEqual(pair.shape, (2, 3, 256, 256))
        self.assertEqual(pair.dtype, torch.float32)
        self.assertTrue(torch.isfinite(pair).all())
        ratio = (pair[1] - pair[0]).norm() / (pair[1] + pair[0]).norm()
        self.assertAlmostEqual(ratio.item(), 0.09, places=4)
        with tempfile.TemporaryDirectory() as directory:
            save_pair(pair, Path(directory))
            with np.load(
                Path(directory) / "residuals.npz", allow_pickle=False
            ) as arrays:
                for i, key in enumerate(("first", "second")):
                    np.testing.assert_array_equal(
                        arrays[key], pair[i].permute(1, 2, 0).numpy()
                    )


if __name__ == "__main__":
    unittest.main()
