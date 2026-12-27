"""Regression tests for the two decoder benchmarks. No dataset or model needed."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.evaluate import auroc, evaluate, margins, write_tables
from benchmarks.protocol import DATASETS, METHODS, ORDERS, ROOT, messages
from benchmarks.run import BLOCKS, embedding_seeds, measure


class GeneralizationTests(unittest.TestCase):
    def test_published_tables(self):
        expected = {"coco": [168125, 83852, 6867], "div2k": [71964, 35976, 2837]}
        for dataset, (_, n) in DATASETS.items():
            with (
                self.subTest(dataset=dataset),
                tempfile.TemporaryDirectory() as directory,
            ):
                source = ROOT / dataset
                tables = evaluate(dataset, source / "counts.npz")
                summary = tables["summary"]
                self.assertEqual(
                    [r["correct"] for r in summary[:-1]], expected[dataset]
                )
                self.assertEqual([r["pairs"] for r in summary], [45, 30, 3, 78])
                self.assertEqual(summary[-1]["n"], n * 156)
                self.assertEqual(summary[-1]["correct"], sum(expected[dataset]))
                write_tables(tables, Path(directory))
                for name in tables:
                    file = f"{name}.csv"
                    self.assertEqual(
                        (Path(directory) / file).read_bytes(),
                        (source / file).read_bytes(),
                    )

    def test_input_validation(self):
        with np.load(ROOT / "div2k/counts.npz", allow_pickle=False) as z:
            data = dict(z)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.npz"
            data["matches"][0, 0, 0] = 31  # CIN uses 30 bits
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, "message length"):
                margins("div2k", path)
            data["orders"] = data["orders"][::-1]
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, "method order"):
                margins("div2k", path)

    def test_roc_uses_fixed_method_scores(self):
        a = np.array([3, 2, 1])
        b = np.array([-2, -1, 2])
        self.assertAlmostEqual(auroc(a, b), 7.5 / 9)
        self.assertAlmostEqual(auroc(-b, -a), auroc(a, b))

    def test_payload_schedule(self):
        seeds = embedding_seeds()
        self.assertEqual(set(seeds), set(ORDERS) | {("cover", m) for m in METHODS})
        for dataset, (_, n) in DATASETS.items():
            self.assertEqual(sum(BLOCKS[dataset]), n)
        for method in METHODS:
            bits = messages(method, 2048)
            np.testing.assert_array_equal(bits[512:1024], bits[:512])
            np.testing.assert_array_equal(messages(method, 900)[800:], bits[800:900])

    def test_decoders_share_pixels_and_use_their_own_lengths(self):
        model = SimpleNamespace(
            profile=SimpleNamespace(device="cpu"), reconstruct=lambda x: x - 1
        )
        refs = {"CIN": messages("CIN", 3), "MBRS": messages("MBRS", 3)}

        def decode(method, rgb):
            self.assertTrue(np.all(rgb == 6))
            rgb.fill(0)
            result = refs[method].copy()
            result[:, 0] ^= 1
            return result

        images = np.full((3, 256, 256, 3), 7, dtype=np.uint8)
        counts = measure(
            model, SimpleNamespace(decode=decode), images, ("CIN", "MBRS"), refs
        )
        np.testing.assert_array_equal(counts, [[29] * 3, [255] * 3])

    def test_coexisting_references_across_batches(self):
        model = SimpleNamespace(
            profile=SimpleNamespace(device="cpu"), reconstruct=lambda x: x - 1
        )
        images = np.full((65, 3, 3, 3), 7, dtype=np.uint8)
        buffers = {"CIN": messages("CIN", 65), "MBRS": messages("MBRS", 65)}
        calls = []

        def decode(method, rgb):
            value = int(rgb[0, 0, 0, 0])
            calls.append((method, value))
            rgb.fill(0)
            bits = buffers[method][: len(rgb)]
            bits.fill(0)
            if value == 6:
                bits[:, 0] = 1
            return bits

        codecs = SimpleNamespace(decode=decode)
        counts = measure(model, codecs, images, ("CIN", "MBRS"))
        np.testing.assert_array_equal(counts, [[29] * 65, [255] * 65])
        self.assertTrue(np.all(images == 7))
        self.assertEqual(calls.count(("CIN", 7)), 2)
        self.assertEqual(calls.count(("MBRS", 7)), 2)
        calls.clear()
        refs = {"CIN": np.ones((65, 30), dtype=np.uint8)}
        mixed = measure(model, codecs, images, ("CIN", "MBRS"), refs)
        np.testing.assert_array_equal(mixed, [[1] * 65, [255] * 65])
        self.assertNotIn(("CIN", 7), calls)
        self.assertEqual(calls.count(("MBRS", 7)), 2)


if __name__ == "__main__":
    unittest.main()
