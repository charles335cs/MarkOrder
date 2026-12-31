"""Check transformation placement, scoring, resumption and public inputs."""

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from benchmarks import robustness as rb
from benchmarks.protocol import ROOT, messages
from markorder.images import manifest, read_rgb

SAMPLES = ROOT.parent / "examples" / "robustness"
HAS_CV = importlib.util.find_spec("cv2") is not None


class RobustnessTests(unittest.TestCase):
    def test_both_positions_are_independent(self):
        plan = rb.cases("both", ["jpeg90", "crop80"])
        self.assertEqual(plan[0], ("control", "clean"))
        first = np.array([3, 5])
        with patch.object(
            rb, "transform", side_effect=lambda x, c: x + {"jpeg90": 1, "crop80": 2}[c]
        ):
            values = list(rb.inputs(first, lambda x: x * 2, plan))
        np.testing.assert_array_equal(
            values, [[6, 10], [8, 12], [10, 14], [7, 11], [8, 12]]
        )

    @unittest.skipUnless(HAS_CV, "Image transforms need OpenCV")
    def test_area_and_scale(self):
        import cv2

        rgb = np.random.default_rng(71).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        copy = rgb.copy()
        for code, side in (
            ("crop90", 243),
            ("crop80", 229),
            ("crop70", 214),
            ("resize90", 230),
            ("resize75", 192),
            ("resize50", 128),
        ):
            offset = (256 - side) // 2
            small = (
                rgb[offset : offset + side, offset : offset + side]
                if code.startswith("crop")
                else cv2.resize(rgb, (side, side), interpolation=cv2.INTER_CUBIC)
            )
            expected = cv2.resize(small, (256, 256), interpolation=cv2.INTER_CUBIC)
            np.testing.assert_array_equal(rb.transform(rgb, code), expected)
        for code in ("jpeg90", "jpeg70", "jpeg50"):
            red = np.zeros_like(rgb)
            red[..., 0] = 255
            actual = rb.transform(red, code)
            self.assertEqual(actual.dtype, np.uint8)
            self.assertEqual(actual.shape, rgb.shape)
            self.assertTrue((actual[..., 0] > 250).all())
        np.testing.assert_array_equal(copy, rgb)

    def test_public_inputs(self):
        files = manifest(SAMPLES / "inputs.csv")
        self.assertEqual(len(files), 6)
        with (SAMPLES / "inputs.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        for i in range(0, len(files), 2):
            self.assertEqual(
                [r["setting"] for r in rows[i : i + 2]], ["between", "after"]
            )
            self.assertEqual(rows[i]["condition"], rows[i + 1]["condition"])
            x, y = (read_rgb(path) for _, path in files[i : i + 2])
            self.assertFalse(torch.equal(x, y))

    def test_reference_messages_and_resume(self):
        # Store the first method in a sentinel pixel. A second encode leaves it intact.
        tags = {"CIN": 1, "MBRS": 2, "SSL": 3}
        refs = {m: messages(m, 2) for m in tags}

        def encode(method, x, bits):
            np.testing.assert_array_equal(bits, refs[method])
            if not x[0, 0, 0, 0]:
                x[:, 0, 0, 0] = tags[method]
            return x

        def decode(method, x):
            return refs[method] if x[0, 0, 0, 0] == tags[method] else 1 - refs[method]

        model = SimpleNamespace(
            profile=SimpleNamespace(device="cpu"), reconstruct=lambda x: x
        )
        codecs = SimpleNamespace(encode=encode, decode=decode)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(rb, "cover", return_value=np.zeros((3, 3, 3), dtype=np.uint8)),
            patch.object(rb, "transform", side_effect=lambda x, c: x),
        ):
            output = Path(tmp) / "run"
            args = SimpleNamespace(
                images=None,
                output=output,
                limit=2,
                methods=list(tags)[::-1],
                adapters="test_codecs",
                setting="both",
                conditions=["resize75"],
                resume=False,
            )
            rb.run(model, codecs, args)
            with (output / "summary.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertEqual(
                    int(row["n"]),
                    {"Seen-Seen": 4, "Seen-Unseen": 8}[row["method_pairs"]],
                )
                self.assertEqual(float(row["order_acc_pct"]), 100)
                self.assertEqual(float(row["order_gap_pp"]), 0)
                self.assertEqual(float(row["AUROC"]), 1)
            args.resume = True
            previous = (output / "pairs.csv").read_bytes()
            rb.run(model, None, args)
            self.assertEqual((output / "pairs.csv").read_bytes(), previous)

            # Simulate a single unfinished direction in this temporary run.
            (output / "counts" / "0-2_CIN_SSL.npy").unlink()
            with patch.object(
                rb, "direction_counts", wraps=rb.direction_counts
            ) as rerun:
                rb.run(model, codecs, args)
                rerun.assert_called_once()
                self.assertEqual(rerun.call_args.args[3], ("CIN", "SSL"))
            self.assertEqual((output / "pairs.csv").read_bytes(), previous)
            args.setting = "between"
            with self.assertRaisesRegex(ValueError, "configuration"):
                rb.run(model, codecs, args)

    def test_restore_precision_on_error(self):
        from benchmarks.run import _reconstruct

        def broken(x):
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            raise RuntimeError("interrupted")

        before = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            _reconstruct(SimpleNamespace(reconstruct=broken), torch.zeros(1))
        self.assertEqual(
            before,
            (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32),
        )


if __name__ == "__main__":
    unittest.main()
