"""The two decoders share a reconstructed image and use independent message lengths."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from markorder import compare_bits, load_order_model
from markorder.cli import main
from markorder.images import read_rgb
from markorder.order import OrderModel, subtract_second
from markorder.weights import default_path, verify

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "examples/test/monarch-1.png"


class OrderTests(unittest.TestCase):
    def test_subtract_once_round_and_clip(self):
        y = torch.tensor([0, 1, 5, 6, 255], dtype=torch.uint8)
        late = torch.tensor([2.0, -2.0, 0.5, -0.5, -3.0])
        mid = subtract_second(y, late)
        self.assertEqual(mid.dtype, torch.uint8)
        self.assertEqual(mid.tolist(), [0, 3, 4, 6, 255])
        with self.assertRaises(ValueError):
            subtract_second(y, late[:1])
        with self.assertRaises(ValueError):
            subtract_second(y, late * float("nan"))

    def test_bit_scores(self):
        decision = compare_bits([0, 1], "01", np.array([1, 1, 1, 0]), "1111")
        self.assertEqual(decision.order, "A->B")
        self.assertEqual(decision.accuracy_a, 1.0)
        self.assertEqual(decision.accuracy_b, 0.75)
        self.assertEqual(compare_bits("00", "11", "10", "11").order, "B->A")
        self.assertIsNone(compare_bits("10", "11", "1100", "1111").order)

    def test_invalid_messages(self):
        for invalid in ("", "02", [], [0, 0.5], [1], [[0, 1]], None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                compare_bits(invalid, "11", "1", "1")

    def test_omitted_references_use_the_input_and_one_reconstruction(self):
        pixels = read_rgb(IMAGE).permute(1, 2, 0).numpy()
        model = SimpleNamespace(
            profile=SimpleNamespace(device="cpu"),
            reconstruct=Mock(side_effect=lambda y: 255 - y),
        )
        calls = []

        def decoder(name, original, intermediate):
            buffer = np.empty(len(original), dtype=np.uint8)

            def read(image):
                is_input = np.array_equal(image, pixels)
                if not is_input:
                    np.testing.assert_array_equal(image, 255 - pixels)
                calls.append((name, is_input))
                image.fill(0)
                buffer[:] = original if is_input else intermediate
                return buffer

            return read

        a = decoder("a", [0, 1], [1, 1])
        b = decoder("b", [0, 0, 0, 0], [1, 0, 0, 0])
        result = OrderModel.predict_order(model, IMAGE, a, b)
        self.assertEqual(result, compare_bits("11", "01", "1000", "0000"))
        self.assertCountEqual(
            calls, [("a", True), ("b", True), ("a", False), ("b", False)]
        )
        model.reconstruct.assert_called_once()

    def test_supplied_references_take_priority_independently(self):
        model = SimpleNamespace(
            profile=SimpleNamespace(device="cpu"), reconstruct=lambda y: y
        )
        for blank in (None, "", "  ", [], (), np.array([])):
            with self.subTest(blank=blank):
                a = Mock(return_value="10")
                b = Mock(side_effect=["010", "011"])
                result = OrderModel.predict_order(
                    model, IMAGE, a, np.array([0, 0]), b, blank
                )
                self.assertEqual(result, compare_bits("10", "00", "011", "010"))
                a.assert_called_once()
                self.assertEqual(b.call_count, 2)

        a = Mock(side_effect=["01", "11"])
        b = Mock(return_value="00")
        result = OrderModel.predict_order(
            model, IMAGE, decoder_a=a, decoder_b=b, reference_b="00"
        )
        self.assertEqual(result, compare_bits("11", "01", "00", "00"))
        b.assert_called_once()
        with self.assertRaises(ValueError):
            OrderModel.predict_order(model, IMAGE, b, "02", b, "00")

    def test_compare_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            bits = Path(directory) / "bits.json"
            bits.write_text(
                json.dumps(
                    {
                        "decoded_a": "10",
                        "reference_a": "11",
                        "decoded_b": "0011",
                        "reference_b": "0000",
                    }
                )
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(["compare", "--bits", str(bits)])
            self.assertIsNone(json.loads(output.getvalue())["order"])

    def test_compare_cli_uses_external_input_decodes_only_for_missing_messages(self):
        data = {
            "decoded_a": "10",
            "decoded_b": "11",
            "coexisting_a": "10",
            "coexisting_b": "00",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bits.json"
            for refs, expected in [
                ({}, "A->B"),
                ({"reference_a": "01", "reference_b": "11"}, "B->A"),
                ({"reference_a": "", "reference_b": "01"}, "A->B"),
            ]:
                path.write_text(json.dumps(data | refs))
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    main(["compare", "--bits", str(path)])
                self.assertEqual(json.loads(output.getvalue())["order"], expected)
            del data["coexisting_a"]
            path.write_text(json.dumps(data))
            with (
                contextlib.redirect_stderr(io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                main(["compare", "--bits", str(path)])
            self.assertIn("coexisting_a", error.getvalue())

    def test_isolated_checkpoints(self):
        with patch.dict(
            os.environ,
            {"MARKORDER_WEIGHTS": "one.pt", "MARKORDER_ORDER_WEIGHTS": "two.pt"},
        ):
            self.assertEqual(default_path(), Path("one.pt"))
            self.assertEqual(default_path("order"), Path("two.pt"))
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "bad.pt"
            p.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                verify(p, model="order")

    @unittest.skipUnless(
        default_path("order").is_file(), "Requires the order checkpoint"
    )
    def test_decoders_share_an_unchanged_intermediate(self):
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        model = load_order_model(device="cpu")
        observed = []

        def decoder(image):
            observed.append(image.copy())
            # Simulate an in-place decoder and check that its peer sees intact pixels.
            image.fill(0)
            return "10"

        result = model.predict_order(IMAGE, decoder, "11", decoder, "10")
        self.assertEqual(result.order, "B->A")
        self.assertEqual(len(observed), 2)
        self.assertEqual(observed[0].shape, (256, 256, 3))
        self.assertEqual(observed[0].dtype, np.uint8)
        np.testing.assert_array_equal(observed[0], observed[1])
        y = read_rgb(IMAGE).contiguous()[None]
        pair = model(y)
        self.assertEqual(pair.shape, (1, 2, 3, 256, 256))
        self.assertTrue(torch.isfinite(pair).all())
        expected = (y.float() - pair[:, 1]).round().clamp(0, 255).byte()
        np.testing.assert_array_equal(observed[0], expected[0].permute(1, 2, 0).numpy())
