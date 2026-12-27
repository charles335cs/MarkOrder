"""Offline packaging, checkpoint and CLI tests."""

import contextlib
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from markorder import download_weights, verify_weights, weights
from markorder.cli import main

ROOT = Path(__file__).resolve().parents[1]


class PackageTests(unittest.TestCase):
    def test_help_needs_no_third_party_imports(self):
        result = subprocess.run(
            [sys.executable, "-S", "-m", "markorder", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        for command in ("download", "verify", "infer", "evaluate", "summarize"):
            self.assertIn(command, result.stdout)

    def test_configured_weights_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as folder:
            env_file = Path(folder) / "configured.pt"
            other = Path(folder) / "explicit.pt"
            with patch.dict(os.environ, {"MARKORDER_WEIGHTS": str(env_file)}):
                self.assertEqual(weights.default_path(), env_file)
                with self.assertRaises(FileNotFoundError) as result:
                    verify_weights(other)
                self.assertIn(str(other), str(result.exception))

    def test_installed_cache_location(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch.object(
                    weights, "__file__", str(root / "site" / "markorder" / "weights.py")
                ),
                patch.dict(
                    os.environ, {"MARKORDER_WEIGHTS": "", "XDG_CACHE_HOME": folder}
                ),
            ):
                self.assertEqual(
                    weights.default_path(), root / "markorder" / "markorder.pt"
                )

    def test_offline_install_then_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "input.zip"
            checkpoint = root / "local" / "model.pt"
            data = b"test payload"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("weights/markorder.pt", data)
                z.writestr("LICENSES/notice.txt", "notice")
            with (
                patch.object(
                    weights,
                    "ZIP_CHECKSUM",
                    hashlib.sha256(archive.read_bytes()).hexdigest(),
                ),
                patch.object(weights, "SIZE", len(data)),
                patch.object(weights, "CHECKSUM", hashlib.sha256(data).hexdigest()),
                patch.object(
                    weights, "_download", side_effect=AssertionError("offline")
                ),
            ):
                self.assertEqual(
                    download_weights(archive, weights=checkpoint), checkpoint
                )
                self.assertEqual(list(checkpoint.parent.iterdir()), [checkpoint])
                self.assertEqual(download_weights(weights=checkpoint), checkpoint)
                self.assertEqual(verify_weights(checkpoint).read_bytes(), data)
                checkpoint.write_bytes(b"x" * len(data))
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    download_weights(archive, weights=checkpoint)
                self.assertEqual(checkpoint.read_bytes(), b"x" * len(data))

    def test_bad_archive_leaves_no_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "bad.zip"
            output = Path(folder) / "model.pt"
            archive.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download_weights(archive, weights=output)
            self.assertFalse(output.exists())

    def test_order_archives_share_a_verified_checkpoint(self):
        data = b"shared checkpoint"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.zip"
            packaged = root / "package.zip"
            with zipfile.ZipFile(source, "w") as z:
                z.writestr("weights/" + weights.ORDER.filename, data)
            with zipfile.ZipFile(packaged, "w") as z:
                z.writestr("weights/markorder-package.pt", data)
            spec = weights.ORDER._replace(
                size=len(data),
                checksum=hashlib.sha256(data).hexdigest(),
                archive_checksum=hashlib.sha256(source.read_bytes()).hexdigest(),
            )
            with (
                patch.object(weights, "ORDER", spec),
                patch.object(
                    weights,
                    "PIP_ARCHIVE_SHA256",
                    hashlib.sha256(packaged.read_bytes()).hexdigest(),
                ),
            ):
                for archive in (source, packaged):
                    target = root / archive.stem / spec.filename
                    download_weights(archive, model="order", weights=target)
                    self.assertEqual(target.read_bytes(), data)
                with self.assertRaisesRegex(ValueError, "Archive SHA-256"):
                    download_weights(
                        packaged, model="residual", weights=root / "invalid.pt"
                    )

    def test_reuse_order_checkpoint_by_content(self):
        data = b"verified"
        spec = weights.ORDER._replace(
            size=len(data), checksum=hashlib.sha256(data).hexdigest()
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cached = root / "markorder" / "markorder-package.pt"
            cached.parent.mkdir()
            cached.write_bytes(b"mismatch")
            with (
                patch.object(
                    weights, "__file__", str(root / "lib" / "markorder" / "weights.py")
                ),
                patch.object(weights, "ORDER", spec),
                patch.dict(
                    os.environ,
                    {"MARKORDER_ORDER_WEIGHTS": "", "XDG_CACHE_HOME": folder},
                ),
                patch.object(
                    weights, "_download", side_effect=AssertionError("offline")
                ),
            ):
                self.assertEqual(
                    weights.default_path("order"), cached.parent / spec.filename
                )
                cached.write_bytes(data)
                self.assertEqual(download_weights(model="order"), cached)

    def test_summary_command(self):
        capture = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            csv_path = Path(folder) / "margins.csv"
            csv_path.write_text(
                "split,first,second,margin\nDemo,A,B,0.25\nDemo,A,B,-0.25\n",
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(capture):
                main(["summarize", "--csv", str(csv_path)])
        self.assertIn("Demo", capture.getvalue())
        self.assertIn("50.00%", capture.getvalue())
