"""Locate, install and verify the MarkOrder checkpoint using only the standard library."""

import hashlib
import http.client
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


def default_path():
    """Use a configured checkpoint, a source checkout or the per-user cache."""
    override = os.environ.get("MARKORDER_WEIGHTS")
    if override:
        return Path(override).expanduser()
    root = Path(__file__).resolve().parents[1]
    if (root / "infer.py").is_file() and (root / "weights" / "README.md").is_file():
        return root / "weights" / "markorder.pt"
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "markorder" / "markorder.pt"


DEFAULT = default_path()
CHECKSUM = "e5846e646c9479560bf6995e684853ad8fece40737a922d37f22a794de47f80b"
SIZE = 382_320_384
ARCHIVE = "markorder-weights.zip"
ZIP_CHECKSUM = "6f419532a32266ab96d4c84989def5397044a8acc420f48ca93a46ce7ce47ed3"
URL = "https://github.com/charles335cs/MarkOrder/releases/download/weights/" + ARCHIVE


def verify(path=None):
    """Return the path of a checkpoint matching the expected size and SHA-256."""
    path = default_path() if path is None else Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run 'markorder download' first.")
    if path.stat().st_size != SIZE:
        raise ValueError(
            f"Unexpected checkpoint size for {path}. Expected {SIZE} bytes."
        )
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CHECKSUM:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {path}. Check the file or download it again."
        )
    return path


def _download(target):
    for attempt in range(3):
        try:
            with (
                urllib.request.urlopen(URL, timeout=120) as response,
                target.open("wb") as stream,
            ):
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
                    if stream.tell() % (32 * 1024 * 1024) == 0:
                        print(
                            f"Downloaded {stream.tell() // (1024 * 1024)} MiB",
                            flush=True,
                        )
            return
        except (
            TimeoutError,
            urllib.error.URLError,
            ConnectionError,
            http.client.IncompleteRead,
        ):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def download_weights(archive=None, *, weights=None):
    """Install from GitHub or a local ZIP. Verify existing files without replacing them."""
    target = default_path() if weights is None else Path(weights).expanduser()
    if archive is not None:
        archive = Path(archive).expanduser()
    if target.exists():
        return verify(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        tmp = Path(directory)
        if archive is None:
            archive = tmp / "download.zip"
            print(f"Downloading {URL}", flush=True)
            _download(archive)
        digest = hashlib.sha256()
        with archive.open("rb") as stream:
            for data in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(data)
        if digest.hexdigest() != ZIP_CHECKSUM:
            raise ValueError(
                "Archive SHA-256 mismatch. Download the official model archive again."
            )
        candidate = tmp / "extracted.pt"
        with zipfile.ZipFile(archive) as z:
            item = z.getinfo("weights/markorder.pt")
            if item.file_size != SIZE:
                raise ValueError("Incorrect checkpoint size.")
            with z.open(item) as src, candidate.open("xb") as dest:
                shutil.copyfileobj(src, dest)
        verify(candidate)
        if target.exists():
            return verify(target)
        os.replace(candidate, target)
    return target
