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
from typing import NamedTuple


class Checkpoint(NamedTuple):
    filename: str
    size: int
    checksum: str
    archive_checksum: str
    url: str


def default_path(model="residual"):
    """Use a configured checkpoint, a source checkout or the per-user cache."""
    filename = checkpoint(model).filename
    variable = "MARKORDER_ORDER_WEIGHTS" if model == "order" else "MARKORDER_WEIGHTS"
    override = os.environ.get(variable)
    if override:
        return Path(override).expanduser()
    root = Path(__file__).resolve().parents[1]
    if (root / "infer.py").is_file() and (root / "weights" / "README.md").is_file():
        folder = root / "weights"
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        folder = cache / "markorder"
    target = folder / filename
    # Reuse an existing installation only if its contents match exactly.
    if model == "order" and not target.exists():
        for path in folder.glob("markorder-*.pt"):
            if (
                path.is_file()
                and path.stat().st_size == ORDER.size
                and _sha256(path) == ORDER.checksum
            ):
                return path
    return target


CHECKSUM = "e5846e646c9479560bf6995e684853ad8fece40737a922d37f22a794de47f80b"
SIZE = 382_320_384
ARCHIVE = "markorder-weights.zip"
ZIP_CHECKSUM = "6f419532a32266ab96d4c84989def5397044a8acc420f48ca93a46ce7ce47ed3"
URL = "https://github.com/charles335cs/MarkOrder/releases/download/weights/" + ARCHIVE


PIP_ARCHIVE_SHA256 = "a78c6a119b75b18293ad1babc09baed1072bb76799c38c3d777318204857faa9"
ORDER = Checkpoint(
    "markorder-reconstruction.pt",
    515_792_599,
    "c565fa2811f48df53db6fa76ca9443cb73e952ac40bc03444ddaa45a27ada533",
    "ed9bcb44c2214a26c4f2d7ff166b76c8c879edfb0ff8458fb2cb52d94b3c8747",
    "https://api.github.com/repos/charles335cs/MarkOrder/releases/assets/950445280",
)


def checkpoint(model):
    if model == "order":
        return ORDER
    if model in ("residual", "legacy"):
        return Checkpoint("markorder.pt", SIZE, CHECKSUM, ZIP_CHECKSUM, URL)
    raise ValueError(f"Unknown model {model!r}")


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


DEFAULT = default_path()


def verify(path=None, *, model="residual"):
    """Return the path of a checkpoint matching the expected size and SHA-256."""
    spec = checkpoint(model)
    path = default_path(model) if path is None else Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run 'markorder download --model {model}' first."
        )
    if path.stat().st_size != spec.size:
        raise ValueError(
            f"Unexpected checkpoint size for {path}. Expected {spec.size} bytes for {model}."
        )
    if _sha256(path) != spec.checksum:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {path}. Check the file or download it again."
        )
    return path


def _download(target, url):
    request = urllib.request.Request(
        url, headers={"Accept": "application/octet-stream"}
    )
    for attempt in range(3):
        try:
            with (
                urllib.request.urlopen(request, timeout=120) as response,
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


def download_weights(archive=None, *, weights=None, model="residual"):
    """Install from GitHub or a local ZIP. Verify existing files without replacing them."""
    spec = checkpoint(model)
    target = default_path(model) if weights is None else Path(weights).expanduser()
    if archive is not None:
        archive = Path(archive).expanduser()
    if target.exists():
        return verify(target, model=model)
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        tmp = Path(directory)
        if archive is None:
            archive = tmp / "download.zip"
            print(f"Downloading {spec.url}", flush=True)
            _download(archive, spec.url)
        digest = _sha256(archive)
        pip_archive = model == "order" and digest == PIP_ARCHIVE_SHA256
        if digest != spec.archive_checksum and not pip_archive:
            raise ValueError(
                "Archive SHA-256 mismatch. Download the official model archive again."
            )
        candidate = tmp / "extracted.pt"
        with zipfile.ZipFile(archive) as z:
            if pip_archive:
                # The packaged installer uses the same tensors under its own filename.
                (item,) = [i for i in z.infolist() if i.filename.endswith(".pt")]
            else:
                item = z.getinfo("weights/" + spec.filename)
            if item.file_size != spec.size:
                raise ValueError("Incorrect checkpoint size.")
            with z.open(item) as src, candidate.open("xb") as dest:
                shutil.copyfileobj(src, dest)
        verify(candidate, model=model)
        if target.exists():
            return verify(target, model=model)
        os.replace(candidate, target)
    return target
