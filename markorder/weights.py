"""Release metadata shared by the loader and the standalone verification utility."""

import hashlib
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "weights" / "markorder.pt"
CHECKSUM = "e5846e646c9479560bf6995e684853ad8fece40737a922d37f22a794de47f80b"
SIZE = 382_320_384
ARCHIVE = "markorder-weights.zip"
ZIP_CHECKSUM = "6f419532a32266ab96d4c84989def5397044a8acc420f48ca93a46ce7ce47ed3"
URL = "https://github.com/charles335cs/MarkOrder/releases/download/weights/" + ARCHIVE


def verify(path=DEFAULT):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run python tools/download_weights.py first."
        )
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
            f"Checkpoint SHA-256 mismatch for {path}. See weights/README.md."
        )
    return path
