"""Download or import the official MarkOrder archive and verify both checksums."""

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "markorder"))
from weights import DEFAULT, SIZE, URL, ZIP_CHECKSUM, verify


def download(target):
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
        except (TimeoutError, urllib.error.URLError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def install(archive=None):
    if DEFAULT.exists():
        return verify(DEFAULT)
    DEFAULT.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=DEFAULT.parent) as directory:
        tmp = Path(directory)
        if archive is None:
            archive = tmp / "download.zip"
            print(f"Downloading {URL}", flush=True)
            download(archive)
        digest = hashlib.sha256()
        with archive.open("rb") as stream:
            for data in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(data)
        if digest.hexdigest() != ZIP_CHECKSUM:
            raise ValueError(
                "Archive SHA-256 mismatch. Download the official model archive again."
            )
        candidate = tmp / DEFAULT.name
        with zipfile.ZipFile(archive) as z:
            item = z.getinfo("weights/markorder.pt")
            if item.file_size != SIZE:
                raise ValueError("Incorrect checkpoint size.")
            with z.open(item) as src, candidate.open("xb") as dest:
                shutil.copyfileobj(src, dest)
        verify(candidate)
        if DEFAULT.exists():
            return verify(DEFAULT)
        os.replace(candidate, DEFAULT)
    return DEFAULT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Use an existing local release ZIP"
    )
    args = parser.parse_args()
    try:
        print(f"Verified {install(args.archive)}")
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(f"{exc} See weights/README.md for manual installation.")


if __name__ == "__main__":
    main()
