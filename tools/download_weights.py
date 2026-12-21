"""Download or import the official MarkOrder archive and verify both checksums."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markorder.cli import main

if __name__ == "__main__":
    main(["download", *sys.argv[1:]])
