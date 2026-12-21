"""Verify the installed checkpoint without importing PyTorch."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markorder.cli import main

if __name__ == "__main__":
    main(["verify", *sys.argv[1:]])
