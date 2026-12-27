"""Summarize embedding-order accuracy from a supplied CSV of margins."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markorder.cli import main
from markorder.summary import aggregate

__all__ = ["aggregate"]

if __name__ == "__main__":
    main(["summarize", *sys.argv[1:]])
