"""Recompute embedding-order accuracy from the published assignment margins."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markorder.cli import main
from markorder.summary import aggregate

__all__ = ["aggregate"]

if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "results" / "per_image.csv"
    main(["summarize", "--csv", str(default), *sys.argv[1:]])
