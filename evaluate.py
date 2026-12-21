"""Score saved estimates against two true embedding changes. No model or weights needed."""

import sys

from markorder.cli import main
from markorder.evaluation import margins, read_example

__all__ = ["margins", "read_example"]

if __name__ == "__main__":
    main(["evaluate", *sys.argv[1:]])
