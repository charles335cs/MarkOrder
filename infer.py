"""Estimate two ordered watermark residuals from the final RGB image alone."""

import sys

from markorder.cli import main

if __name__ == "__main__":
    main(["infer", *sys.argv[1:]])
