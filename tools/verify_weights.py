"""Verify the installed checkpoint without importing PyTorch."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "markorder"))
from weights import CHECKSUM, verify

if __name__ == "__main__":
    try:
        print(f"{CHECKSUM}  {verify()}")
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
