"""Estimate two ordered watermark residuals from one RGB image."""

from typing import TYPE_CHECKING

from .weights import download_weights
from .weights import verify as verify_weights

if TYPE_CHECKING:
    from .model import MarkOrder, load_model

__all__ = ["MarkOrder", "download_weights", "load_model", "verify_weights"]


def __getattr__(name):
    # Weight management and CLI help work without initializing PyTorch.
    if name in {"MarkOrder", "load_model"}:
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
