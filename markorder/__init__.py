"""Estimate the embedding order of two watermarks from a single RGB image."""

from typing import TYPE_CHECKING

from .decision import OrderDecision, compare_bits
from .weights import download_weights
from .weights import verify as verify_weights

if TYPE_CHECKING:
    from .model import MarkOrder, load_model
    from .order import OrderModel, load_order_model

__all__ = [
    "MarkOrder",
    "OrderDecision",
    "OrderModel",
    "compare_bits",
    "download_weights",
    "load_model",
    "load_order_model",
    "verify_weights",
]


def __getattr__(name):
    # Delay model imports so bit comparison, CLI help and weight verification
    # also work without initializing PyTorch.
    if name in {"MarkOrder", "load_model"}:
        from . import model

        return getattr(model, name)
    if name in {"OrderModel", "load_order_model"}:
        from . import order

        return getattr(order, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
