"""Inference with the interaction model and one intermediate image."""

import torch

from ..decision import _bits, _missing_reference, compare_bits
from ..images import read_rgb
from ..model import MarkOrder, _load
from ..weights import verify
from .interaction import Interaction
from .proposals import Proposals
from .selection import Selector


def subtract_second(images, second):
    """Compute the 8-bit image that both watermark decoders must read."""
    if images.dtype != torch.uint8 or images.shape != second.shape:
        raise ValueError("Expected uint8 images and matching signed RGB residuals.")
    if not second.is_floating_point() or not torch.isfinite(second).all():
        raise ValueError("Expected finite floating-point residuals.")
    return (images.float() - second).round().clamp(0, 255).byte()


class OrderModel(MarkOrder):
    """Use load_order_model() with the intermediate reconstruction checkpoint."""

    def __init__(self):
        super().__init__()
        self.proposals = Proposals()
        self.interaction = Interaction()
        self.selector = Selector()

    @torch.inference_mode()
    def forward(self, y):
        """Return the initial early residual and the final late cancellation field."""
        y = y.contiguous()
        total, direction, tokens, stats, alpha = self._features(y)
        # Keep the precision boundaries of the evaluated inference graph.
        c, d = total.half(), direction.half()
        terms, context = self.proposals(y, c, d, tokens.half(), stats, alpha)
        fields, features = self.interaction(y, c, d, stats, terms, context)
        second = self.selector(fields, features)
        return torch.stack((terms[2], second), dim=1)

    @torch.inference_mode()
    def reconstruct(self, y):
        """Map a uint8 [B, 3, 256, 256] batch to the intermediate RGB images."""
        return subtract_second(y, self(y)[:, 1])

    def predict_order(
        self, image, decoder_a, reference_a=None, decoder_b=None, reference_b=None
    ):
        """Use each supplied message or decode its reference from the input image.

        Both decoders take uint8 HWC RGB arrays. With no known messages, pass
        predict_order(image, decoder_a, decoder_b) or name both decoders.
        """
        # Preserve the original alternating decoder, message argument order.
        if decoder_b is None and callable(reference_a):
            decoder_b, reference_a = reference_a, None
        if not callable(decoder_a) or not callable(decoder_b):
            raise TypeError("Both decoder_a and decoder_b must be callable.")

        original = read_rgb(image)
        coexisting = original.permute(1, 2, 0).numpy()
        y = original.contiguous().unsqueeze(0).to(self.profile.device)
        mid = self.reconstruct(y)[0].permute(1, 2, 0).cpu().numpy()

        def decode(decoder, reference):
            # A decoder may mutate its input or reuse its output buffer.
            if _missing_reference(reference):
                reference = _bits(decoder(coexisting.copy()))
            return _bits(decoder(mid.copy())), reference

        return compare_bits(
            *decode(decoder_a, reference_a), *decode(decoder_b, reference_b)
        )


def load_order_model(weights=None, device="auto"):
    """Verify the order checkpoint, then load it offline on CPU or CUDA."""
    return _load(OrderModel, verify(weights, model="order"), device)
