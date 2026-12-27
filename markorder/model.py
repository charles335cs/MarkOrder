"""MarkOrder inference on a single doubly watermarked image or a batch of such images."""

import torch
from torch import nn

from .calibration import Calibration
from .decoder import Decoder
from .encoder import Encoder
from .local import local_contrast
from .operators import proj, rms, unit
from .statistics import bank
from .weights import verify


class MarkOrder(nn.Module):
    """Use load_model() to construct the model with the released weights."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.calibration = Calibration()
        self.register_buffer("profile", torch.empty(5))
        self.register_buffer("contrast", torch.empty(6))

    def _features(self, y):
        """Share the backbone, pixel path and direction estimate across checkpoints."""
        if (
            y.ndim != 4
            or y.shape[1:] != (3, 256, 256)
            or y.dtype != torch.uint8
            or not len(y)
        ):
            raise ValueError(
                "Expected a non-empty uint8 RGB tensor with shape [B, 3, 256, 256]."
            )
        cues, tokens = self.decoder(y, self.encoder(y), return_context=True)
        total = cues.total
        features, maps = bank(y, cues)
        calibrated, alpha = self.calibration(total, features, maps)
        local = local_contrast(y, cues, self.profile, self.contrast)
        # One mixing coefficient per image applies to every RGB channel and pixel.
        alpha = alpha[:, None, None, None]
        direction = (1.0 - alpha) * local + alpha * calibrated
        return total, unit(proj(total, direction)), tokens, features, alpha.flatten()

    @torch.inference_mode()
    def forward(self, y):
        """Estimate two residuals with a fixed difference magnitude."""
        total, direction, _, _, _ = self._features(y)
        delta = direction * rms(total) * 0.09
        return torch.stack([0.5 * (total - delta), 0.5 * (total + delta)], dim=1)

    def predict(self, image):
        """Read one unmodified RGB image and return [2, 3, 256, 256] on the model device."""
        from .images import read_rgb

        rgb = read_rgb(image).unsqueeze(0).to(self.profile.device)
        return self(rgb)[0]


def load_model(weights=None, device="auto"):
    """Load the checkpoint used by the infer command without network access."""
    return _load(MarkOrder, verify(weights), device)


def _load(model_type, checkpoint, device):
    if str(device) == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else "cpu"
        )
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use CPU or a CUDA device with bfloat16 support.")
    if device.type == "cuda" and not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "CUDA with bfloat16 support is unavailable. Use --device cpu."
        )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    with torch.device("meta"):
        net = model_type()
    net.load_state_dict(state, strict=True, assign=True)
    # The original projection is column-major. Match its floating-point reduction order.
    net.calibration.axes = net.calibration.axes.T.contiguous().T
    for name in ("decoder", "proposals", "interaction", "selector"):
        if hasattr(net, name):
            getattr(net, name).to(memory_format=torch.channels_last)
    return net.to(device).eval().requires_grad_(False)
