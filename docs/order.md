# Infer the embedding order

[English](../README.md) · [中文](../README.zh-CN.md) · [Weights](../weights/README.md)

Version 0.2.0 provides the inference code for reconstruction and decoder-based ordering. It uses one checkpoint for every pair of watermark methods. The reconstruction step needs only the final image. A decision between A and B also requires the two decoders and their reference messages. The decoders and messages are supplied by the caller.

## Reconstruct an image

From the repository root, use Python 3.10 or later and an appropriate PyTorch build.

```sh
python -m pip install -r requirements.txt
python -m markorder download --model order
python -m markorder verify --model order
python -m markorder reconstruct --image examples/test/monarch-1.png --output runs/one
python -m markorder reconstruct --manifest examples/test.csv --output runs/six
```

Use an 8-bit **256 × 256 RGB** image at its original resolution. Prefer a lossless PNG. A manifest needs only `id,image` columns. Paths are relative to the CSV and each ID gets its own subdirectory. Each run expects a new output directory. Use `--device cpu` or `--device cuda` to override automatic device selection. CUDA requires bfloat16 support.

| Output | Contents |
| --- | --- |
| `intermediate.png` | RGB image for both candidate decoders |
| `residuals.npz` | Signed float32 arrays in H × W × RGB order. `first` is the initial early estimate and `second` is the final field subtracted from the input. |
| `first.png`, `second.png` | Display maps of residual magnitude. Use the signed arrays for numerical work. |

The [interaction model](../markorder/order/__init__.py) combines DINOv3 and pixel features. [Residual proposals](../markorder/order/proposals.py) provide candidate fields. [Direction correction](../markorder/order/interaction.py) checks their agreement with image evidence. The [selector](../markorder/order/selection.py) scores eight combinations of six fields before a single subtraction. Neither external decoder runs during this selection. The two output arrays need not sum to the combined residual.

## Python API

Pass each decoder as a callable that accepts one `uint8` NumPy array of shape `(256, 256, 3)` in RGB order and returns a one-dimensional sequence of bits. A wrapper can handle decoder-specific preprocessing, keys or thresholds. Both decoders receive identical pixels in independent arrays.

```python
from markorder import download_weights, load_order_model

model = load_order_model(download_weights(model="order"), device="auto")

def infer(image_path, decode_a, message_a, decode_b, message_b):
    result = model.predict_order(image_path, decode_a, message_a, decode_b, message_b)
    return result.order, result.accuracy_a, result.accuracy_b
```

To use only the reconstruction step with tensors, supply a uint8 RGB batch in B × 3 × 256 × 256 order. The output has the same shape and dtype.

```python
from markorder.images import read_rgb

rgb = read_rgb("examples/test/monarch-1.png").contiguous()[None]
mid = model.reconstruct(rgb.to(model.profile.device))
```

The model computes `(input.float() - second).round().clamp(0, 255)` and converts the result to uint8. For numerical comparisons with the CLI, use one image per call and the same hardware. The CLI disables TF32. Numerical differences between devices can change pixels close to a rounding boundary.

## Compare external decoder results

If the two decoders run outside Python, decode the same `intermediate.png` once with each decoder. Save their outputs and the respective reference messages locally as `bits.json`. This small example uses illustrative bit strings.

```json
{
  "decoded_a": "1101",
  "reference_a": "1100",
  "decoded_b": "01",
  "reference_b": "00"
}
```

```sh
python -m markorder compare --bits bits.json
```

The example gives A an accuracy of 0.75 and B an accuracy of 0.50, so the decision is `A->B`. The same function is available as `markorder.compare_bits(decoded_a, reference_a, decoded_b, reference_b)`. Each decoded vector must match its own reference length. The methods may have different message lengths.

The comparison uses integer cross products of matching bit counts and message lengths. Higher accuracy means earlier embedding. The decision is `A->B`, `B->A`, or `None` for a tie (`null` in JSON). Strict order accuracy counts ties and reversed orders as errors. The [legacy evaluation](evaluation.md) uses reference residuals and a separate scoring rule.
