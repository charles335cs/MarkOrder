# Infer the embedding order

[English](../README.md) · [中文](../README.zh-CN.md) · [Weights](../weights/README.md)

MarkOrder uses a single checkpoint to reconstruct the intermediate image for all pairs of watermark methods. Reconstruction needs only the final image. To infer the order, supply both watermark decoders. The original embedded messages are optional.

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

Pass each decoder as a callable that accepts one `uint8` NumPy array of shape `(256, 256, 3)` in RGB order and returns a one-dimensional sequence of bits. A wrapper can handle decoder-specific preprocessing, keys or thresholds.

Choose the reference independently for each watermark. When you provide the original embedded bits, MarkOrder uses them directly. If you omit a message or pass `None`, a blank string or an empty one-dimensional vector, MarkOrder runs the corresponding decoder on the original doubly watermarked image to obtain that reference. A nonempty vector of all zeros is a valid message.

```python
from markorder import download_weights, load_order_model

model = load_order_model(download_weights(model="order"), device="auto")

# Only A's message is known. Decode B's reference from the input image.
result = model.predict_order(
    path, decoder_a=decode_a, decoder_b=decode_b, reference_a=message_a
)
print(result.order, result.accuracy_a, result.accuracy_b)
```

The positional form supports all four cases.

| Available messages | Call |
| --- | --- |
| Both | `model.predict_order(path, decode_a, message_a, decode_b, message_b)` |
| A only | `model.predict_order(path, decode_a, message_a, decode_b, None)` |
| B only | `model.predict_order(path, decode_a, None, decode_b, message_b)` |
| Neither | `model.predict_order(path, decode_a, decode_b)` |

In every case, both decoders receive independent copies of the same reconstructed image. MarkOrder compares each decoded message with its own reference and predicts that the watermark with higher bit accuracy was embedded first. Nonempty references must be binary and match their respective decoder output lengths.

To use only the reconstruction step with tensors, supply a uint8 RGB batch in B × 3 × 256 × 256 order. The output has the same shape and dtype.

```python
from markorder.images import read_rgb

rgb = read_rgb("examples/test/monarch-1.png").contiguous()[None]
mid = model.reconstruct(rgb.to(model.profile.device))
```

The model computes `(input.float() - second).round().clamp(0, 255)` and converts the result to uint8. For numerical comparisons with the CLI, use one image per call and the same hardware. The CLI disables TF32. Numerical differences between devices can change pixels close to a rounding boundary.

## Compare external decoder results

The `compare` command takes bits only. Save the decoder outputs from `intermediate.png` as `decoded_a` and `decoded_b` in `bits.json`. Supply known messages as `reference_a` and `reference_b`. For any missing, null or blank reference, run that decoder on the original doubly watermarked image and include its output as `coexisting_a` or `coexisting_b`. A supplied reference takes precedence.

This example uses A's original message and B's decoded reference.

```json
{
  "decoded_a": "1101",
  "reference_a": "1100",
  "decoded_b": "01",
  "coexisting_b": "00"
}
```

```sh
python -m markorder compare --bits bits.json
```

The example gives `A->B`. The low-level function `markorder.compare_bits(decoded_a, reference_a, decoded_b, reference_b)` expects both references to be resolved before comparison. Each decoded vector must match its own reference length. The methods may have different message lengths.

The comparison uses integer cross products of matching bit counts and message lengths. Higher accuracy means earlier embedding. The [COCO and DIV2K benchmarks](../benchmarks/README.md) score a sample as correct when the first watermark has higher bit accuracy than the second.
