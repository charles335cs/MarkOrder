# MarkOrder

MarkOrder estimates the residual of the second watermark in a 256 × 256 RGB image. It subtracts that residual once to reconstruct the image after the first embedding.

[GitHub](https://github.com/charles335cs/MarkOrder) · [Python API](https://github.com/charles335cs/MarkOrder/blob/main/docs/order.md) · [COCO and DIV2K results](https://github.com/charles335cs/MarkOrder/tree/main/benchmarks)

## Reconstruct an image

Use Python 3.10 or later with a compatible [PyTorch build](https://pytorch.org/get-started/locally/). Supply a lossless 256 × 256 RGB image at its original resolution and choose a new output directory.

~~~sh
python -m pip install markorder
markorder download --model order
markorder verify --model order
markorder reconstruct --image photo.png --output runs/photo
~~~

Open `runs/photo/intermediate.png` to inspect the reconstruction. The installer verifies the archive and checkpoint. After installation, inference works offline.

## Determine the embedding order

Run both candidate watermark decoders on the same reconstructed image. Compare the decoded bits with each watermark's reference message. The higher bit accuracy identifies the earlier watermark.

~~~python
from markorder import load_order_model

model = load_order_model(device="auto")

def infer(path, decode_a, decode_b, message_a=None, message_b=None):
    return model.predict_order(path, decode_a, message_a, decode_b, message_b)
~~~

Each decoder accepts a uint8 RGB array shaped `(256, 256, 3)` and returns a one-dimensional binary vector. Supply each original embedded message if known. For each omitted or blank message, MarkOrder decodes the corresponding reference from the original doubly watermarked image.

MarkOrder uses DINOv3. The package and checkpoint archive include the [DINOv3 license](https://github.com/charles335cs/MarkOrder/blob/main/LICENSES/DINOv3.md).
