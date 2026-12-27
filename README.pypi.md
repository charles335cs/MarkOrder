# MarkOrder

MarkOrder reconstructs the intermediate image from one 256 × 256 RGB image. Run both candidate watermark decoders on that image and compare the decoded bits with their respective reference messages. The decoders and messages are external inputs. [Decoder API and scoring](https://github.com/charles335cs/MarkOrder/blob/main/docs/order.md)

~~~sh
markorder download --model order
markorder reconstruct --image photo.png --output runs/photo
~~~

Open `runs/photo/intermediate.png` to inspect the reconstruction. The [reconstruction checkpoint](https://github.com/charles335cs/MarkOrder/releases/latest) installs separately from the residual matching model.

## Residual matching benchmark

Estimate the two watermark residuals of a **single 256 × 256 RGB image**, in embedding order. You only need the final image. The first and second outputs represent estimated changes in RGB pixel values. The model does not identify the watermarking methods or decode messages.

[GitHub](https://github.com/charles335cs/MarkOrder) · [Examples](https://github.com/charles335cs/MarkOrder/blob/main/examples/README.md) · [中文说明](https://github.com/charles335cs/MarkOrder/blob/main/README.zh-CN.md)

## Install

Use Python 3.10 or newer. For GPU inference, install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) with CUDA and use a device with bfloat16 support. The default device selection falls back to CPU.

~~~sh
python -m pip install markorder
markorder download
markorder verify
~~~

The first download retrieves a [model archive](https://github.com/charles335cs/MarkOrder/releases/tag/weights) of about 339 MiB from GitHub. The installer checks the archive and the extracted checkpoint against their SHA-256 digests. Inference then works offline.

The installed package stores the checkpoint at `~/.cache/markorder/markorder.pt` by default. Set `XDG_CACHE_HOME` to change the cache directory or `MARKORDER_WEIGHTS` to choose a specific checkpoint file. For offline setup, use `markorder download --archive markorder-weights.zip`.

## Predict

Supply a lossless image at its original 256 × 256 resolution and choose a new output directory. Resizing or recompressing an image can alter the evidence.

~~~sh
markorder infer --image photo.png --output runs/photo
~~~

The output directory contains two heatmaps, `first.png` and `second.png`, and the numerical estimates in `residuals.npz`. The arrays named `first` and `second` each have shape `(256, 256, 3)` and dtype `float32`. Use the signed arrays for quantitative comparisons.

## Python

~~~python
from markorder import download_weights, load_model

weights = download_weights()  # Reuses the verified checkpoint.
model = load_model(weights, device="auto")
first, second = model.predict("photo.png")
print(first.shape, second.shape)
~~~

Each tensor has shape `(3, 256, 256)` and stays on the model device. Reuse the model for subsequent images. For batches, call the model with a uint8 tensor shaped `(B, 3, 256, 256)` to obtain `(B, 2, 3, 256, 256)` float32 values.

## Evaluate

A reference-based evaluation also needs the clean image and the image after the first embedding. Supply a CSV with `id,image,original,intermediate` columns. Paths are relative to the CSV. Only `id` and `image` are read for inference.

~~~sh
markorder infer --manifest pairs.csv --output runs/pairs
markorder evaluate --manifest pairs.csv --predictions runs/pairs
~~~

See the [scoring protocol](https://github.com/charles335cs/MarkOrder/blob/main/docs/evaluation.md) for assignment rules and limitations. Run `python -m markorder --help` to list all commands.

MarkOrder uses DINOv3. The package and the checkpoint archive include the [DINOv3 license](https://github.com/charles335cs/MarkOrder/blob/main/LICENSES/DINOv3.md).
