<p align="center">
  <img src="docs/assets/markorder.svg" alt="MarkOrder" width="100%">
</p>

<p align="center"><strong>One Image, Two Watermarks -- Who Watermarked It First?</strong></p>

<p align="center">
  <a href="#quick-start"><img src="docs/assets/start.svg" alt="" width="24" align="absmiddle">&nbsp;<strong>Quick&nbsp;start</strong></a>&emsp;
  <a href="https://pypi.org/project/markorder/"><img src="docs/assets/package.svg" alt="" width="24" align="absmiddle">&nbsp;<strong>PyPI</strong></a>&emsp;
  <a href="https://github.com/charles335cs/MarkOrder/releases/latest"><img src="docs/assets/weights.svg" alt="" width="24" align="absmiddle">&nbsp;<strong>Model&nbsp;weights</strong></a>&emsp;
  <a href="docs/order.md#python-api"><img src="docs/assets/code.svg" alt="" width="24" align="absmiddle">&nbsp;<strong>Python&nbsp;API</strong></a>&emsp;
  <a href="README.zh-CN.md"><img src="docs/assets/language.svg" alt="" width="24" align="absmiddle">&nbsp;<strong>简体中文</strong></a>
</p>

## <img src="docs/assets/problem.svg" alt="" align="absmiddle" width="34">The problem

Alice publishes a photo with watermark A. Bob adds watermark B and reposts the photo. Decoding the repost reveals both watermarks, but their **embedding order** remains unclear.

<p align="center">
  <a href="docs/assets/introduction.png"><img src="docs/assets/introduction.png" width="100%" alt="Alice embeds a blue droplet watermark in a kingfisher photo. Bob downloads it, adds a red flower watermark and reposts it. Both watermarks decode successfully."></a>
</p>

**MarkOrder** estimates the residual left by the second watermark and subtracts it once from a **256 × 256 RGB image**. To infer the order, run both candidate decoders on the reconstructed image and compare each result with its reference bits.

## <img src="docs/assets/pipeline-icon.svg" alt="" align="absmiddle" width="34">Pipeline

The direction and interaction branches guide residual estimation. Both decoders operate on the same intermediate image.

<p align="center">
  <a href="docs/assets/pipeline.png"><img src="docs/assets/pipeline.png" width="100%" alt="MarkOrder combines DINOv3 features and pixel cues through cross-attention. Local contrast, statistical features and asymmetric interaction analysis guide the second residual estimate. Decoders A and B then score the intermediate image."></a>
</p>

<p align="center">
  <a href="docs/assets/pipeline.pdf">Vector PDF</a> &nbsp;·&nbsp; <a href="docs/order.md">How to infer the order</a>
</p>

## <img src="docs/assets/run.svg" alt="" align="absmiddle" width="34">Quick start

Use Python 3.10 or later. Install a compatible PyTorch build for CPU or a CUDA device with bfloat16 support. Run these commands from a new checkout.

```bash
git clone https://github.com/charles335cs/MarkOrder.git
cd MarkOrder
python -m pip install -r requirements.txt
python -m markorder download --model order
python -m markorder reconstruct --image examples/test/monarch-1.png --output runs/monarch
```

Open `runs/monarch/intermediate.png` to inspect the reconstruction. To process all six samples, use `--manifest examples/test.csv` in place of `--image` and choose a fresh output directory.

### Infer the embedding order

Supply the two watermark decoders through the [Python interface](docs/order.md#python-api). **Reference messages are optional for each watermark.** Pass the original embedded message when available. If you omit it or pass `None` or `""`, MarkOrder uses that watermark's decoder on the original doubly watermarked image to obtain its reference.

```python
from markorder import load_order_model

model = load_order_model()
path = "examples/test/monarch-1.png"

# Without either message
result = model.predict_order(path, decode_a, decode_b)

# With both original messages, use this call instead
# result = model.predict_order(path, decode_a, message_a, decode_b, message_b)
print(result.order)
```

You can also supply just one message. Both decoders read the same reconstructed image, and the watermark with higher bit accuracy against its own reference is predicted to have been embedded first. The checkpoint runs offline once installed.

[Inference guide](docs/order.md) · [Model weights and checksums](weights/README.md) · [Evaluation protocol](benchmarks/README.md)

## <img src="docs/assets/results.svg" alt="" align="absmiddle" width="34">Generalization on COCO and DIV2K

We evaluated the released order model on **13 watermarking methods**. Each of the 78 pairs was tested in both directions on the same **2,048 COCO test2017 images** or **900 DIV2K images** per direction. Seen and unseen refer to watermarking methods. The results below use the original embedded messages as references.

| Method pairs | Pairs | COCO Acc. ↑ | Gap (pp) ↓ | AUROC ↑ | DIV2K Acc. ↑ | Gap (pp) ↓ | AUROC ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seen–Seen | 45 | 91.21% | 5.83 | 0.9513 | 88.84% | 8.55 | 0.9334 |
| Seen–Unseen | 30 | 68.24% | 57.09 | 0.7534 | 66.62% | 57.20 | 0.7315 |
| Unseen–Unseen | 3 | 55.88% | 45.26 | 0.5672 | 52.54% | 41.30 | 0.5330 |

Order accuracy measures how often the first watermark has higher bit accuracy on the reconstructed image. Gap is the mean absolute difference between the two directions of each pair. AUROC is averaged across pairs.

Run `python -m benchmarks.evaluate` from the repository root with NumPy to recompute the table from the published per-image bit counts.

[Protocol and data](benchmarks/README.md) · [COCO heatmap](benchmarks/coco/heatmap.png) · [DIV2K heatmap](benchmarks/div2k/heatmap.png) · [COCO pairs](benchmarks/coco/pairs.csv) · [DIV2K pairs](benchmarks/div2k/pairs.csv)

## <img src="docs/assets/robustness.svg" alt="" align="absmiddle" width="34">Robustness

For pairs of seen watermarking methods, MarkOrder shows robustness to **JPEG compression, resizing and center cropping** applied between the two embeddings.

| JPEG compression | Resizing | Center cropping |
| :---: | :---: | :---: |
| [![Monarch butterfly, compressed between embeddings](examples/robustness/monarch-jpeg50-between.png)](examples/robustness/monarch-jpeg50-between.png) | [![Lighthouse, resized between embeddings](examples/robustness/lighthouse-resize50-between.png)](examples/robustness/lighthouse-resize50-between.png) | [![Fox, center-cropped between embeddings](examples/robustness/fox-crop70-between.png)](examples/robustness/fox-crop70-between.png) |

[Test code](benchmarks/robustness.py) · [Run the benchmark](benchmarks/README.md#robustness) · [Example inputs](examples/robustness)

## <img src="docs/assets/samples.svg" alt="" align="absmiddle" width="34">Qualitative results

<p align="center">
  <a href="docs/assets/figure-7.png"><img src="docs/assets/figure-7.png" width="100%" alt="Figure 7. COCO and DIV2K examples grouped by seen and unseen methods. Adjacent columns show the same image with the two watermarks embedded in opposite orders."></a>
</p>

**Figure 7.** For each embedding order, the figure compares the true and predicted residuals of the second watermark on (a) COCO and (b) DIV2K. The bottom rows show both decoders’ bit accuracies (%) on the reconstructed image and the predicted order.

<p align="center">
  <a href="docs/assets/figure-7.pdf">Vector PDF</a> &nbsp;·&nbsp; <a href="docs/assets/figure-7.png">Full-resolution PNG</a>
</p>
