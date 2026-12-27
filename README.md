<p align="center">
  <img src="docs/assets/markorder.svg" alt="MarkOrder" width="100%">
</p>

<p align="center"><strong>Which watermark was embedded first?</strong></p>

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

For an order decision, supply your two decoders and reference messages through [the Python interface](docs/order.md#python-api). The higher bit accuracy identifies the earlier watermark. The checkpoint runs offline once installed.

[Inference guide](docs/order.md) · [Model weights and checksums](weights/README.md) · [Legacy benchmark](docs/evaluation.md)

## <img src="docs/assets/results.svg" alt="" align="absmiddle" width="34">Generalization on COCO and DIV2K

We evaluated the released order model on **13 watermarking methods**. Each of the 78 pairs was tested in both directions on the same **2,048 COCO test2017 images** or **900 DIV2K images** per direction. Seen and unseen refer to watermarking methods.

| Method pairs | Pairs | COCO Acc. ↑ | Gap (pp) ↓ | AUROC ↑ | DIV2K Acc. ↑ | Gap (pp) ↓ | AUROC ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seen–Seen | 45 | 91.21% | 5.83 | 0.9513 | 88.84% | 8.55 | 0.9334 |
| Seen–Unseen | 30 | 68.24% | 57.09 | 0.7534 | 66.62% | 57.20 | 0.7315 |
| Unseen–Unseen | 3 | 55.88% | 45.26 | 0.5672 | 52.54% | 41.30 | 0.5330 |
| **All** | **78** | **81.02%** | **27.06** | **0.8604** | **78.90%** | **28.52** | **0.8403** |

Order accuracy measures how often the first watermark has higher bit accuracy on the reconstructed image. Gap is the mean absolute difference between the two directions of each pair. AUROC is averaged across pairs.

Run `python -m benchmarks.evaluate` from the repository root with NumPy to recompute the table from the published per-image bit counts.

[Protocol and data](benchmarks/README.md) · [COCO heatmap](benchmarks/coco/heatmap.png) · [DIV2K heatmap](benchmarks/div2k/heatmap.png) · [COCO pairs](benchmarks/coco/pairs.csv) · [DIV2K pairs](benchmarks/div2k/pairs.csv)

## <img src="docs/assets/samples.svg" alt="" align="absmiddle" width="34">Visual samples from the original residual benchmark

The examples and scores below use the original checkpoint and reference residuals. See the [original evaluation protocol](docs/evaluation.md) for the cosine similarity metric.

| Example&numsp;&numsp;&numsp;&numsp;&numsp; | Input image | First residual | Second residual | Residual change |
| :--- | :---: | :---: | :---: | :---: |
| **monarch-1** | <img src="examples/test/monarch-1.png" width="160" alt="Final image · monarch-1"> | <img src="examples/reference/monarch-1/first.png" width="160" alt="First residual · monarch-1"> | <img src="examples/reference/monarch-1/second.png" width="160" alt="Second residual · monarch-1"> | <img src="examples/reference/monarch-1/change.png" width="160" alt="Residual change · monarch-1"> |
| **lighthouse-1** | <img src="examples/test/lighthouse-1.png" width="160" alt="Final image · lighthouse-1"> | <img src="examples/reference/lighthouse-1/first.png" width="160" alt="First residual · lighthouse-1"> | <img src="examples/reference/lighthouse-1/second.png" width="160" alt="Second residual · lighthouse-1"> | <img src="examples/reference/lighthouse-1/change.png" width="160" alt="Residual change · lighthouse-1"> |
| **fox-1** | <img src="examples/test/fox-1.png" width="160" alt="Final image · fox-1"> | <img src="examples/reference/fox-1/first.png" width="160" alt="First residual · fox-1"> | <img src="examples/reference/fox-1/second.png" width="160" alt="Second residual · fox-1"> | <img src="examples/reference/fox-1/change.png" width="160" alt="Residual change · fox-1"> |

The first two maps share a color scale. **Residual change** shows the mean absolute RGB difference between the two predictions. Each change map has its own scale. Brighter areas show larger differences.

[View all six examples and their embedding orders](examples/README.md) · [Sample CSV](examples/test.csv) · [Reference maps](examples/reference)

## <img src="docs/assets/results.svg" alt="" align="absmiddle" width="34">Original residual benchmark

We tested both embedding orders for each pair on the same 512 COCO test2017 photographs. One checkpoint handles all 21 pairs. The public examples above are separate from this benchmark.

| Watermark methods | Pairs | Test images | Order accuracy ↑ |
| :--- | ---: | ---: | :--- |
| Both seen | 15 | 15,360 | <img src="docs/assets/seen.svg" alt="" width="150">&ensp; **92.90%** |
| Both unseen | 6 | 6,144 | <img src="docs/assets/unseen.svg" alt="" width="150">&ensp; **72.14%** |

“Seen” and “unseen” refer to watermarking methods. All 512 test images were held out.

<details>
<summary><strong>Watermarking methods and scoring</strong></summary>

- **Seen** — CIN, RivaGan, SepMark, StegaStamp, TrustMark, WatermarkAnything
- **Unseen** — DWTDCT, MBRS, Robust-Wide, VINE

The evaluator compares the signed residuals with the actual RGB changes using mean cosine similarity. Accuracy can vary with the embedding direction. The model does not identify the watermarking methods.

</details>

[Benchmark CSV](results/benchmark.csv) · [Per-image margins](results/per_image.csv) · [Evaluation protocol](docs/evaluation.md)

### Run the original residual benchmark

Use Python 3.10 or newer and a compatible PyTorch build. Inference runs on CPU or a CUDA device with bfloat16 support.

```bash
python -m pip install .
markorder download --model legacy
markorder infer --image photo.png --output runs/photo
```

Replace `photo.png` with a native **256 × 256 RGB** image, preferably a lossless PNG. Choose a new output folder for each run. Use `--device cpu` to force CPU inference.

The [model archive](https://github.com/charles335cs/MarkOrder/releases/tag/weights) includes the DINOv3 ViT-B/16 backbone. After the first verified download, inference works offline. [Checkpoint paths and offline installation](weights/README.md)

<details>
<summary><strong>Read the outputs in Python</strong></summary>

Open `first.png` and `second.png` to inspect the two heatmaps. For numerical comparisons, use the signed float32 arrays in `residuals.npz`. Each has shape `(256, 256, 3)` in RGB pixel units.

```python
import numpy as np

with np.load("runs/photo/residuals.npz") as data:
    first, second = data["first"], data["second"]
    change = np.abs(second - first).mean(axis=-1)
```

You can also [load the model in Python](docs/evaluation.md#python-api) and call `model.predict("photo.png")` directly.

</details>

<details>
<summary><strong>Run the six examples from source</strong></summary>

```bash
git clone https://github.com/charles335cs/MarkOrder.git
cd MarkOrder
python -m pip install -r requirements.txt
python tools/download_weights.py
python infer.py --image examples/test/monarch-1.png --output runs/first
python infer.py --manifest examples/test.csv --output runs/gallery
python evaluate.py --predictions runs/gallery
```

Run `python -m pip install .` from the project root to install the CLI from source. Reuse an existing checkpoint by setting `MARKORDER_WEIGHTS` to its absolute path or passing `--weights` to inference.

</details>

<details>
<summary><strong>Reproduce the benchmark summaries</strong></summary>

From the repository root, run these commands to summarize the published per-image margins.

```bash
python tools/summarize.py
python tools/summarize.py --by pair
python tools/summarize.py --by direction
```

Scoring new predictions requires the original and intermediate images. See the [custom manifest format](docs/evaluation.md#score-a-new-set).

</details>
