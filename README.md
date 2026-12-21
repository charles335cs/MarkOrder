<h1 align="center">MarkOrder</h1>

<p align="center"><strong>Estimating the embedding order of two watermarks from a single image</strong></p>

<p align="center">
  <a href="README.zh-CN.md">中文</a> ·
  <a href="#visual-samples">Visual samples</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="weights/README.md">Model weights</a> ·
  <a href="docs/evaluation.md">Python API</a>
</p>

Can we tell which watermark came first when both methods are unknown? **MarkOrder** estimates the signed RGB change from each embedding, in chronological order. The only input is the final **256 × 256 RGB image**. The model runs without algorithm names, original or intermediate images, payloads or watermark decoders.

On the same 512 photographs, order accuracy is **92.90%** when both watermarking methods were seen during training and **72.14%** when both were unseen. We measure order by comparing the predicted residuals with the true embedding changes. The model does not predict method names.

## Visual samples

| Example&numsp;&numsp;&numsp;&numsp;&numsp; | Input image | First residual | Second residual | Residual change |
| :--- | :---: | :---: | :---: | :---: |
| **monarch-1** | <img src="examples/test/monarch-1.png" width="160" alt="Final image · monarch-1"> | <img src="examples/reference/monarch-1/first.png" width="160" alt="First residual · monarch-1"> | <img src="examples/reference/monarch-1/second.png" width="160" alt="Second residual · monarch-1"> | <img src="examples/reference/monarch-1/change.png" width="160" alt="Residual change · monarch-1"> |
| **lighthouse-1** | <img src="examples/test/lighthouse-1.png" width="160" alt="Final image · lighthouse-1"> | <img src="examples/reference/lighthouse-1/first.png" width="160" alt="First residual · lighthouse-1"> | <img src="examples/reference/lighthouse-1/second.png" width="160" alt="Second residual · lighthouse-1"> | <img src="examples/reference/lighthouse-1/change.png" width="160" alt="Residual change · lighthouse-1"> |
| **fox-1** | <img src="examples/test/fox-1.png" width="160" alt="Final image · fox-1"> | <img src="examples/reference/fox-1/first.png" width="160" alt="First residual · fox-1"> | <img src="examples/reference/fox-1/second.png" width="160" alt="Second residual · fox-1"> | <img src="examples/reference/fox-1/change.png" width="160" alt="Residual change · fox-1"> |

The first two residual maps in each row share a color scale. **Residual change** shows the mean absolute difference between the two signed estimates across the RGB channels. Each change map has its own scale. Brighter areas show larger differences.

Scoring uses the signed RGB arrays. These examples are separate from the benchmark.

[All six examples and their recorded orders](examples/README.md) · [Sample manifest](examples/test.csv) · [Reference maps](examples/reference)

## Results

One checkpoint was evaluated on both orders of every pair. The same 512 COCO test2017 host images were held out from model development in both groups.

| Watermark methods | Pairs | Final images | Order accuracy ↑ |
| :--- | ---: | ---: | ---: |
| Both seen | 15 | 15,360 | **92.90%** |
| Both unseen | 6 | 6,144 | **72.14%** |

- **Seen** — CIN, RivaGan, SepMark, StegaStamp, TrustMark, WatermarkAnything
- **Unseen** — DWTDCT, MBRS, Robust-Wide, VINE

The evaluator compares the average cosine similarity of the two predicted residuals in the recorded order with the similarity after swapping them. An exact tie earns half a point. Accuracy can vary with the embedding direction.

[Benchmark CSV](results/benchmark.csv) · [Per-image margins](results/per_image.csv) · [Evaluation protocol](docs/evaluation.md)

## Quick start

Use Python 3.10+ and a PyTorch build for your device. Inference supports CPU and CUDA with bfloat16. The [model archive](https://github.com/charles335cs/MarkOrder/releases/tag/weights) includes the DINOv3 ViT-B/16 backbone. The installer downloads and verifies the archive once. Inference then works offline.

```bash
git clone https://github.com/charles335cs/MarkOrder.git
cd MarkOrder
python -m pip install -r requirements.txt
python tools/download_weights.py
python infer.py --image examples/test/monarch-1.png --output runs/first
```

Replace the example path with a native 256 × 256 RGB PNG. Choose a new output directory on each run. Add `--device cpu` to force CPU inference.

Open `runs/first/first.png` and `runs/first/second.png` for the visualizations. Read the signed float32 residuals in RGB pixel units from the NPZ file.

```python
import numpy as np

with np.load("runs/first/residuals.npz") as data:
    first, second = data["first"], data["second"]
    print(first.shape, second.shape)
```

### Install the command-line tool

To use MarkOrder outside this repository, run `python -m pip install .` from the project root. The installed commands accept paths to your own images and manifests.

```bash
markorder download
markorder infer --image photo.png --output runs/photo
```

If you already downloaded the checkpoint with the scripts above, pass its absolute path with `--weights` or set `MARKORDER_WEIGHTS` to reuse it. See [weight locations](weights/README.md) and the [Python API](docs/evaluation.md#python-api).

### Run the examples and inspect the benchmark

```bash
python infer.py --manifest examples/test.csv --output runs/gallery
python evaluate.py --predictions runs/gallery
python tools/summarize.py
python tools/summarize.py --by direction
```

The first two commands run and score the six examples. The remaining commands rebuild the benchmark summaries from the published margins. Only evaluation needs the original and intermediate images. See [Python inference and custom manifests](docs/evaluation.md) for details.
