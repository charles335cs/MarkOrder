# Original residual benchmark

This page documents the original `infer` command and cosine scoring protocol. For the current model, see [intermediate reconstruction and decoder-based order inference](order.md).

[English](../README.md) · [中文](../README.zh-CN.md) · [Examples](../examples/README.md) · [Weights](../weights/README.md)

## What the model estimates

Let $X$ be the original photograph, $M$ the image after embedding the first watermark and $Y$ the final image after both embeddings. Only $Y$ enters MarkOrder.

The decoder estimates the total residual $C$. The local and statistical branches give two estimates of the direction of the difference between the embedding changes. The mixing weight $\alpha$ depends on the input's feature statistics. It controls interpolation and has no interpretation as the probability of correct ordering.

After projection and scaling, the difference field $\Delta$ gives the two outputs

$$
\hat r_1 = (C - \Delta)/2, \qquad \hat r_2 = (C + \Delta)/2.
$$

The two estimates share $C$ and can look almost identical. The model fixes the RMS of the difference to 0.09 times that of $C$ for nondegenerate fields. These fields provide an ordering signal. Visual resemblance alone does not establish accurate recovery of either true residual. The model does not identify a watermark algorithm, extract a payload, or establish ownership.

## Input and output

Use an 8-bit RGB image at exactly 256 × 256 pixels, preferably a lossless PNG. Resizing, clipping, palette conversion and JPEG recompression can change the features used by the model. The loader checks the decoded mode and dimensions and performs no automatic resizing. Use a new output directory for each run.

~~~bash
python -m markorder download --model legacy
python infer.py --image examples/test/monarch-1.png --output runs/monarch --device cpu
~~~

Each output folder contains the following files.

| File | Meaning |
| :--- | :--- |
| `residuals.npz` | Arrays `first` and `second` in spatial order H × W × RGB, float32, in signed 8-bit pixel units |
| `first.png` and `second.png` | Display maps of the two estimated residual magnitudes with one shared color range per pair |

For display we average absolute values across channels, apply a 3 × 3 average pool and take the square root. The two fields share the 1.2 and 99 percentiles as color limits. Evaluate the signed arrays, since a heatmap loses both sign and channel information.

## Python API

The file interface uses the same input checks as the CLI. Download the checkpoint once and reuse the model for multiple images.

~~~python
from markorder import download_weights, load_model

model = load_model(download_weights(), device="auto")
first, second = model.predict("examples/test/monarch-1.png")
assert first.shape == second.shape == (3, 256, 256)
~~~

For tensor batches, use the lower-level interface.

~~~python
from pathlib import Path
import torch
from markorder import load_model
from markorder.images import read_rgb

model = load_model(device="cpu")
image = read_rgb(Path("examples/test/monarch-1.png"))
pair = model(image.unsqueeze(0))
assert pair.shape == (1, 2, 3, 256, 256)
assert pair.dtype == torch.float32
first, second = pair[0]
~~~

The tensor API accepts uint8 RGB batches in B × 3 × 256 × 256 layout. Put the input on the same device as the model. The CLI processes one image at a time. It disables TF32 and uses bfloat16 autocasting in the CUDA encoder and decoder. Numerical differences near a tie can change the sign of the assignment margin.

## Score a new set

For inference only, prepare a CSV with `id,image` columns and a unique ID per row. To measure accuracy, include the two additional reference columns below. File paths are relative to the CSV. The inference command reads only the ID and final image path.

~~~csv
id,image,original,intermediate
sample01,final/01.png,clean/01.png,once/01.png
~~~

~~~bash
python infer.py --manifest my_data.csv --output runs/custom
python evaluate.py --manifest my_data.csv --predictions runs/custom
~~~

For each row, compute $r_1=M-X$ and $r_2=Y-M$ in floating point. For flattened RGB arrays, let $s$ be cosine similarity. The assignment margin is

$$
m = \frac{s(\hat r_1,r_1)+s(\hat r_2,r_2)-s(\hat r_1,r_2)-s(\hat r_2,r_1)}{2}.
$$

The evaluator uses float32 mean products and floors the mean square at $10^{-12}$ before normalization. A positive margin receives one point, an exact tie receives half a point and a negative margin receives zero. Order accuracy is the mean credit over final images. A single unlabelled image is sufficient to estimate the two fields. Scoring their order requires the references.

The benchmark computed predictions one at a time and scored batches of 32 on CUDA. The scoring script follows this convention and uses the remaining rows for the last partial batch. Changing the reduction shape or device can shift a nearly zero margin by a few float32 rounding units, occasionally changing a decision.

## Benchmark

The two groups use the same 512 held-out COCO test2017 photographs. Each photograph was center-cropped and resized to 256 × 256 before watermarking. The two orders of a pair share the host and each method's message. All final images are scored without filtering on decoder success.

| Group | Methods | Unordered pairs | Final images |
| :--- | :--- | ---: | ---: |
| Both seen | CIN, RivaGan, SepMark, StegaStamp, TrustMark, WatermarkAnything | 15 | 15,360 |
| Both unseen | DWTDCT, MBRS, Robust-Wide, VINE | 6 | 6,144 |

“Seen” refers to the watermarking methods. All 512 host images were held out. Neither group tests a mixed seen/unseen pair. A single checkpoint serves both groups without switching by method. The two directions can have different accuracies.

The [per-image CSV](../results/per_image.csv) stores a local host index, the actual order for evaluation and the signed margin. The [benchmark CSV](../results/benchmark.csv) summarizes the same records. The following commands recompute metrics from these records without downloading the original benchmark images or the model.

~~~bash
python tools/summarize.py
python tools/summarize.py --by pair
python tools/summarize.py --by direction
~~~

The public sample gallery is separate from this benchmark. Full-image reruns would require the original image triplets. This release includes only the aggregate measurements and per-image margins for the benchmark.
