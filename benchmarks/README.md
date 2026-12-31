# Generalization across watermarking methods

The [MarkOrder reconstruction checkpoint](../weights/README.md) produces one intermediate image from the doubly watermarked RGB image. Both decoders read the same reconstruction. The model and evaluation rule are fixed across the two datasets.

| Dataset | Covers per direction | Directions | Predictions | Data |
| --- | ---: | ---: | ---: | --- |
| COCO test2017 | 2,048 | 156 | 319,488 | [Images](coco/images.csv) · [Match counts](coco/counts.npz) · [Summary](coco/summary.csv) · [Pairs](coco/pairs.csv) · [Matrix](coco/matrix.csv) |
| DIV2K | 900 | 156 | 140,400 | [Images](div2k/images.csv) · [Match counts](div2k/counts.npz) · [Summary](div2k/summary.csv) · [Pairs](div2k/pairs.csv) · [Matrix](div2k/matrix.csv) |

## Recompute the published results

From the repository root, use Python 3.10 or later and NumPy 1.26 or later. The archived counts are sufficient to reproduce the tables offline.

```bash
python -m benchmarks.evaluate
python -m benchmarks.evaluate --output runs/recomputed
```

The first command prints the group metrics. The second also writes the three CSV tables for each dataset. Add `--dataset coco` or `--dataset div2k` to select one. The [evaluation code](evaluate.py) checks the image IDs, method order, dimensions and message lengths before scoring.

The archived results use the original embedded messages as references. Each archived `counts.npz` contains three arrays accessible with `numpy.load(path, allow_pickle=False)`.

| Array | Shape | Meaning |
| --- | --- | --- |
| `ids` | `(N,)` | Cover IDs in manifest order, including leading zeros |
| `orders` | `(156, 2)` | First and second embedding methods in each direction |
| `matches` | `(156, 2, N)` | Integer counts of matching decoded bits for the first and second methods on each reconstructed image |

For example, to inspect the two directional accuracies of CIN and VINE, look up the same pair in the [COCO pair table](coco/pairs.csv). The `AB_pct` column is CIN followed by VINE. The `BA_pct` column is VINE followed by CIN. Matrix rows name the first embedding and columns name the second.

### COCO test2017

[![COCO order accuracy in both directions for all 78 pairs](coco/heatmap.png)](coco/heatmap.png)

### DIV2K

[![DIV2K order accuracy in both directions for all 78 pairs](div2k/heatmap.png)](div2k/heatmap.png)

## Evaluation protocol

The 10 seen methods are CIN, VINE, WAM (Watermark Anything), MBRS, SepMark, RivaGAN, TrustMark, DWT-DCT, StegaStamp and Robust-Wide. The three unseen methods are SSL (SSL Watermarking), HiDDeN and InvisMark. This gives 45 seen–seen, 30 seen–unseen and 3 unseen–unseen pairs.

We use the same covers for both directions of every pair. COCO pools three disjoint blocks of 512, 512 and 1,024 images. DIV2K pools all 800 training images and 100 validation images, both used only for evaluation. All reported metrics are computed from the pooled image records.

For each method, bit accuracy is the number of matching bits divided by its own message length. The evaluator uses integer cross multiplication to compare different message lengths exactly.

- **Order Acc.** is the percentage of all samples where the first watermark has higher bit accuracy than the second.
- **Order Gap** is the absolute difference between the two directional accuracies for each pair, averaged over pairs in percentage points.
- **AUROC** uses the score $s = \mathrm{Acc}_A - \mathrm{Acc}_B$ with a fixed method assignment. $A \rightarrow B$ is the positive class. For $B \rightarrow A$ the first-minus-second margin is negated to keep the score in the same orientation. We integrate each pair's ROC separately and average across pairs.

The overall rows include all 78 pairs with equal weight.

## Run on original images

For new inference, obtain the images from the dataset providers, install the [project dependencies](../requirements.txt) and supply your own watermark encoders, decoders and their weights. The repository includes the image manifests and evaluation records.

The image roots should contain `test2017/*.jpg` for COCO and `DIV2K_train_HR/*.png` and `DIV2K_valid_HR/*.png` for DIV2K. The runner converts each image to RGB, applies Pillow `ImageOps.fit` with a centered 256 × 256 crop and Lanczos resampling, and checks the SHA-256 of the channel-first uint8 pixels against the manifest.

Provide an importable adapter module with two functions. The example commands use the module name `my_codecs`.

| Function | Inputs | Return value |
| --- | --- | --- |
| `encode(method, images, bits)` | Method name, RGB batch, binary payloads | RGB batch of the same shape and type |
| `decode(method, images)` | Method name, doubly watermarked or reconstructed RGB batch | Binary array shaped `(batch, message_length)` |

RGB batches are uint8 NumPy arrays shaped `(batch, 256, 256, 3)`. Method names, payload lengths and synthetic message seeds are listed in [protocol.py](protocol.py). Each method reuses a bank of 512 messages in manifest order. DIV2K image 0801 continues at zero-based message index 288. The [embedding seeds](embedding_seeds.csv) specify the input in each row and the method applied to it in each column.

```bash
python -m markorder download --model order
python -m benchmarks.run --dataset coco --images /data/coco --adapters my_codecs --output runs/new
python -m benchmarks.run --dataset div2k --images /data/div2k --adapters my_codecs --output runs/new
python -m benchmarks.evaluate --input runs/new
```

The runner uses the original messages as references by default (`--reference embedded`). Add `--reference coexisting` to a `benchmarks.run` command to decode both references from each doubly watermarked image. In both modes the same payloads are used for embedding and both watermarks are scored on the same reconstructed image.

Each run creates a new dataset subdirectory containing `counts.npz` and the three CSV tables. New archives record the selected mode in an additional `reference` field. The [runner](run.py) uses one MarkOrder forward pass per image. External codec implementations, settings, checkpoints and numerical precision can affect fresh inference. Use the archived counts for exact reproduction of the published tables.

## Robustness

The [sample inputs](../examples/robustness/inputs.csv) use the [public example photographs](../examples/README.md#files-and-attribution). With the order weights installed, run this command from the repository root to reconstruct the intermediate images without external codecs.

```bash
python -m markorder reconstruct --manifest examples/robustness/inputs.csv --output runs/robustness-examples
```

For the [order benchmark](robustness.py), supply the [codec adapter and image root](#run-on-original-images) described above. Replace `my_codecs` with your adapter module.

```bash
python -m pip install opencv-python-headless
python -m benchmarks.robustness --images /data/coco --adapters my_codecs --setting between --output runs/robustness
```

The default `between` applies one transform to the first watermarked image before embedding the second watermark. Use `--setting after` to transform the double-watermarked image or `--setting both` for a paired comparison. Both directions use the same covers, original messages and unmodified MarkOrder checkpoint.

- Select conditions with `--conditions jpeg70 resize75 crop80`. The suffix denotes JPEG quality, percentage of side length or percentage of area retained by a center crop. Resized and cropped inputs return to 256 × 256 with bicubic interpolation.
- Use `--methods MBRS DWT-DCT` to select a pair and `--limit N` to use the first N covers. Omitting these options uses all methods and the full COCO manifest.
- Add `--resume` to the same command to reuse completed directions. Keep the adapter and its weights unchanged. The runner writes match counts, `summary.csv` and `pairs.csv` to the local output directory.
