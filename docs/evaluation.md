# Evaluating MarkOrder

The [COCO and DIV2K evaluation](../benchmarks/README.md) covers 13 watermarking methods and 78 pairs. Each pair is evaluated in both embedding orders.

## Reproduce the results

Run the following from the repository root with NumPy installed.

~~~sh
python -m benchmarks.evaluate
python -m benchmarks.evaluate --output runs/recomputed
~~~

The first command prints order accuracy, order gap and AUROC. The second also saves the summary, pair table and directional matrix for each dataset. These commands use the archived per-image bit counts.

| Dataset | Images per direction | Summary | Method pairs | Directional matrix |
| --- | ---: | --- | --- | --- |
| COCO test2017 | 2,048 | [Summary](../benchmarks/coco/summary.csv) | [Pairs](../benchmarks/coco/pairs.csv) | [Matrix](../benchmarks/coco/matrix.csv) |
| DIV2K | 900 | [Summary](../benchmarks/div2k/summary.csv) | [Pairs](../benchmarks/div2k/pairs.csv) | [Matrix](../benchmarks/div2k/matrix.csv) |

## Run on images

For a single image, use the [Python interface](order.md#python-api) with both decoders and any known embedded messages. Missing references are decoded from the original doubly watermarked image. For new benchmark runs, see the [manifests and codec interface](../benchmarks/README.md#run-on-original-images).
