# Public examples

[English](../README.md) · [中文](../README.zh-CN.md) · [Sample manifest](test.csv) · [Evaluation protocol](../docs/evaluation.md)

Each photograph appears twice. The two versions reverse the embedding order and reuse the same payload for each method. The order in this table is recorded ground truth. MarkOrder receives only the final image. Each heatmap visualizes the magnitude of an estimated RGB residual.

| ID | Actual order | Input | First residual | Second residual |
| :--- | :--- | :---: | :---: | :---: |
| monarch-1 | SepMark → TrustMark | <img src="test/monarch-1.png" width="172" alt="monarch-1 final"> | <img src="reference/monarch-1/first.png" width="172" alt="monarch-1 first"> | <img src="reference/monarch-1/second.png" width="172" alt="monarch-1 second"> |
| monarch-2 | TrustMark → SepMark | <img src="test/monarch-2.png" width="172" alt="monarch-2 final"> | <img src="reference/monarch-2/first.png" width="172" alt="monarch-2 first"> | <img src="reference/monarch-2/second.png" width="172" alt="monarch-2 second"> |
| lighthouse-1 | MBRS → DWTDCT | <img src="test/lighthouse-1.png" width="172" alt="lighthouse-1 final"> | <img src="reference/lighthouse-1/first.png" width="172" alt="lighthouse-1 first"> | <img src="reference/lighthouse-1/second.png" width="172" alt="lighthouse-1 second"> |
| lighthouse-2 | DWTDCT → MBRS | <img src="test/lighthouse-2.png" width="172" alt="lighthouse-2 final"> | <img src="reference/lighthouse-2/first.png" width="172" alt="lighthouse-2 first"> | <img src="reference/lighthouse-2/second.png" width="172" alt="lighthouse-2 second"> |
| fox-1 | RivaGan → SepMark | <img src="test/fox-1.png" width="172" alt="fox-1 final"> | <img src="reference/fox-1/first.png" width="172" alt="fox-1 first"> | <img src="reference/fox-1/second.png" width="172" alt="fox-1 second"> |
| fox-2 | SepMark → RivaGan | <img src="test/fox-2.png" width="172" alt="fox-2 final"> | <img src="reference/fox-2/first.png" width="172" alt="fox-2 first"> | <img src="reference/fox-2/second.png" width="172" alt="fox-2 second"> |

These six images illustrate the workflow and do not form the benchmark reported in the main results table.

## Files and attribution

- [test](test) holds the final double-watermarked PNGs.
- [original](original) and [intermediate](intermediate) hold reference frames for scoring.
- [reference](reference) holds the CPU preview maps. The signed outputs are generated locally with `infer.py`.

The source photographs were cropped and resized to 256 × 256 pixels. Each pair uses the same crop in both directions.

- **Monarch** — [Monarch butterfly on butterflyweed](https://commons.wikimedia.org/wiki/File:Monarch_butterfly_insect_on_butterflyweed_flower.jpg) by Laura Perlick, U.S. Fish and Wildlife Service. Public domain.
- **Lighthouse** — [Portland Head Lighthouse](https://commons.wikimedia.org/wiki/File:Portland_Head_Lighthouse_at_a_distance.jpg) by BorealFox. CC0.
- **Fox** — [Hunting fox near Hayden Valley](https://commons.wikimedia.org/wiki/File:Hunting_fox_near_Hayden_Valley_%280e62f15a-8b6f-4cbd-98be-00ba36f3000e%29.jpg) by Neal Herbert, U.S. National Park Service. Public domain.

The watermarking implementations used to make these fixtures are external to this repository. Their encoders and decoders are unnecessary for running the examples.
