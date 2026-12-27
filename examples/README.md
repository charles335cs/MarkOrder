# Public examples

[English](../README.md) · [中文](../README.zh-CN.md) · [Sample manifest](test.csv) · [Reconstruction guide](../docs/order.md)

Each photograph appears twice. The two versions reverse the embedding order and reuse the same payload for each method. The order in this table is recorded ground truth. MarkOrder receives only the final image.

| ID | Actual order | Input | First residual | Second residual | Residual change |
| :--- | :--- | :---: | :---: | :---: | :---: |
| monarch-1 | SepMark → TrustMark | <img src="test/monarch-1.png" width="144" alt="monarch-1 final"> | <img src="reference/monarch-1/first.png" width="144" alt="monarch-1 first"> | <img src="reference/monarch-1/second.png" width="144" alt="monarch-1 second"> | <img src="reference/monarch-1/change.png" width="144" alt="Residual change · monarch-1"> |
| monarch-2 | TrustMark → SepMark | <img src="test/monarch-2.png" width="144" alt="monarch-2 final"> | <img src="reference/monarch-2/first.png" width="144" alt="monarch-2 first"> | <img src="reference/monarch-2/second.png" width="144" alt="monarch-2 second"> | <img src="reference/monarch-2/change.png" width="144" alt="Residual change · monarch-2"> |
| lighthouse-1 | MBRS → DWTDCT | <img src="test/lighthouse-1.png" width="144" alt="lighthouse-1 final"> | <img src="reference/lighthouse-1/first.png" width="144" alt="lighthouse-1 first"> | <img src="reference/lighthouse-1/second.png" width="144" alt="lighthouse-1 second"> | <img src="reference/lighthouse-1/change.png" width="144" alt="Residual change · lighthouse-1"> |
| lighthouse-2 | DWTDCT → MBRS | <img src="test/lighthouse-2.png" width="144" alt="lighthouse-2 final"> | <img src="reference/lighthouse-2/first.png" width="144" alt="lighthouse-2 first"> | <img src="reference/lighthouse-2/second.png" width="144" alt="lighthouse-2 second"> | <img src="reference/lighthouse-2/change.png" width="144" alt="Residual change · lighthouse-2"> |
| fox-1 | RivaGan → SepMark | <img src="test/fox-1.png" width="144" alt="fox-1 final"> | <img src="reference/fox-1/first.png" width="144" alt="fox-1 first"> | <img src="reference/fox-1/second.png" width="144" alt="fox-1 second"> | <img src="reference/fox-1/change.png" width="144" alt="Residual change · fox-1"> |
| fox-2 | SepMark → RivaGan | <img src="test/fox-2.png" width="144" alt="fox-2 final"> | <img src="reference/fox-2/first.png" width="144" alt="fox-2 first"> | <img src="reference/fox-2/second.png" width="144" alt="fox-2 second"> | <img src="reference/fox-2/change.png" width="144" alt="Residual change · fox-2"> |

The first two residual maps in each row share a color scale. **Residual change** shows the mean absolute difference between the two signed estimates across the RGB channels. Each change map has its own scale. Brighter areas show larger differences.

The six examples are separate from the [COCO and DIV2K evaluation](../benchmarks/README.md).

## Files and attribution

- [test](test) holds the final double-watermarked PNGs.
- [original](original) and [intermediate](intermediate) hold reference frames for scoring.
- [reference](reference) holds the CPU preview maps. The signed outputs are generated locally with `infer.py`.

The source photographs were cropped and resized to 256 × 256 pixels. Each pair uses the same crop in both directions.

- **Monarch** — [Monarch butterfly on butterflyweed](https://commons.wikimedia.org/wiki/File:Monarch_butterfly_insect_on_butterflyweed_flower.jpg) by Laura Perlick, U.S. Fish and Wildlife Service. Public domain.
- **Lighthouse** — [Portland Head Lighthouse](https://commons.wikimedia.org/wiki/File:Portland_Head_Lighthouse_at_a_distance.jpg) by BorealFox. CC0.
- **Fox** — [Hunting fox near Hayden Valley](https://commons.wikimedia.org/wiki/File:Hunting_fox_near_Hayden_Valley_%280e62f15a-8b6f-4cbd-98be-00ba36f3000e%29.jpg) by Neal Herbert, U.S. National Park Service. Public domain.

The watermarking implementations used to make these fixtures are external to this repository. Their encoders and decoders are unnecessary for running the examples.
