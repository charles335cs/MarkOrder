# MarkOrder weights

[GitHub Release](https://github.com/charles335cs/MarkOrder/releases/tag/weights) · [Download ZIP](https://github.com/charles335cs/MarkOrder/releases/download/weights/markorder-weights.zip) · [Checksums](https://github.com/charles335cs/MarkOrder/releases/download/weights/SHA256SUMS.txt) · [中文说明](../README.zh-CN.md)

One checkpoint contains the frozen DINOv3 ViT-B/16 backbone, the detail encoder and fusion decoder, local response coefficients, and the statistical calibration dictionary and filters. All watermark pairs use this checkpoint. Once installed, it works offline.

## Checkpoint locations

The installed `markorder download` command uses `~/.cache/markorder/markorder.pt` by default and respects `XDG_CACHE_HOME`. The scripts in a source checkout use `weights/markorder.pt`. Set `MARKORDER_WEIGHTS` to an absolute file path to share a checkpoint between the two. An explicit `--weights` argument takes precedence over both defaults.

```bash
markorder download --archive markorder-weights.zip --weights /path/to/markorder.pt
markorder verify --weights /path/to/markorder.pt
```

## Repository scripts

From the repository root, run

```bash
python tools/download_weights.py
python tools/verify_weights.py
```

The installer verifies the archive, extracts only `weights/markorder.pt`, and verifies the checkpoint. It checks an existing file before doing anything else. If you downloaded the archive separately, run

```bash
python tools/download_weights.py --archive markorder-weights.zip
```

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `markorder-weights.zip` | 355,743,216 | `6f419532a32266ab96d4c84989def5397044a8acc420f48ca93a46ce7ce47ed3` |
| `weights/markorder.pt` | 382,320,384 | `e5846e646c9479560bf6995e684853ad8fece40737a922d37f22a794de47f80b` |

The archive also contains [Meta's DINOv3 license](../LICENSES/DINOv3.md). The loader uses `weights_only=True` and requires an exact match for all 281 entries in the inference state dictionary. Checkpoints are distributed as release assets, so a Git clone or GitHub source archive needs the installation step.

[Back to quick start](../README.md#quick-start)
