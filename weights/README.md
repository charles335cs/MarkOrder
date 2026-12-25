# MarkOrder weights

## Intermediate reconstruction and decoder-based order (v0.2.0)

[GitHub Release](https://github.com/charles335cs/MarkOrder/releases/tag/v0.2.0) · [Download ZIP](https://github.com/charles335cs/MarkOrder/releases/download/v0.2.0/markorder-0.2.0-weights.zip) · [Checksums](https://github.com/charles335cs/MarkOrder/releases/download/v0.2.0/SHA256SUMS.txt) · [Inference guide](../docs/order.md)

The v0.2.0 ZIP contains the full MarkOrder inference state dictionary and the [DINOv3 license](../LICENSES/DINOv3.md). A single checkpoint runs the backbone, cross-attention decoder, direction estimator, asymmetric interaction and residual selection. Supply your own candidate watermark decoders and reference messages for the final comparison.

```sh
python -m markorder download --model order
python -m markorder verify --model order
```

For offline installation append `--archive markorder-0.2.0-weights.zip` to the download command. The installer checks the archive and checkpoint separately. It reuses an existing verified checkpoint. The model loader reads only tensors and checks all 1,843 state entries.

The source checkout uses `weights/markorder-0.2.0.pt`. Installed packages use `~/.cache/markorder/markorder-0.2.0.pt` and respect `XDG_CACHE_HOME`. Override the order checkpoint with `MARKORDER_ORDER_WEIGHTS` or an explicit `--weights` path.

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `markorder-0.2.0-weights.zip` | 479,696,759 | `a78c6a119b75b18293ad1babc09baed1072bb76799c38c3d777318204857faa9` |
| `weights/markorder-0.2.0.pt` | 515,792,599 | `c565fa2811f48df53db6fa76ca9443cb73e952ac40bc03444ddaa45a27ada533` |

## Original residual benchmark

For compatibility, `download` and `verify` without a model option use the legacy checkpoint. The `infer` command uses these weights.

[GitHub Release](https://github.com/charles335cs/MarkOrder/releases/tag/weights) · [Download ZIP](https://github.com/charles335cs/MarkOrder/releases/download/weights/markorder-weights.zip) · [Checksums](https://github.com/charles335cs/MarkOrder/releases/download/weights/SHA256SUMS.txt) · [中文说明](../README.zh-CN.md)

One checkpoint contains the frozen DINOv3 ViT-B/16 backbone, the detail encoder and fusion decoder, local response coefficients, and the statistical calibration dictionary and filters. All watermark pairs use this checkpoint. Once installed, it works offline.

### Legacy checkpoint locations

The installed `markorder download` command uses `~/.cache/markorder/markorder.pt` by default and respects `XDG_CACHE_HOME`. The scripts in a source checkout use `weights/markorder.pt`. Set `MARKORDER_WEIGHTS` to an absolute file path to share a checkpoint between the two. An explicit `--weights` argument takes precedence over both defaults.

```bash
markorder download --archive markorder-weights.zip --weights /path/to/markorder.pt
markorder verify --weights /path/to/markorder.pt
```

### Legacy repository scripts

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
