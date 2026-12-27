# MarkOrder

[Download the model archive](https://github.com/charles335cs/MarkOrder/releases/latest/download/markorder-reconstruction.zip) · [Checksums](https://github.com/charles335cs/MarkOrder/releases/latest/download/SHA256SUMS.txt) · [Inference guide](../docs/order.md)

The ZIP contains the full MarkOrder inference state dictionary and the [DINOv3 license](../LICENSES/DINOv3.md). A single checkpoint runs the backbone, cross-attention decoder, direction estimator, asymmetric interaction and residual selection. Supply both candidate watermark decoders for the final comparison. The [Python interface](../docs/order.md#python-api) decodes any missing reference messages from the original doubly watermarked image.

```sh
python -m markorder download --model order
python -m markorder verify --model order
```

For offline installation from a checkout, append `--archive /path/to/markorder-reconstruction.zip` to the download command. The PyPI installer uses `markorder-pip.zip` with the same checkpoint. The installer verifies the archive and checkpoint separately. It reuses an existing verified checkpoint. The model loader reads only tensors and checks all 1,843 state entries.

The source checkout stores the checkpoint in `weights/`. Installed packages use `~/.cache/markorder/` and respect `XDG_CACHE_HOME`. The verification command prints the full path. Override it with `MARKORDER_ORDER_WEIGHTS` or an explicit `--weights` path.

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `markorder-reconstruction.zip` | 478,303,408 | `ed9bcb44c2214a26c4f2d7ff166b76c8c879edfb0ff8458fb2cb52d94b3c8747` |
| `markorder-pip.zip` | 479,696,759 | `a78c6a119b75b18293ad1babc09baed1072bb76799c38c3d777318204857faa9` |
| `weights/markorder-reconstruction.pt` | 515,792,599 | `c565fa2811f48df53db6fa76ca9443cb73e952ac40bc03444ddaa45a27ada533` |

## Other CLI commands

The `infer` command uses a separate checkpoint. Use `python -m markorder download --model residual` to install it and `python -m markorder verify --model residual` to verify it. The [archive and checksums](https://github.com/charles335cs/MarkOrder/releases/tag/weights) remain available for offline use.
