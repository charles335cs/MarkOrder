"""Reconstruct an intermediate image, compare watermark bits and evaluate residuals."""

import argparse
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

from .weights import checkpoint, download_weights, verify


def _weights_option(parser):
    parser.add_argument(
        "--weights",
        type=Path,
        help="Override the selected checkpoint's default path.",
    )


def _weight_options(parser):
    parser.add_argument(
        "--model",
        type=lambda name: "residual" if name == "legacy" else name,
        choices=["residual", "order"],
        default="residual",
        help="Use order for reconstruct or residual for infer (default).",
    )
    _weights_option(parser)


def _compare(path):
    from .decision import _missing_reference, compare_bits

    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not {"decoded_a", "decoded_b"}.issubset(data):
        raise ValueError(
            "Expected decoded_a and decoded_b from the intermediate image."
        )

    def reference(key):
        bits = data.get(f"reference_{key}")
        if _missing_reference(bits):
            bits = data.get(f"coexisting_{key}")
            if _missing_reference(bits):
                raise ValueError(
                    f"Supply reference_{key} or coexisting_{key} decoded from the input image."
                )
        return bits

    result = compare_bits(
        data["decoded_a"], reference("a"), data["decoded_b"], reference("b")
    )
    print(json.dumps(asdict(result)))


def _infer(args):
    from PIL import Image

    from .images import manifest, read_rgb, save_pair
    from .model import load_model
    from .order import load_order_model, subtract_second

    if args.output.exists():
        raise ValueError(
            f"Output already exists. Choose a new directory instead of {args.output}."
        )
    records = manifest(args.manifest) if args.manifest else [("", args.image)]
    for _, file in records:
        if not file.is_file():
            raise FileNotFoundError(file)
    reconstruct = args.command == "reconstruct"
    loader = load_order_model if reconstruct else load_model
    model = loader(weights=args.weights, device=args.device)
    print(f"MarkOrder on {model.profile.device} | {len(records)} image(s)")
    for key, file in records:
        if reconstruct:
            image = read_rgb(file).contiguous().to(model.profile.device)
            estimates = model(image.unsqueeze(0))[0]
            # Reuse the same prediction for the saved arrays and the decoder input.
            mid = subtract_second(image, estimates[1])
        else:
            estimates = model.predict(file)
        directory = args.output / key
        directory.mkdir(parents=True, exist_ok=False)
        save_pair(estimates, directory)
        if reconstruct:
            Image.fromarray(mid.permute(1, 2, 0).cpu().numpy()).save(
                directory / "intermediate.png"
            )
        print(f"{file.name} -> {directory}")


def _run(args):
    if args.command == "download":
        installed = download_weights(
            args.archive, weights=args.weights, model=args.model
        )
        print(f"Verified {installed}")
    elif args.command == "verify":
        path = verify(args.weights, model=args.model)
        print(f"{checkpoint(args.model).checksum}  {path}")
    elif args.command == "compare":
        _compare(args.bits)
    elif args.command == "summarize":
        from .summary import summarize

        summarize(args.csv, args.by)
    else:
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        if args.command in ("infer", "reconstruct"):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            _infer(args)
        else:
            from .evaluation import evaluate

            evaluate(args.manifest, args.predictions, args.device)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="markorder", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser(
        "download", help="Install the verified model checkpoint"
    )
    download.add_argument(
        "--archive", type=Path, help="Use an existing local weights ZIP"
    )
    _weight_options(download)
    _weight_options(
        commands.add_parser("verify", help="Check the installed checkpoint")
    )

    compare = commands.add_parser("compare", help="Compare decoded and reference bits")
    compare.add_argument(
        "--bits",
        type=Path,
        required=True,
        help="JSON with decoded_a/b and either reference_a/b or coexisting_a/b for each method",
    )

    for command, description in [
        ("reconstruct", "Estimate the intermediate image for both watermark decoders"),
        ("infer", "Estimate two residuals from the input image"),
    ]:
        infer = commands.add_parser(command, help=description)
        source = infer.add_mutually_exclusive_group(required=True)
        source.add_argument("--image", type=Path, help="One 256 x 256 RGB image")
        source.add_argument(
            "--manifest", type=Path, help="CSV with id and image columns"
        )
        infer.add_argument(
            "--output", required=True, type=Path, help="New output directory"
        )
        infer.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        _weights_option(infer)

    evaluate = commands.add_parser(
        "evaluate", help="Score predictions against reference images"
    )
    evaluate.add_argument(
        "--manifest",
        type=Path,
        default=Path("examples/test.csv"),
        help="CSV with id, image, original and intermediate columns",
    )
    evaluate.add_argument(
        "--predictions", required=True, type=Path, help="Output of infer --manifest"
    )
    evaluate.add_argument("--device", choices=["cpu", "cuda"])

    summary = commands.add_parser(
        "summarize", help="Summarize per-image margins from a CSV"
    )
    summary.add_argument(
        "--csv", type=Path, required=True, help="Input CSV of per-image margins"
    )
    summary.add_argument(
        "--by", choices=["split", "pair", "direction"], default="split"
    )

    args = parser.parse_args(argv)
    try:
        _run(args)
    except (ValueError, OSError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
