"""Manage weights, estimate ordered watermark residuals and score predictions."""

import argparse
import zipfile
from pathlib import Path

from .weights import CHECKSUM, default_path, download_weights, verify


def _weights_option(parser):
    parser.add_argument(
        "--weights",
        type=Path,
        help=f"Checkpoint path (default: {default_path()})",
    )


def _infer(args):
    from .images import manifest, save_pair
    from .model import load_model

    if args.output.exists():
        raise ValueError(
            f"Output already exists. Choose a new directory instead of {args.output}."
        )
    records = manifest(args.manifest) if args.manifest else [("", args.image)]
    for _, file in records:
        if not file.is_file():
            raise FileNotFoundError(file)
    model = load_model(weights=args.weights, device=args.device)
    print(f"MarkOrder on {model.profile.device} | {len(records)} image(s)")
    for key, file in records:
        estimates = model.predict(file)
        directory = args.output / key
        directory.mkdir(parents=True, exist_ok=False)
        save_pair(estimates, directory)
        print(f"{file.name} -> {directory}")


def _run(args):
    if args.command == "download":
        print(f"Verified {download_weights(args.archive, weights=args.weights)}")
    elif args.command == "verify":
        print(f"{CHECKSUM}  {verify(args.weights)}")
    elif args.command == "summarize":
        from .summary import summarize

        summarize(args.csv, args.by)
    else:
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        if args.command == "infer":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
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
    _weights_option(download)
    _weights_option(
        commands.add_parser("verify", help="Check the installed checkpoint")
    )

    infer = commands.add_parser(
        "infer", help="Estimate the first and second RGB residuals"
    )
    source = infer.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="One 256 x 256 RGB image")
    source.add_argument("--manifest", type=Path, help="CSV with id and image columns")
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
        "summarize", help="Summarize per-image benchmark margins"
    )
    summary.add_argument("--csv", type=Path, default=Path("results/per_image.csv"))
    summary.add_argument(
        "--by", choices=["split", "pair", "direction"], default="split"
    )

    args = parser.parse_args(argv)
    try:
        _run(args)
    except (ValueError, OSError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
