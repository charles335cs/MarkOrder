"""Estimate two ordered watermark residuals from the final RGB image alone."""

import argparse
from pathlib import Path

import torch

from markorder import load_model
from markorder.images import manifest, read_rgb, save_pair
from markorder.weights import DEFAULT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="A 256 x 256 RGB image")
    source.add_argument("--manifest", type=Path, help="CSV with id and image columns")
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(
            f"Output already exists. Choose a new directory instead of {args.output}."
        )
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        records = manifest(args.manifest) if args.manifest else [("", args.image)]
        for _, file in records:
            if not file.is_file():
                raise FileNotFoundError(file)
        model = load_model(args.weights, args.device)
        device = model.profile.device
        print(f"MarkOrder on {device} | {len(records)} image(s)")
        for key, file in records:
            rgb = read_rgb(file).unsqueeze(0).to(device)
            estimates = model(rgb)[0]
            directory = args.output / key
            directory.mkdir(parents=True, exist_ok=False)
            save_pair(estimates, directory)
            print(f"{file.name} -> {directory}")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
