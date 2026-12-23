"""Find where an edited image still carries an invisible TrustMark watermark."""

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

from marktrace.provenance import DEFAULT_WEIGHTS, Localisation, ProvenanceDetector


def open_image(path: Path) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}. Pass the path to an existing image.")
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot read image: {path}. Use a valid PNG or JPEG.") from exc


def targets(images: list[Path], output: Path | None) -> list[tuple[Path | None, Path | None]]:
    """Per image, where its mask and its overlay go."""
    if output is None:
        return [(None, None)] * len(images)
    if output.suffix.lower() == ".png":
        if len(images) > 1:
            raise ValueError(f"-o {output} is one file for {len(images)} images. Give a folder instead.")
        return [(output, None)]
    names = [image.stem for image in images]
    twice = next((name for name in names if names.count(name) > 1), None)
    if twice is not None:
        raise ValueError(f"Several images are called {twice!r} and would overwrite each other. Run them separately.")
    output.mkdir(parents=True, exist_ok=True)
    return [(output / f"{name}-mask.png", output / f"{name}-overlay.png") for name in names]


def describe(path: Path, result: Localisation) -> str:
    if result.method is None:
        return f"{path}: no readable mark. This does not prove that the image was never marked."
    where = "most of the image" if result.regime == "full frame with edits" else "part of the image"
    message = f"message {result.message}" + (f" ({result.text!r} as text)" if result.text else "")
    return f"{path}: {result.method} mark in {where}, {result.area:.1%} of its area, {message}"


def record(path: Path, image: Image.Image, result: Localisation) -> dict:
    return {
        "image": str(path), "found": result.method is not None, "method": result.method, "regime": result.regime,
        "marked_area": round(result.area, 4), "bounds_px": result.bounds(image.size), "message": result.message,
        "text": result.text, "agreement": None if result.agreement is None else round(result.agreement, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+", metavar="IMAGE")
    parser.add_argument("-o", "--output", type=Path, help="a folder for NAME-mask.png and NAME-overlay.png, "
                        "or one .png file for the 128 by 128 mask of a single image")
    parser.add_argument("--json", action="store_true", help="print one JSON object per image and per line")
    parser.add_argument("--method", choices=("trustmark", "auto"), default="auto")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--threads", type=int, default=min(8, torch.get_num_threads()))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    torch.set_num_threads(args.threads)
    try:
        outputs = targets(args.images, args.output)
        detector = ProvenanceDetector.load(args.weights)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    failed = False
    for path, (mask, overlay) in zip(args.images, outputs):
        try:
            image = open_image(path)
            result = detector.predict(image, args.method)
            if mask is not None:
                result.mask.save(mask, format="PNG")
            if overlay is not None:
                result.overlay(image).save(overlay, format="PNG")
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"marktrace-detect: {exc}", file=sys.stderr)
            failed = True
            continue
        print(json.dumps(record(path, image, result)) if args.json else describe(path, result), flush=True)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
