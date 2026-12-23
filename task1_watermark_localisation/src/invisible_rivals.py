"""marktrace against Adobe's trustmark package on edited images, with the message unknown to every method.

The protocol was written before any result. Scenes are the held-out ones that `make weights` reports on: photos
never used for training, with stronger JPEG, crops and resampling. Half carry a TrustMark message, half do not.
"""

import argparse
import json
import platform
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from marktrace import ProvenanceDetector
from marktrace.localize import CELLS, crop_cells
from marktrace.provenance import DEFAULT_WEIGHTS, GRID, grid_boxes
from marktrace.trustmark import TrustMarkAdapter

from .invisible_data import HELD_OUT, REGIMES, make_invisible_scene
from .invisible_product import EccEmbedder
from .metric import miou_image

SEED = 202617
BATCH = 32
Mask = NDArray[np.bool_]
Method = Callable[[Image.Image], Mask]
OUT = Path(__file__).resolve().parents[2] / "benchmarks"


def union(boxes: list[tuple[float, float, float, float]]) -> Mask:
    """Cells covered by boxes given as shares of the image."""
    mask = np.zeros((CELLS, CELLS), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mask[round(y0 * CELLS):round(y1 * CELLS), round(x0 * CELLS):round(x1 * CELLS)] = True
    return mask


def methods(detector: ProvenanceDetector, adapter: TrustMarkAdapter) -> dict[str, Method]:
    from trustmark import TrustMark

    official = TrustMark(verbose=False, model_type="Q", device="cpu", loadRemover=False, loadBBoxDetector=True)
    if official.detector is None:
        raise SystemExit("Could not load the TrustMark box detector from Adobe.")

    def valid(image: Image.Image) -> bool:
        return bool(official.decode(image, MODE="binary")[1])

    def windows(image: Image.Image) -> Mask:
        boxes = grid_boxes()
        kept = []
        for start in range(0, len(boxes), BATCH):  # batches of the official network, faster than one call per window
            batch = boxes[start:start + BATCH]
            found = adapter.recover_all([crop_cells(image, box) for box in batch])
            kept += [box for box, message in zip(batch, found) if message is not None]
        return union([(a / CELLS, b / CELLS, c / CELLS, d / CELLS) for a, b, c, d in kept])

    def boxes(image: Image.Image) -> list[tuple[float, float, float, float]]:
        return [tuple(box) for box in official.localize(image, return_all=True) or []]

    def confirmed(image: Image.Image) -> Mask:
        width, height = image.size
        return union([box for box in boxes(image) if official.subimage_decode(image.crop((
            int(box[0] * width), int(box[1] * height), max(int(box[0] * width) + 1, int(box[2] * width)),
            max(int(box[1] * height) + 1, int(box[3] * height)))), "binary")[1]])

    return {
        "marktrace": lambda image: np.asarray(detector.predict(image).mask) > 0,
        "trustmark, whole image": lambda image: np.full((CELLS, CELLS), valid(image)),
        f"trustmark, {len(grid_boxes())} windows": windows,
        "trustmark, box detector": lambda image: union(boxes(image)),
        "trustmark, box detector and valid message": confirmed,
        "Empty mask": lambda image: np.zeros((CELLS, CELLS), dtype=bool),
    }


def interval(values: list[float], draws: int = 2000) -> tuple[float, float, float]:
    """Mean and percentile bootstrap 95% interval over images."""
    data = np.asarray(values)
    means = data[np.random.default_rng(0).integers(len(data), size=(draws, len(data)))].mean(1)
    low, high = np.percentile(means, (2.5, 97.5))
    return float(data.mean()), float(low), float(high)


def measure(tools: dict[str, Method], adapter: TrustMarkAdapter, count: int) -> list[dict]:
    rows = []
    for marked in (True, False):
        embedder = EccEmbedder(adapter, marked)
        for index in range(count):
            scene = make_invisible_scene(embedder, SEED, index, HELD_OUT)
            target = scene.mask if marked else np.zeros_like(scene.mask)
            row: dict = {"marked": marked, "index": index, "regime": scene.regime, "methods": {}}
            for name, method in tools.items():
                start = perf_counter()
                mask = method(scene.image)
                row["methods"][name] = {"miou": miou_image(mask, target), "found": bool(mask.any()),
                                        "seconds": perf_counter() - start}
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def cell(values: list[float]) -> str:
    mean, low, high = interval(values)
    return f"{mean:.4f} [{low:.4f}, {high:.4f}]"


def report(rows: list[dict], count: int, threads: int) -> str:
    cpu = next((line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    lines = [
        "# marktrace and the trustmark package on edited images", "",
        "Regenerate with `make rivals`. Per-image results: [rivals.json](rivals.json).", "",
        f"{count} edited images with a TrustMark Q message and {count} without, from photos never used for training",
        f"(held-out setting, seed {SEED}). No method is told the message, nor whether there is one. The mask is scored",
        "on 128 by 128 cells against the pixels where the mark was applied. Brackets are bootstrap 95% intervals over",
        "images. An empty mask is right on an image without a mark, so the empty row is the score to beat.", "",
        f"trustmark {version('trustmark')}, torch {torch.__version__}, {cpu}, {threads} threads.", "",
        "| Method | mIoU, marked images | mIoU, all images | Marked images where it finds something | "
        "False alarms | Seconds per image |", "|---|---:|---:|---:|---:|---:|",
    ]
    names = list(rows[0]["methods"])
    for name in names:
        values = [(row, row["methods"][name]) for row in rows]
        marked = [value for row, value in values if row["marked"]]
        clean = [value for row, value in values if not row["marked"]]
        lines.append(f"| {name} | {cell([v['miou'] for v in marked])} | {cell([v['miou'] for _, v in values])} | "
                     f"{sum(v['found'] for v in marked)}/{len(marked)} | {sum(v['found'] for v in clean)}/{len(clean)} | "
                     f"{np.median([v['seconds'] for _, v in values]):.2f} |")
    lines += ["", "mIoU on marked images, by edit:", "", "| Method | " + " | ".join(REGIMES) + " |",
              "|---|" + "---:|" * len(REGIMES)]
    for name in names:
        scores = [np.mean([row["methods"][name]["miou"] for row in rows if row["marked"] and row["regime"] == regime])
                  for regime in REGIMES]
        lines.append(f"| {name} | " + " | ".join(f"{score:.4f}" for score in scores) + " |")
    grid = ", ".join(f"{edge}" for edge, _ in GRID)
    lines += [
        "", "- `holes`: the whole image is marked, then a few areas are replaced. `rectangle` and `object`: a marked",
        "  piece is pasted into an image without a mark.",
        "- *whole image*: `TrustMark.decode`, then everything or nothing.",
        f"- *windows*: the same network and error correction on squares of {grid} cells, keeping those with a valid",
        "  message. This is what a few lines of Python around the package give.",
        "- *box detector*: every box returned by `TrustMark.localize(return_all=True)`, a model that version 0.9.2",
        "  downloads separately. With *valid message*, only the boxes in which the official decoder reads a message, as",
        "  `decode(DETECTFIRST=True)` does.",
        "- marktrace was tuned on scenes from the same generator, with other photos and milder edits. The TrustMark",
        "  detector was not, which favours marktrace.", "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=60, help="images with a mark, and as many without")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    detector = ProvenanceDetector.load(args.weights)
    adapter = detector.families["trustmark"].decoder
    if not isinstance(adapter, TrustMarkAdapter):
        raise TypeError("This comparison needs TrustMark.")
    rows = measure(methods(detector, adapter), adapter, args.count)
    (args.out / "rivals.json").write_text(json.dumps(rows, indent=1) + "\n")
    (args.out / "rivals.md").write_text(report(rows, args.count, args.threads))
    print((args.out / "rivals.md").read_text())


if __name__ == "__main__":
    main()
