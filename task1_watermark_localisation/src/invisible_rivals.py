"""marktrace against Adobe's trustmark package, with the message unknown to every method.

The protocol was written before any result. Two series, each in a fixed order until its time is up:
edited scenes, the held-out ones that `make weights` reports on, half of them without a mark; then whole photos
that nobody edited, with and without a mark, for false alarms and speed.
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
from marktrace.download import DEFAULT_WEIGHTS
from marktrace.localize import CELLS, crop_cells
from marktrace.provenance import GRID, grid_boxes
from marktrace.trustmark import TrustMarkAdapter

from .invisible_data import HELD_OUT, REGIMES, make_invisible_scene, photo, pool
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


def share_windows(adapter: TrustMarkAdapter) -> Callable[[], None]:
    """Decode each crop once per image: marktrace and the window search read the same ones. Returns the reset."""
    plain = adapter.recover_all
    seen: dict = {}

    def recover_all(images: list[Image.Image]) -> list:
        keys = [(image.size, hash(image.tobytes())) for image in images]
        new = {key: image for key, image in zip(keys, images) if key not in seen}
        if new:
            seen.update(zip(new, plain(list(new.values()))))
        return [seen[key] for key in keys]

    adapter.recover_all = recover_all  # type: ignore[method-assign]
    return seen.clear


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

    def readable(image: Image.Image, box: tuple[float, float, float, float]) -> bool:
        width, height = image.size
        left, top = int(box[0] * width), int(box[1] * height)
        crop = image.crop((left, top, max(left + 1, int(box[2] * width)), max(top + 1, int(box[3] * height))))
        return bool(official.subimage_decode(crop, "binary")[1])

    return {
        "marktrace": lambda image: np.asarray(detector.predict(image).mask) > 0,
        "trustmark, whole image": lambda image: np.full((CELLS, CELLS), valid(image)),
        f"trustmark, {len(grid_boxes())} windows": windows,
        "trustmark, box detector": lambda image: union(boxes(image)),
        "trustmark, box detector and valid message":
            lambda image: union([box for box in boxes(image) if readable(image, box)]),
        "Empty mask": lambda image: np.zeros((CELLS, CELLS), dtype=bool),
    }


def interval(values: list[float], draws: int = 2000) -> tuple[float, float, float]:
    """Mean and percentile bootstrap 95% interval over images."""
    data = np.asarray(values)
    means = data[np.random.default_rng(0).integers(len(data), size=(draws, len(data)))].mean(1)
    low, high = np.percentile(means, (2.5, 97.5))
    return float(data.mean()), float(low), float(high)


def score(tools: dict[str, Method], image: Image.Image, target: Mask) -> dict:
    row = {}
    for name, method in tools.items():
        start = perf_counter()
        mask = method(image)
        row[name] = {"miou": miou_image(mask, target), "found": bool(mask.any()),
                     "seconds": round(perf_counter() - start, 3)}
    return row


def edited(tools: dict[str, Method], adapter: TrustMarkAdapter, count: int, budget: float,
           forget: Callable[[], None], rows: list[dict]) -> list[dict]:
    """Scenes in order, with and without a mark, until a full round of the three edits no longer fits in the budget."""
    begin = len(rows) // 2
    start = perf_counter()
    for first in range(begin, count, len(REGIMES)):
        spent, done = perf_counter() - start, first - begin
        if done and spent * (done + len(REGIMES)) / done > budget:
            break
        for index in range(first, first + len(REGIMES)):
            for marked in (True, False):
                scene = make_invisible_scene(EccEmbedder(adapter, marked), SEED, index, HELD_OUT)
                target = scene.mask if marked else np.zeros_like(scene.mask)
                forget()
                rows.append({"marked": marked, "index": index, "regime": scene.regime,
                             "methods": score(tools, scene.image, target)})
                print(json.dumps(rows[-1]), flush=True)
    return rows


def whole(tools: dict[str, Method], adapter: TrustMarkAdapter, count: int, budget: float) -> list[dict]:
    """Untouched photos at their own size, in the order of the manifest, without a mark and then with one."""
    rows: list[dict] = []
    start = perf_counter()
    for index, name in enumerate(pool("held-out")[:count]):
        spent = perf_counter() - start
        if index and spent * (index + 1) / index > budget:
            break
        message = np.random.default_rng(np.random.SeedSequence((SEED, index))).integers(0, 2, 61, dtype=np.uint8)
        for marked in (False, True):
            image = EccEmbedder(adapter, marked).embed(photo(name), message)
            rows.append({"marked": marked, "photo": name, "size": image.size,
                         "methods": score(tools, image, np.full((CELLS, CELLS), marked))})
            print(json.dumps(rows[-1]), flush=True)
    return rows


def cell(values: list[float]) -> str:
    mean, low, high = interval(values)
    return f"{mean:.4f} [{low:.4f}, {high:.4f}]"


def split(rows: list[dict], name: str) -> tuple[list[dict], list[dict]]:
    marked, clean = ([row["methods"][name] for row in rows if row["marked"] is wanted] for wanted in (True, False))
    return marked, clean


def report(scenes: list[dict], photos: list[dict], threads: int) -> str:
    cpu = next((line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    names = list(scenes[0]["methods"])
    lines = [
        "# marktrace and the trustmark package", "",
        "Regenerate with `make rivals`. Per-image results: [rivals.json](rivals.json).", "",
        "No method is told the message, nor whether there is one. Masks are scored on 128 by 128 cells against the pixels",
        "where the mark was applied. Photos were never used for training. Images come in a fixed order. Brackets are",
        "bootstrap 95% intervals over images.", "",
        f"trustmark {version('trustmark')}, torch {torch.__version__}, {cpu}, {threads} threads.", "",
        "## Edited images", "",
        f"{len(scenes) // 2} edited images with a TrustMark Q message and the same {len(scenes) // 2} without (held-out",
        f"setting, seed {SEED}). An empty mask is right on an image without a mark, so the empty row is the score to beat.",
        "", "| Method | mIoU, marked images | mIoU, all images | Marked images where it finds something | False alarms |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        marked, clean = split(scenes, name)
        lines.append(f"| {name} | {cell([v['miou'] for v in marked])} | {cell([v['miou'] for v in marked + clean])} | "
                     f"{sum(v['found'] for v in marked)}/{len(marked)} | {sum(v['found'] for v in clean)}/{len(clean)} |")
    lines += ["", "mIoU on marked images, by edit:", "", "| Method | " + " | ".join(REGIMES) + " |",
              "|---|" + "---:|" * len(REGIMES)]
    for name in names:
        scores = [np.mean([row["methods"][name]["miou"] for row in scenes if row["marked"] and row["regime"] == regime])
                  for regime in REGIMES]
        lines.append(f"| {name} | " + " | ".join(f"{score:.4f}" for score in scores) + " |")
    lines += ["", "marktrace minus each method, on the same marked images. The difference is proven only when its interval",
              "leaves out zero:", "", "| Method | Difference in mIoU |", "|---|---:|"]
    ours = [row["methods"][names[0]]["miou"] for row in scenes if row["marked"]]
    for name in names[1:]:
        theirs = [value["miou"] for value in split(scenes, name)[0]]
        lines.append(f"| {name} | {cell([a - b for a, b in zip(ours, theirs)])} |")
    lines += [
        "", "## Whole photos that nobody edited", "",
        f"{len(photos) // 2} photos at their own size, first without a mark, then with one over the whole photo.", "",
        "| Method | False alarms | Marked photos found | mIoU, marked photos | Seconds, no mark (slowest) | "
        "Seconds, marked (slowest) |", "|---|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        marked, clean = split(photos, name)
        seconds = [f"{np.median([v['seconds'] for v in rows]):.1f} ({max(v['seconds'] for v in rows):.1f})"
                   for rows in (clean, marked)]
        lines.append(f"| {name} | {sum(v['found'] for v in clean)}/{len(clean)} | "
                     f"{sum(v['found'] for v in marked)}/{len(marked)} | {np.mean([v['miou'] for v in marked]):.4f} | "
                     f"{seconds[0]} | {seconds[1]} |")
    grid = ", ".join(f"{edge}" for edge, _ in GRID)
    lines += [
        "", "## Methods", "",
        "- `holes`: the whole image is marked, then a few areas are replaced. `rectangle` and `object`: a marked",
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
    parser.add_argument("--count", type=int, default=60, help="most images per table, with a mark and without")
    parser.add_argument("--budget", type=float, default=540, help="seconds per table")
    parser.add_argument("--resume", action="store_true", help="add edited images to the last run, in the same order")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    detector = ProvenanceDetector.load(args.weights)
    adapter = detector.families["trustmark"].decoder
    if not isinstance(adapter, TrustMarkAdapter):
        raise TypeError("This comparison needs TrustMark.")
    tools = methods(detector, adapter)
    last = json.loads((args.out / "rivals.json").read_text()) if args.resume else {"whole": [], "edited": []}
    photos = last["whole"] or whole(tools, adapter, args.count, args.budget)
    scenes = edited(tools, adapter, args.count, args.budget, share_windows(adapter), last["edited"])
    (args.out / "rivals.json").write_text(json.dumps({"edited": scenes, "whole": photos}, indent=1) + "\n")
    (args.out / "rivals.md").write_text(report(scenes, photos, args.threads))
    print((args.out / "rivals.md").read_text())


if __name__ == "__main__":
    main()
