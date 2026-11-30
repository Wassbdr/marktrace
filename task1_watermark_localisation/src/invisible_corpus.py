"""Generate and cache the seeded benchmark corpora and their blind evidence maps."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.typing import NDArray

from .invisible_data import CELLS, DEV, HELD_OUT, MAIN, SIZE, make_invisible_scene
from .invisible_families import CHANNELS, FAMILIES, evidence, load_family

TRAIN = {"trustmark": 1200, "wam": 600, "pixelseal": 600}
SPLITS = {"train": (202610, 0, MAIN), "dev": (202611, 150, DEV),
          "hard": (202612, 150, MAIN), "held-out": (202613, 150, HELD_OUT)}
SCORED = ("dev", "hard", "held-out")


@dataclass
class Corpus:
    images: NDArray[np.uint8]
    masks: NDArray[np.bool_]
    messages: NDArray[np.uint8]
    estimates: NDArray[np.uint8]
    evidence: NDArray[np.float16]


def corpus_path(root: Path, family: str, split: str) -> Path:
    seed, count, _ = SPLITS[split]
    count = count or TRAIN[family]
    return root / f"{family}-{split}-{seed}-{count}.npz"


def build(root: Path, family: str, splits: tuple[str, ...] = tuple(SPLITS)) -> None:
    model = None
    for split in splits:
        path = corpus_path(root, family, split)
        if path.is_file():
            continue
        model = model or load_family(family)
        seed, count, config = SPLITS[split]
        count = count or TRAIN[family]
        start = perf_counter()
        images = np.empty((count, SIZE, SIZE, 3), dtype=np.uint8)
        masks = np.empty((count, CELLS, CELLS), dtype=bool)
        messages = np.empty((count, model.bits), dtype=np.uint8)
        estimates = np.empty_like(messages)
        maps = np.empty((count, CHANNELS, CELLS, CELLS), dtype=np.float16)
        for index in range(count):
            scene = make_invisible_scene(model, seed + 100 * FAMILIES.index(family), index, config)
            images[index], masks[index], messages[index] = scene.image, scene.mask, scene.message
            maps[index], estimates[index] = evidence(model, images[index])
            if (index + 1) % 150 == 0:
                print(f"{family} {split}: {index + 1}/{count}, {perf_counter() - start:.0f} s", flush=True)
        pending = path.with_suffix(".pending.npz")
        np.savez(pending, images=images, masks=masks, messages=messages, estimates=estimates, evidence=maps)
        pending.replace(path)


def load(root: Path, family: str, splits: tuple[str, ...] = tuple(SPLITS)) -> dict[str, Corpus]:
    corpora = {}
    for split in splits:
        path = corpus_path(root, family, split)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run `python -m src.invisible_corpus --family {family}`.")
        with np.load(path) as saved:
            corpora[split] = Corpus(saved["images"], saved["masks"], saved["messages"], saved["estimates"], saved["evidence"])
    return corpora


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work/round4"))
    parser.add_argument("--family", choices=FAMILIES, nargs="+", default=["trustmark"])
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.work.mkdir(parents=True, exist_ok=True)
    for family in args.family:
        build(args.work, family)


if __name__ == "__main__":
    main()
