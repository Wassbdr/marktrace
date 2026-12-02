"""Fit and score the known-message TrustMark post-processing chain from round 3."""

import argparse
import itertools
import json
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from marktrace.localize import BoxMatch, bounding_box, message_agreement, search_box, select_mask
from marktrace.trustmark import TrustMarkAdapter

from .invisible_bench import evaluate
from .invisible_corpus import Corpus, load
from .invisible_data import SIZE, cell_mask
from .metric import miou_batch

SCORED = ("dev", "hard", "held-out")


def sam_predictor(weights: Path):
    from mobile_sam import SamPredictor, sam_model_registry

    return SamPredictor(sam_model_registry["vit_t"](checkpoint=str(weights)).cpu().eval())


def segment_proposals(predictor, image: np.ndarray, probability: np.ndarray) -> tuple[np.ndarray, ...]:
    extent = bounding_box(probability >= 0.5)
    if extent is None:
        return ()
    a, b, c, d = extent
    if (c - a) * (d - b) >= probability.size / 2:
        return ()
    box = np.array((a, b, c, d)) * (SIZE / probability.shape[0])
    predictor.set_image(image)
    masks, _, _ = predictor.predict(box=box, multimask_output=True)
    return tuple(cell_mask(mask) for mask in masks)


def proposals(
    adapter: TrustMarkAdapter, predictor, corpus: Corpus, probabilities: np.ndarray,
) -> Iterator[tuple[float, BoxMatch | None, tuple[np.ndarray, ...]]]:
    for image, message, prob in zip(corpus.images, corpus.messages, probabilities):
        pil = Image.fromarray(image)
        _, soft = message_agreement(adapter.logits([pil]), message)
        global_score = float(soft[0])
        box = search_box(adapter, pil, prob, message) if global_score < 0.6 else None
        segments = segment_proposals(predictor, image, prob) if predictor is not None and global_score < 0.6 else ()
        yield global_score, box, segments


def fit_and_score(root: Path, maps_path: Path, corpora: dict[str, Corpus], adapter: TrustMarkAdapter, predictor) -> dict:
    variants = {
        "regime": itertools.product((0.05, 0.15, 0.25, 0.35, 0.45, 0.55),
                                    (0.25, 0.4, 0.5, 0.6, 0.75), (0.25, 0.4, 0.5, 0.6, 0.75), (1.01,), (1.01,)),
        "boxes": itertools.product((0.05, 0.15, 0.25, 0.35, 0.45, 0.55),
                                   (0.25, 0.4, 0.5, 0.6, 0.75), (0.25, 0.4, 0.5, 0.6, 0.75),
                                   (0.75, 0.8, 0.85, 0.9), (1.01,)),
        "snap": itertools.product((0.05, 0.15, 0.25, 0.35, 0.45, 0.55),
                                  (0.25, 0.4, 0.5, 0.6, 0.75), (0.25, 0.4, 0.5, 0.6, 0.75),
                                  (0.75, 0.8, 0.85, 0.9), (0.35, 0.5, 0.65, 0.8, 1.01)),
    }
    with np.load(maps_path) as stored:
        maps = {split: stored[f"trustmark/{split}"].astype(np.float32) for split in SCORED}
    artifacts = {}

    def make_proposals(split: str) -> None:
        start = perf_counter()
        artifacts[split] = list(proposals(adapter, predictor, corpora[split], maps[split]))
        print(f"proposals {split}: {perf_counter() - start:.1f} s", flush=True)

    def masks(split: str, config: tuple[float, ...]) -> np.ndarray:
        full_gate, full_threshold, small_threshold, box_gate, snap_gate = config
        return np.stack([
            select_mask(prob, soft, box, segments, full_gate=full_gate, full_threshold=full_threshold,
                        small_threshold=small_threshold, box_gate=box_gate, snap_gate=snap_gate)
            for prob, (soft, box, segments) in zip(maps[split], artifacts[split])
        ])

    results = {}
    make_proposals("dev")
    target = corpora["dev"].masks
    fitted = {}
    for variant, settings in variants.items():
        if variant == "snap" and predictor is None:
            continue
        fitted[variant] = max(settings, key=lambda c: miou_batch(masks("dev", c), target).mean())
    for split in ("hard", "held-out"):
        make_proposals(split)
    for variant, best in fitted.items():
        results[variant] = {"gates": best, "dev_miou": float(miou_batch(masks("dev", best), target).mean()),
                            "scores": evaluate(corpora, lambda split: masks(split, best), 0.5)}
        if variant == "snap":
            without_snap = (*best[:-1], 1.01)
            results[variant]["snap_changed"] = {
                split: int((masks(split, best) != masks(split, without_snap)).any(axis=(1, 2)).sum())
                for split in SCORED
            }
        print(f"{maps_path.stem} {variant}: {results[variant]['scores']['hard']['miou']:.4f} hard, "
              f"{results[variant]['scores']['held-out']['miou']:.4f} held-out", flush=True)
    suffix = "-stages" if predictor is not None else "-no-sam-stages"
    np.savez_compressed(root / f"{maps_path.stem}{suffix}.npz", **{
        f"{variant}/{split}": masks(split, best) for variant, best in fitted.items() for split in SCORED})
    root.joinpath(f"{maps_path.stem}{suffix}.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work/round4"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--maps", type=Path, nargs="*")
    parser.add_argument("--sam", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    corpora = load(args.work, "trustmark", SCORED)
    adapter = TrustMarkAdapter()
    if args.maps:
        predictor = sam_predictor(args.sam) if args.sam else None
        for path in args.maps:
            fit_and_score(args.work, path, corpora, adapter, predictor)


if __name__ == "__main__":
    main()
