"""Score cached probability maps with bootstrap intervals and write benchmarks/results.md."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from marktrace.provenance import DEFAULT_WEIGHTS

from .invisible_bench import fit_threshold
from .invisible_corpus import SCORED, TRAIN, Corpus, load
from .invisible_data import REGIMES
from .invisible_families import FAMILIES
from .metric import miou_batch

SEEDS = (0, 1, 2)
TESTS = ("hard", "held-out")
NAMES = {"trustmark": "TrustMark", "wam": "WAM", "pixelseal": "PixelSeal"}
# label, training scope, model, resolution, updates
LEARNED = (
    ("ImageNet U-Net", "mixed", "imagenet", 128, 1600),
    ("Evidence head", "mixed", "evidence", 128, 1600),
    ("Fused: ImageNet U-Net and evidence", "mixed", "imagenet-fused", 128, 1600),
    ("Fused: TrustMark decoder U-Net and evidence", "mixed", "fused", 128, 1600),
)
FUSED = tuple(spec[0] for spec in LEARNED[2:])
# Seed-0 dev runs of the single-family attempts: label, file stem
ATTEMPTS = {
    "wam": (("Evidence head on WAM extractor outputs, WAM only", "wam-evidence-128-0-800"),
            ("Fused ImageNet U-Net, WAM only", "wam-imagenet-fused-128-0-800"),
            ("Fused ImageNet U-Net, three families", "trustmark+wam+pixelseal-imagenet-fused-128-0-1600")),
    "trustmark": (("ImageNet U-Net, TrustMark only", "trustmark-imagenet-128-0-800"),
                  ("TrustMark decoder U-Net, TrustMark only", "trustmark-decoder-128-0-800"),
                  ("Evidence head, TrustMark only", "trustmark-evidence-128-0-800"),
                  ("Fused decoder U-Net, TrustMark only", "trustmark-fused-128-0-800"),
                  ("Fused ImageNet U-Net, three families", "trustmark+wam+pixelseal-imagenet-fused-128-0-1600")),
    "pixelseal": (("Evidence head, PixelSeal only", "pixelseal-evidence-128-0-600"),
                  ("Fused ImageNet U-Net, PixelSeal only", "pixelseal-imagenet-fused-128-0-800"),
                  ("Fused ImageNet U-Net, three families", "trustmark+wam+pixelseal-imagenet-fused-128-0-1600")),
}
NATIVE = {"wam": "WAM native mask", "trustmark": "TrustMark window agreement", "pixelseal": "PixelSeal bit agreement"}
Scores = dict[str, NDArray[np.float64]]


def interval(scores: NDArray[np.float64], draws: int = 2000) -> tuple[float, float, float]:
    """Mean and percentile bootstrap 95% interval over seeds (rows) and images (columns)."""
    rng = np.random.default_rng(0)
    seeds, images = scores.shape
    rows = rng.integers(seeds, size=(draws, seeds))
    columns = rng.integers(images, size=(draws, images))
    means = np.array([scores[r][:, c].mean() for r, c in zip(rows, columns)])
    low, high = np.percentile(means, (2.5, 97.5))
    return float(scores.mean()), float(low), float(high)


def cell(scores: NDArray[np.float64], signed: bool = False) -> str:
    mean, low, high = interval(scores)
    sign = "+" if signed else ""
    return f"{mean:{sign}.4f} [{low:{sign}.4f}, {high:{sign}.4f}]"


def score_maps(maps: dict[str, NDArray], corpora: dict[str, Corpus]) -> tuple[Scores, float]:
    threshold = fit_threshold(maps["dev"], corpora["dev"].masks)
    return {split: miou_batch(maps[split] >= threshold, corpora[split].masks) for split in SCORED}, threshold


def references(family: str, corpora: dict[str, Corpus]) -> dict[str, Scores]:
    rows: dict[str, Scores] = {
        "All-empty": {s: miou_batch(np.zeros_like(c.masks), c.masks)[None] for s, c in corpora.items()},
        "All-full": {s: miou_batch(np.ones_like(c.masks), c.masks)[None] for s, c in corpora.items()},
    }
    channel = 3 if family == "wam" else 2 if family == "trustmark" else 4
    maps = {split: corpus.evidence[:, channel].astype(np.float32) for split, corpus in corpora.items()}
    if family == "wam":
        rows["WAM native mask, threshold 0.5"] = {s: miou_batch(maps[s] >= 0, corpora[s].masks)[None] for s in SCORED}
    low, high = np.percentile(maps["dev"], (0.5, 99.5))
    scaled = {split: np.clip((values - low) / (high - low), 0, 1) for split, values in maps.items()}
    scores, _ = score_maps(scaled, corpora)
    rows[NATIVE[family] + ", dev threshold"] = {split: values[None] for split, values in scores.items()}
    return rows


def learned(work: Path, family: str, corpora: dict[str, Corpus], spec: tuple) -> Scores | None:
    _, scope, model, resolution, updates = spec
    scope = "+".join(FAMILIES) if scope == "mixed" else family if scope == "own" else scope
    if family not in scope.split("+"):
        return None
    runs = []
    for seed in SEEDS:
        path = work / f"{scope}-{model}-{resolution}-{seed}-{updates}.npz"
        if not path.is_file():
            return None
        with np.load(path) as stored:
            runs.append(score_maps({s: stored[f"{family}/{s}"].astype(np.float32) for s in SCORED}, corpora)[0])
    return {split: np.stack([run[split] for run in runs]) for split in SCORED}


def known_message(work: Path, corpora: dict[str, Corpus]) -> dict[str, Scores]:
    labels = {"regime": "Decoder U-Net and global decode regime", "boxes": "Regime and box search"}
    runs: dict[str, list[Scores]] = {"TrustMark decoder U-Net": [], **{label: [] for label in labels.values()}}
    for seed in SEEDS:
        stem = work / f"trustmark-decoder-128-{seed}-1600"
        if not stem.with_name(stem.name + "-no-sam-stages.npz").is_file():
            return {}
        with np.load(stem.with_suffix(".npz")) as stored:
            runs["TrustMark decoder U-Net"].append(
                score_maps({s: stored[f"trustmark/{s}"].astype(np.float32) for s in SCORED}, corpora)[0])
        with np.load(stem.with_name(stem.name + "-no-sam-stages.npz")) as stored:
            for variant, label in labels.items():
                runs[label].append({s: miou_batch(stored[f"{variant}/{s}"], corpora[s].masks) for s in SCORED})
    return {label: {split: np.stack([run[split] for run in rows]) for split in SCORED} for label, rows in runs.items()}


def table(rows: dict[str, Scores]) -> str:
    lines = ["| Method | Dev mIoU | Hard mIoU [95% CI] | Held-out mIoU [95% CI] |", "|---|---:|---:|---:|"]
    for name, scores in rows.items():
        lines.append(f"| {name} | {scores['dev'].mean():.4f} | {cell(scores['hard'])} | {cell(scores['held-out'])} |")
    return "\n".join(lines)


def difference(a: Scores, b: Scores, split: str) -> str:
    return cell(a[split] - b[split], signed=True)


def pooled(rows: list[Scores]) -> Scores:
    seeds = max(len(scores["dev"]) for scores in rows)
    return {split: np.concatenate([np.broadcast_to(scores[split], (seeds, scores[split].shape[1]))
                                   for scores in rows], axis=1) for split in SCORED}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work/round4"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "benchmarks")
    parser.add_argument("--card", type=Path, default=DEFAULT_WEIGHTS.with_suffix(".json"))
    parser.add_argument("--timing", type=Path, default=Path("work/round4/localizer.json"))
    args = parser.parse_args()
    families = {}
    for family in FAMILIES:
        corpora = load(args.work, family, SCORED)
        rows = references(family, corpora)
        for spec in LEARNED:
            scores = learned(args.work, family, corpora, spec)
            if scores is not None:
                rows[spec[0]] = scores
        families[family] = rows
    mixed = {}
    for name in ("All-empty", "All-full", "Decoder's own localisation, dev threshold", *(s[0] for s in LEARNED)):
        parts = [rows.get(name) or rows.get(NATIVE[family] + ", dev threshold")
                 for family, rows in families.items()]
        if all(name in rows or name.startswith("Decoder") for rows in families.values()):
            mixed[name] = pooled([part for part in parts if part is not None])
    final = max(FUSED, key=lambda name: mixed[name]["dev"].mean())
    count = len(families["trustmark"][final]["hard"][0])
    lines = [
        "# Invisible watermark localisation on CPU",
        "Blind setting: no method receives the embedded message. Photos are CC0 from Wikimedia Commons "
        "([manifest](photos.csv)); the held-out and dev photos are disjoint from the training photos. "
        "See the [sources and licences](invisible-sources.md) and [commands](README.md).",
        f"Scenes per family: {', '.join(f'{NAMES[f]} {TRAIN[f]}' for f in FAMILIES)} for training and {count} each "
        "for dev, hard and held-out, balanced over three edit regimes. Hard shares the training photos and edit "
        "ranges. Held-out uses unseen photos and stronger JPEG, crop and resampling. Thresholds are fit on dev only. "
        "The watermark family of each image is given to every method (it selects the decoder); the message is not. "
        "Every learned row is one model trained on all three families with seeds 0, 1 and 2. "
        "Brackets are percentile bootstrap 95% intervals over images and seeds (2,000 draws).",
        "## One model, three families (headline)",
        table(mixed),
    ]
    lines.append(f"Frozen choice: {final} has the higher pooled dev mIoU of the two fused rows and is the marktrace "
                 "model in every comparison below.")
    best = max((name for name in mixed if name not in FUSED),
               key=lambda name: mixed[name]["held-out"].mean())
    lines.append(f"Held-out difference between the marktrace model and the strongest other row ({best}): "
                 f"{difference(mixed[final], mixed[best], 'held-out')}.")
    for family, rows in families.items():
        lines += [f"## {NAMES[family]}", table(rows)]
        native = rows[NATIVE[family] + ", dev threshold"]
        lines.append(f"Marktrace model minus {NATIVE[family]} (dev threshold): hard "
                     f"{difference(rows[final], native, 'hard')}, held-out "
                     f"{difference(rows[final], native, 'held-out')}.")
        lines.append("Held-out mIoU of the marktrace model by regime: " + ", ".join(
            f"{regime} {rows[final]['held-out'][:, i::3].mean():.4f}" for i, regime in enumerate(REGIMES)) + ".")
    lines += ["## Ablation: what each stage adds",
              "Paired differences on the pooled three-family images, same bootstrap.",
              "| Step | Hard mIoU change [95% CI] | Held-out mIoU change [95% CI] |", "|---|---:|---:|"]
    steps = [("All-empty", "ImageNet U-Net"), ("ImageNet U-Net", FUSED[0]), ("Evidence head", FUSED[0]),
             (FUSED[0], FUSED[1])]
    for before, after in steps:
        if before in mixed and after in mixed:
            lines.append(f"| {before} to {after} | {difference(mixed[after], mixed[before], 'hard')} | "
                         f"{difference(mixed[after], mixed[before], 'held-out')} |")
    lines += ["## Single-family attempts (dev, seed 0)",
              "Shorter runs used to choose the design before any hard or held-out image was scored.",
              "| Family | Attempt | Dev mIoU |", "|---|---|---:|"]
    for family, attempts in ATTEMPTS.items():
        for label, name in attempts:
            path = args.work / f"{name}.json"
            if path.is_file():
                lines.append(f"| {NAMES[family]} | {label} | {json.loads(path.read_text())['dev'][family]['miou']:.4f} |")
    chain = known_message(args.work, load(args.work, "trustmark", SCORED))
    if chain:
        lines += ["## TrustMark with the known message (round 3 chain)",
                  "Not blind: the decoder U-Net (TrustMark scenes only) is followed by gates and a box search that "
                  "score crops against the true message. Gates are fit on dev. Kept for comparison with round 3 "
                  "and because the product localiser is this U-Net.",
                  table(chain)]
    showcase = [{"label": "Task 1: blind mIoU on unseen photos, TrustMark + WAM + PixelSeal pooled",
                 "value": f"{cell(mixed[final]['held-out'])} vs {mixed[best]['held-out'].mean():.4f} ({best})",
                 "command": "See benchmarks/README.md",
                 "setup": f"One model, three seeds, {3 * count} held-out scenes, 128 px, bootstrap 95% interval"}]
    if args.card.is_file():
        card = json.loads(args.card.read_text())
        gate = card["product_calibration"]
        lines += ["## Product decode gate",
                  f"The product does not know the message. It accepts a full-frame BCH decode at agreement "
                  f"{card['gates']['confidence']:.2f} or, failing that, a decode of a crop (boxes around the U-Net mask plus a fixed grid of 142 windows) at "
                  f"{card['gates']['local_confidence']:.2f}. Each gate sits halfway between the highest false decode and "
                  f"the lowest correct decode above it on {gate['scenes_per_class']} marked and "
                  f"{gate['scenes_per_class']} unmarked dev scenes. A false "
                  "accept is a wrong message or any message from an unmarked scene. Recall is over marked scenes, "
                  "precision over accepted decodes. These are the weights that the package ships.",
                  "| Split | Decoding | Accepted | False accepts | Recall | Precision |", "|---|---|---:|---:|---:|---:|"]
        for split in ("dev", "hard", "held-out"):
            for key, label in (("full_frame", "Full frame"), ("with_local_windows", "Full frame, then local windows")):
                row = gate[split][key]
                lines.append(f"| {split} | {label} | {row['accepted']}/{row['marked']} | {row['false_accepts']} | "
                             f"{row['recall']:.3f} | {row['precision']:.3f} |")
        held = gate["held-out"]
        showcase.append({"label": "Task 1: unknown-message decode acceptance on held-out (full frame / with local windows)",
                         "value": f"{held['full_frame']['accepted']}/{held['full_frame']['marked']} / "
                                  f"{held['with_local_windows']['accepted']}/{held['with_local_windows']['marked']}",
                         "command": "make weights",
                         "setup": f"Gates fit on dev; held-out false accepts: {held['with_local_windows']['false_accepts']}"})
    if args.timing.is_file():
        timing = json.loads(args.timing.read_text())
        lines += ["## Latency",
                  f"Product U-Net, batch 1, {timing['resolution']} px, {timing['hardware']}, {timing['threads']} threads: "
                  f"PyTorch {timing['pytorch_ms']:.2f} ms, ONNX Runtime {timing['onnxruntime_ms']:.2f} ms per image."]
        showcase.append({"label": "Task 1: U-Net latency (PyTorch / ONNX Runtime)",
                         "value": f"{timing['pytorch_ms']:.2f} / {timing['onnxruntime_ms']:.2f} ms per image",
                         "command": "See benchmarks/README.md",
                         "setup": f"Batch 1, {timing['resolution']} px, {timing['hardware']}, {timing['threads']} threads"})
    summary = {
        "final": final,
        "showcase_results": showcase,
        "rows": {family: {name: {split: interval(scores[split]) for split in TESTS} for name, scores in rows.items()}
                 for family, rows in {**families, "mixed": mixed}.items()},
    }
    text = "\n\n".join(lines).replace("|\n\n|", "|\n|") + "\n"
    args.output.joinpath("results.md").write_text(text)
    args.output.joinpath("invisible.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(text)


if __name__ == "__main__":
    main()
