"""Calibrate unknown-message TrustMark recovery and write the weights and the card that the package ships."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from marktrace.download import DEFAULT_WEIGHTS
from marktrace.invisible_model import ResNetUnet
from marktrace.provenance import Family, Gates, recover_local
from marktrace.trustmark import TrustMarkAdapter

from .invisible_data import DEV, HELD_OUT, MAIN, EditConfig, make_invisible_scene

GATE_KEYS = ("full_gate", "full_threshold", "small_threshold", "box_gate", "snap_gate")


class EccEmbedder:
    family = "trustmark"
    bits = 61

    def __init__(self, adapter: TrustMarkAdapter, marked: bool) -> None:
        self.adapter = adapter
        self.marked = marked

    def embed(self, image: Image.Image, message: NDArray[np.uint8]) -> Image.Image:
        if not self.marked:
            return image.copy()
        return self.adapter.embed(image, self.adapter.payload(message))


def fit_gate(marked: list[float], clean: list[float]) -> tuple[float, int, int]:
    """Gate halfway between the highest false decode and the lowest correct decode above it.

    Scores of -1 mean no valid decode. Returns the gate and the accepted correct and false counts.
    """
    ceiling = max([0.0, *clean])
    above = [value for value in marked if value > ceiling]
    if not above:
        return 1.01, 0, 0
    threshold = round((ceiling + min(above)) / 2, 2)
    return threshold, sum(value >= threshold for value in marked), sum(value >= threshold for value in clean)


def decode_scores(adapter: TrustMarkAdapter, model: Family, config: EditConfig, seed: int, count: int) -> dict:
    """Full-frame and local-window agreement for marked and clean scenes; wrong messages count as false."""
    out: dict[str, list[float]] = {"full_true": [], "full_false": [], "local_true": [], "local_false": []}
    for marked in (True, False):
        embedder = EccEmbedder(adapter, marked)
        for index in range(count):
            scene = make_invisible_scene(embedder, seed, index, config)
            truth = adapter.payload(scene.message)
            full = adapter.recover(scene.image)
            found = recover_local(adapter, scene.image, model.probabilities(scene.image))
            for name, result in (("full", full), ("local", found)):
                correct = marked and result is not None and np.array_equal(result[0], truth)
                if marked:
                    out[f"{name}_true"].append(result[1] if correct and result is not None else -1.0)
                if result is not None and not correct:
                    out[f"{name}_false"].append(result[1])
    return out


def gate_report(scores: dict, confidence: float, local_confidence: float) -> dict:
    """Recall over marked scenes and precision over accepted decodes, without and with local windows."""
    marked = len(scores["full_true"])
    full = [value >= confidence for value in scores["full_true"]]
    either = [a or b >= local_confidence for a, b in zip(full, scores["local_true"])]
    false_full = sum(value >= confidence for value in scores["full_false"])
    false_local = sum(value >= local_confidence for value in scores["local_false"])
    report = {}
    for name, accepted, false in (("full_frame", sum(full), false_full),
                                  ("with_local_windows", sum(either), false_full + false_local)):
        report[name] = {"accepted": accepted, "marked": marked, "false_accepts": false,
                        "recall": accepted / marked,
                        "precision": accepted / (accepted + false) if accepted + false else 1.0}
    return report


def calibrate(adapter: TrustMarkAdapter, model: Family, count: int = 60) -> dict:
    dev = decode_scores(adapter, model, DEV, 202614, count)
    confidence = fit_gate(dev["full_true"], dev["full_false"])[0]
    local_confidence = fit_gate(dev["local_true"], dev["local_false"])[0]
    report = {"confidence": confidence, "local_confidence": local_confidence, "scenes_per_class": count,
              "dev": gate_report(dev, confidence, local_confidence)}
    for split, config, seed in (("hard", MAIN, 202616), ("held-out", HELD_OUT, 202617)):
        report[split] = gate_report(decode_scores(adapter, model, config, seed, count), confidence, local_confidence)
    return report


def half(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convolutions in 16 bits: half the download, loaded back as 32-bit.

    Normalisation statistics stay in 32 bits: some are so small that 16 bits would turn them into zeros.
    """
    return {name: value.half() if value.dim() > 1 else value for name, value in state.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("stages", type=Path)
    parser.add_argument("--resolution", type=int, choices=(128, 256), required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    stages = json.loads(args.stages.read_text())
    variant = max(stages, key=lambda name: stages[name]["dev_miou"])
    adapter = TrustMarkAdapter()
    gates = dict(zip(GATE_KEYS, stages[variant]["gates"]))
    model = ResNetUnet(imagenet=False).eval()
    state = half(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.load_state_dict(state)  # calibrated as shipped, after rounding
    calibration = calibrate(adapter, Family(model, adapter, Gates(confidence=1.01, **gates), args.resolution))
    if not calibration["dev"]["full_frame"]["accepted"]:
        raise SystemExit("No correctly recovered TrustMark messages passed calibration.")
    gates["confidence"] = calibration.pop("confidence")
    gates["local_confidence"] = calibration.pop("local_confidence")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.out)
    checksum = hashlib.sha256(args.out.read_bytes()).hexdigest()
    card = {"resolution": args.resolution, "gates": gates, "product_calibration": calibration,
            "variant": variant, "sha256": checksum}
    args.out.with_suffix(".json").write_text(json.dumps(card, indent=2) + "\n")
    print(json.dumps(card, indent=2), flush=True)


if __name__ == "__main__":
    main()
