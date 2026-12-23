"""Localise the surviving parts of a decoded invisible provenance watermark."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from torch import nn

from marktrace.invisible_model import ResNetUnet
from marktrace.localize import CELLS, Box, BoxMatch, Decoder, crop_cells, probe_boxes, search_box, select_mask
from marktrace.trustmark import TrustMarkAdapter

DEFAULT_WEIGHTS = Path(__file__).with_name("weights") / "trustmark.pt"  # shipped; `make weights` rewrites it


class RecoveringDecoder(Decoder, Protocol):
    def recover(self, image: Image.Image) -> tuple[NDArray[np.uint8], float] | None: ...

    def recover_all(self, images: list[Image.Image]) -> list[tuple[NDArray[np.uint8], float] | None]: ...


@dataclass(frozen=True)
class Gates:
    confidence: float
    full_gate: float
    full_threshold: float
    small_threshold: float
    box_gate: float
    snap_gate: float
    local_confidence: float = 1.01


@dataclass(frozen=True)
class Localisation:
    mask: Image.Image
    method: str | None
    regime: str
    agreement: float | None
    message: str | None = None  # the bits its author wrote, without the error-correction bits
    text: str | None = None  # the same bits as text, when they spell printable characters

    @property
    def area(self) -> float:
        """Share of the image that still carries the mark, between 0 and 1."""
        return float(np.asarray(self.mask).mean() / 255)

    def bounds(self, size: tuple[int, int]) -> Box | None:
        """Smallest box around the marked cells, in pixels of an image of this size."""
        cells = self.mask.getbbox()
        if cells is None:
            return None
        width, height = size
        x0, y0, x1, y1 = (round(value * side / CELLS) for value, side in zip(cells, (width, height) * 2))
        return x0, y0, x1, y1

    def overlay(self, image: Image.Image) -> Image.Image:
        """The image with the marked cells in teal."""
        alpha = self.mask.resize(image.size, Image.Resampling.NEAREST).point(lambda value: value * 0.48)
        return Image.composite(Image.new("RGB", image.size, (0, 250, 186)), image.convert("RGB"), alpha)


@dataclass(frozen=True)
class Family:
    model: nn.Module
    decoder: RecoveringDecoder
    gates: Gates
    resolution: int
    decoded_region: Callable[[Image.Image], Box | None] | None = None
    read: Callable[[NDArray[np.uint8]], tuple[str, str | None]] | None = None

    def found(self, mask: Image.Image, name: str, regime: str, agreement: float,
              message: NDArray[np.uint8]) -> Localisation:
        bits, text = self.read(message) if self.read is not None else (None, None)
        return Localisation(mask, name, regime, agreement, bits, text)

    @torch.inference_mode()
    def probabilities(self, image: Image.Image) -> NDArray[np.float32]:
        resized = image.convert("RGB").resize((self.resolution, self.resolution), Image.Resampling.BILINEAR)
        tensor = torch.from_numpy(np.array(resized)).permute(2, 0, 1)[None].float() / 127.5 - 1
        return self.model(tensor).sigmoid()[0].numpy()


GRID = ((32, 12), (48, 16), (64, 16))  # window edge and stride in cells


def grid_boxes() -> list[Box]:
    return [(x, y, x + edge, y + edge) for edge, stride in GRID
            for y in range(0, CELLS - edge + 1, stride) for x in range(0, CELLS - edge + 1, stride)]


def recover_local(
    decoder: RecoveringDecoder, image: Image.Image, probability: NDArray[np.float32], budget: int = 16,
    batch_size: int = 32,
) -> tuple[NDArray[np.uint8], float, Box] | None:
    """Decode crops around the predicted mask and on a fixed grid; keep the valid message with the highest agreement."""
    boxes = list(dict.fromkeys(probe_boxes(probability)[:budget] + grid_boxes()))
    found = []
    for start in range(0, len(boxes), batch_size):
        batch = boxes[start:start + batch_size]
        found += [(message[0], message[1], box) for box, message in
                  zip(batch, decoder.recover_all([crop_cells(image, box) for box in batch])) if message is not None]
    return max(found, key=lambda match: match[1]) if found else None


class ProvenanceDetector:
    def __init__(self, families: Mapping[str, Family]) -> None:
        self.families = dict(families)

    @classmethod
    def load(cls, weights: str | Path = DEFAULT_WEIGHTS) -> "ProvenanceDetector":
        path = Path(weights)
        card_path = path.with_suffix(".json")
        if not path.is_file() or not card_path.is_file():
            raise FileNotFoundError(f"Missing weights or calibration at {path}. Run `make weights` or pass --weights.")
        card = json.loads(card_path.read_text())
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = ResNetUnet(imagenet=False).eval()
        model.load_state_dict(state)
        decoder = TrustMarkAdapter()
        family = Family(model, decoder, Gates(**card["gates"]), int(card["resolution"]), decoder.decoded_region,
                        decoder.read)
        return cls({"trustmark": family})

    def predict_local(self, rgb: Image.Image, method: str) -> Localisation:
        """Without a confident full-frame decode, accept a message read from a crop and return that crop as the mask."""
        best: tuple[float, str, Box, NDArray[np.uint8]] | None = None
        for name, family in self.families.items():
            if (method != "auto" and method != name) or family.gates.local_confidence > 1:
                continue
            match = recover_local(family.decoder, rgb, family.probabilities(rgb))
            if match is not None and match[1] >= family.gates.local_confidence and (
                    best is None or match[1] - family.gates.local_confidence > best[0]):
                best = match[1] - family.gates.local_confidence, name, match[2], match[0]
        if best is None:
            return Localisation(Image.new("L", (CELLS, CELLS)), None, "no confident decode", None)
        margin, name, box, message = best
        mask = BoxMatch(box, 1.0, 1.0).mask()
        family = self.families[name]
        return family.found(Image.fromarray(mask.astype(np.uint8) * 255), name, "local region",
                            margin + family.gates.local_confidence, message)

    def predict(self, image: Image.Image, method: str = "auto") -> Localisation:
        if method != "auto" and method not in self.families:
            raise ValueError(f"Unsupported method {method!r}. Available methods: {', '.join(self.families)} or auto.")
        rgb = image.convert("RGB")
        candidates = []
        for name, family in self.families.items():
            if method != "auto" and method != name:
                continue
            recovered = family.decoder.recover(rgb)
            if recovered is not None and recovered[1] >= family.gates.confidence:
                candidates.append((name, family, recovered[0], recovered[1]))
        if not candidates:
            return self.predict_local(rgb, method)
        name, family, message, agreement = max(candidates, key=lambda x: x[3] - x[1].gates.confidence)
        gates = family.gates
        region = family.decoded_region(rgb) if family.decoded_region is not None else None
        if region is not None:
            probability = family.probabilities(rgb.crop(region))
            projected = Image.new("L", (CELLS, CELLS))
            x0, y0, x1, y1 = (round(v * CELLS / dim) for v, dim in zip(region, rgb.size * 2))
            if x1 > x0 and y1 > y0:
                pixels = Image.fromarray((probability >= gates.full_threshold).astype(np.uint8) * 255)
                projected.paste(pixels.resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST), (x0, y0))
            return family.found(projected, name, "local region", agreement, message)
        probability = family.probabilities(rgb)
        full = agreement >= gates.full_gate
        box = search_box(family.decoder, rgb, probability, message) if not full and gates.box_gate <= 1 else None
        mask = select_mask(probability, agreement, box, (), full_gate=gates.full_gate,
                           full_threshold=gates.full_threshold, small_threshold=gates.small_threshold,
                           box_gate=gates.box_gate, snap_gate=gates.snap_gate)
        return family.found(Image.fromarray(mask.astype(np.uint8) * 255), name,
                            "full frame with edits" if full else "local region", agreement, message)
