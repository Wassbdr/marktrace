"""Official decoders as local evidence: per-location bit logits scored against a message read from the same image."""

import os
import sys
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor
from torch.nn import functional as F
from torchvision.transforms.functional import pil_to_tensor

from marktrace.evidence import CHANNELS, evidence_maps, window_evidence
from marktrace.trustmark import TrustMarkAdapter

from .invisible_data import SIZE

FAMILIES = ("trustmark", "wam", "pixelseal")
__all__ = ["CHANNELS", "FAMILIES", "load_family"]


class TrustMarkFamily(TrustMarkAdapter):
    def decode(self, crops: Tensor) -> Tensor:
        out: Tensor = self.model.decoder.decoder(crops * 2 - 1)
        return out


class MetaFamily:
    """WAM or PixelSeal from an official source checkout and its MIT checkpoint."""

    def __init__(self, family: str, source: Path, weights: Path) -> None:
        self.family = family
        previous = Path.cwd()
        sys.path.insert(0, str(source))
        os.chdir(source)
        try:
            if family == "wam":
                from notebooks.inference_utils import load_model_from_checkpoint

                self.model = load_model_from_checkpoint("checkpoints/params.json", str(weights)).eval()
                self.bits = 32
            else:
                from videoseal.utils.cfg import setup_model_from_checkpoint

                self.model = setup_model_from_checkpoint(str(weights)).eval()
                self.bits = 256
        finally:
            os.chdir(previous)
        self.mean = torch.tensor((0.485, 0.456, 0.406))[None, :, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225))[None, :, None, None]

    def prepare(self, images: Tensor) -> Tensor:
        return (images - self.mean) / self.std if self.family == "wam" else images

    @torch.inference_mode()
    def embed(self, image: Image.Image, message: NDArray[np.uint8]) -> Image.Image:
        x = self.prepare(pil_to_tensor(image)[None].float() / 255)
        options = {} if self.family == "wam" else {"is_video": False}
        y = self.model.embed(x, torch.as_tensor(message).float()[None], **options)["imgs_w"]
        if self.family == "wam":
            y = y * self.std + self.mean
        return Image.fromarray(y[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy())

    @torch.inference_mode()
    def local(self, images: Tensor) -> tuple[Tensor, Tensor | None]:
        """Bit logits per location, and WAM's own detection logit. Inputs are in [0, 1]."""
        if self.family == "wam":
            edge = self.model.img_size_extractor
            tiles = images.unfold(2, edge, edge).unfold(3, edge, edge)
            rows, columns = tiles.shape[2:4]
            flat = tiles.permute(0, 2, 3, 1, 4, 5).reshape(-1, 3, edge, edge)
            out = self.model.detector(self.prepare(flat))
            out = out.reshape(len(images), rows, columns, -1, edge, edge).permute(0, 3, 1, 4, 2, 5)
            out = out.reshape(len(images), -1, rows * edge, columns * edge)
            return out[:, 1:], out[:, 0]
        detector = self.model.detector
        features = detector.pixel_decoder.output_upscaling(detector.convnext(detector.preprocess(images)))
        return detector.pixel_decoder.linear(features.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)[:, 1:], None

    @torch.inference_mode()
    def logits(self, images: list[Image.Image]) -> Tensor:
        batch = torch.stack([pil_to_tensor(image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR))
                             for image in images]).float() / 255
        return self.local(batch)[0].flatten(2).mean(-1)


def load_family(family: str):
    if family == "trustmark":
        return TrustMarkFamily()
    variable = "WAM_ROOT" if family == "wam" else "VIDEOSEAL_ROOT"
    weights = "WAM_WEIGHTS" if family == "wam" else "PIXELSEAL_WEIGHTS"
    if variable not in os.environ or weights not in os.environ:
        raise SystemExit(f"Set {variable} to the official source checkout and {weights} to its MIT checkpoint.")
    return MetaFamily(family, Path(os.environ[variable]).resolve(), Path(os.environ[weights]).resolve())


@torch.inference_mode()
def evidence(family, image: NDArray[np.uint8]) -> tuple[NDArray[np.float16], NDArray[np.uint8]]:
    """Evidence maps and the estimated message of one benchmark frame. The embedded message is not an input."""
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float() / 255
    if isinstance(family, TrustMarkFamily):
        maps, bits = window_evidence(family.decode, x)
        return maps.numpy().astype(np.float16), bits.numpy().astype(np.uint8)
    half = F.interpolate(x, size=(SIZE // 2, SIZE // 2), mode="bilinear", align_corners=False, antialias=True)
    maps, message = evidence_maps([family.local(half), family.local(x)])
    return maps.numpy().astype(np.float16), message
