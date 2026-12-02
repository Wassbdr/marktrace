"""Blind evidence maps from a watermark decoder's local bit logits."""

from collections.abc import Callable, Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from marktrace.localize import CELLS

CHANNELS = 9


WINDOWS = ((176, 112), (256, 128), (512, 512))


def window_evidence(decode: Callable[[Tensor], Tensor], image: Tensor, batch_size: int = 32) -> tuple[Tensor, Tensor]:
    """Evidence from a decoder that reads one message per crop, such as TrustMark.

    `decode` maps crops in [0, 1] to bit logits. Per window size: agreement with the estimated message and bit
    confidence, averaged over the windows that cover a cell. The message comes from the most confident windows.
    """
    side = image.shape[-1]
    scale = side / WINDOWS[-1][0]
    boxes = [(round(x * scale), round(y * scale), round(edge * scale))
             for edge, stride in WINDOWS
             for y in range(0, WINDOWS[-1][0] - edge + 1, stride) for x in range(0, WINDOWS[-1][0] - edge + 1, stride)]
    crops = torch.cat([F.interpolate(image[:, :, y:y + edge, x:x + edge], size=(256, 256), mode="bilinear",
                                     align_corners=False, antialias=True) for x, y, edge in boxes])
    soft = torch.cat([decode(batch) for batch in crops.split(batch_size)]).tanh()
    confidence = soft.abs().mean(1)
    sign = torch.ones_like(soft[:1])
    weight = confidence ** 4
    for _ in range(3):
        sign = torch.where((weight[:, None] * soft).sum(0, keepdim=True) >= 0, 1.0, -1.0)
        weight = (soft * sign).mean(1).clamp(min=0) ** 2
    agreement = (soft * sign).mean(1)
    maps = torch.zeros(CHANNELS, side, side)
    cover = torch.zeros(len(WINDOWS), side, side)
    sizes = [edge for edge, _ in WINDOWS]
    for (x, y, edge), agree, sure in zip(boxes, agreement, confidence):
        level = sizes.index(round(edge / scale))
        maps[2 * level, y:y + edge, x:x + edge] += agree
        maps[2 * level + 1, y:y + edge, x:x + edge] += sure
        cover[level, y:y + edge, x:x + edge] += 1
    maps[:2 * len(WINDOWS)] /= cover.repeat_interleave(2, 0).clamp(min=1)
    maps[-1] = agreement.max()
    out = F.interpolate(maps[None], size=(CELLS, CELLS), mode="area")[0]
    return out, sign[0] > 0


def estimate_message(bits: Tensor, rounds: int = 3) -> Tensor:
    """Blind message signs from local bit logits: weight locations by confidence, then by agreement."""
    soft = bits.tanh()
    weight = soft.abs().mean(1, keepdim=True)
    sign = torch.ones_like(soft[:, :, :1, :1])
    for _ in range(rounds):
        total = (weight * soft).sum((2, 3), keepdim=True)
        sign = torch.where(total >= 0, 1.0, -1.0)
        weight = (soft * sign).mean(1, keepdim=True).clamp(min=0)
    return sign


def evidence_maps(passes: Sequence[tuple[Tensor, Tensor | None]]) -> tuple[Tensor, NDArray[np.uint8]]:
    """Evidence on the cell grid and the message it was scored against. The message is read from the image.

    Per pass: soft agreement with the estimated message, bit agreement, bit confidence and the decoder's own
    detection probability if it has one. The last channel is the frame-level agreement.
    """
    sign = estimate_message(passes[-1][0])
    maps = []
    for bits, detection in passes:
        signed = bits * sign
        native = torch.zeros_like(signed[:, 0]) if detection is None else detection.sigmoid() - 0.5
        stack = torch.stack(
            (signed.tanh().mean(1), (signed > 0).float().mean(1) - 0.5, bits.tanh().abs().mean(1), native), dim=1,
        )
        maps.append(F.interpolate(stack, size=(CELLS, CELLS), mode="bilinear", align_corners=False))
    overall = (passes[0][0].flatten(2).mean(-1, keepdim=True)[..., None] * sign).tanh().mean(1, keepdim=True)
    out: Tensor = torch.cat((*maps, overall.expand(-1, 1, CELLS, CELLS)), dim=1)[0]
    return out, (sign[0, :, 0, 0] > 0).numpy().astype(np.uint8)
