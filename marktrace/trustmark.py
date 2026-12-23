"""Adobe TrustMark Q with raw bit logits and BCH message recovery."""

import sys
from collections.abc import Sequence
from contextlib import redirect_stdout

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor
from torchvision.transforms.functional import pil_to_tensor

from marktrace.localize import message_agreement


class TrustMarkAdapter:
    family = "trustmark"
    bits = 100

    def __init__(self) -> None:
        from trustmark import TrustMark

        try:
            with redirect_stdout(sys.stderr):  # it announces its download on stdout, which would break --json
                self.model = TrustMark(model_type="Q", use_ECC=False, device="cpu", loadRemover=False, verbose=False)
        except OSError as exc:
            raise OSError(f"Cannot load the TrustMark Q model (65 MB, downloaded from Adobe on the first run): {exc}. "
                          "Check the network and run the command again.") from exc
        if self.model.encoder is None or self.model.decoder is None:
            raise RuntimeError("Could not load the TrustMark Q weights from Adobe.")
        self.model.decoder.decoder.to(memory_format=torch.channels_last)  # a third less time on a CPU
        self.backbone = self.model.decoder.decoder.decoder

    def embed(self, image: Image.Image, message: NDArray[np.uint8]) -> Image.Image:
        result: Image.Image = self.model.encode(image, "".join(map(str, message)), MODE="binary")
        return result

    def payload(self, bits: NDArray[np.uint8], version: int = 1) -> NDArray[np.uint8]:
        from trustmark.datalayer import DataLayer

        ecc = DataLayer(self.bits, verbose=False, encoding_mode=version)
        return np.asarray(ecc.encode_binary(["".join(map(str, bits))])[0], dtype=np.uint8)

    @torch.inference_mode()
    def logits(self, images: Sequence[Image.Image]) -> Tensor:
        resolution = self.model.model_resolution_dec
        data = torch.stack([
            pil_to_tensor(self.model.get_the_image_for_processing(image).resize(
                (resolution, resolution), Image.Resampling.BILINEAR,
            ))
            for image in images
        ])
        pixels = (data.float() / 127.5 - 1).contiguous(memory_format=torch.channels_last)
        logits: Tensor = self.model.decoder.decoder(pixels)
        return logits

    def recover_all(self, images: Sequence[Image.Image]) -> list[tuple[NDArray[np.uint8], float] | None]:
        """Per image, the error-corrected message and its agreement with the raw logits, if the code is valid."""
        logits = self.logits(images)
        out: list[tuple[NDArray[np.uint8], float] | None] = []
        for row, (bits, valid, version) in zip(logits, self.model.ecc.decode_bitstream((logits > 0).numpy(),
                                                                                       MODE="binary")):
            if not valid:
                out.append(None)
                continue
            message = self.payload(np.fromiter(map(int, bits), dtype=np.uint8), version)
            out.append((message, float(message_agreement(row[None], message)[1][0])))
        return out

    def recover(self, image: Image.Image) -> tuple[NDArray[np.uint8], float] | None:
        return self.recover_all([image])[0]

    def read(self, message: NDArray[np.uint8]) -> tuple[str, str | None]:
        """The data bits of a recovered message, and their text when it is printable."""
        bits, text = (self.model.ecc.decode_bitstream(message[None], MODE=mode)[0][0] for mode in ("binary", "text"))
        text = str(text).rstrip("\0")
        return str(bits), text if text and text.isprintable() and text.isascii() else None

    def decoded_region(self, image: Image.Image) -> tuple[int, int, int, int] | None:
        width, height = self.model.get_the_image_for_processing(image).size
        if (width, height) == image.size:
            return None
        x, y = (image.width - width) // 2, (image.height - height) // 2
        return x, y, x + width, y + height
