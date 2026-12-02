"""Train one localiser on the public invisible-watermark corpora and cache its probability maps."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

from marktrace.invisible_model import ResNetUnet
from marktrace.trustmark import TrustMarkAdapter

from .invisible_corpus import SCORED, Corpus, load
from .invisible_data import CELLS, REGIMES, SIZE
from .invisible_families import CHANNELS, FAMILIES
from .metric import miou_batch

MODELS = {
    # name: (initial encoder, uses evidence maps, uses the image)
    "imagenet": ("imagenet", False, True),
    "decoder": ("trustmark", False, True),
    "evidence": (None, True, False),
    "imagenet-fused": ("imagenet", True, True),
    "fused": ("trustmark", True, True),
}


class EvidenceHead(nn.Module):
    """Mask from the evidence maps alone."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for index, dilation in enumerate((1, 2, 4, 8, 1)):
            layers += [nn.Conv2d(channels if index == 0 else 48, 48, 3, padding=dilation, dilation=dilation),
                       nn.GroupNorm(8, 48), nn.ReLU()]
        self.layers = nn.Sequential(*layers, nn.Conv2d(48, 1, 1))

    def forward(self, x: Tensor, evidence: Tensor, cells: int = CELLS) -> Tensor:
        out: Tensor = self.layers(evidence)[:, 0]
        return out


def build_model(name: str) -> nn.Module:
    initial, fused, image = MODELS[name]
    if not image:
        return EvidenceHead(CHANNELS + len(FAMILIES))
    backbone = TrustMarkAdapter().backbone if initial == "trustmark" else None
    return ResNetUnet(backbone, evidence=CHANNELS + len(FAMILIES) if fused else 0)


class Data:
    """Images, masks and evidence of one split for one or more families, with a one-hot family code."""

    def __init__(self, corpora: list[tuple[str, Corpus]]) -> None:
        self.images = torch.from_numpy(np.concatenate([corpus.images for _, corpus in corpora]))
        self.masks = torch.from_numpy(np.concatenate([corpus.masks for _, corpus in corpora]))
        self.evidence = torch.from_numpy(np.concatenate([corpus.evidence for _, corpus in corpora]))
        self.family = torch.cat([torch.full((len(corpus.masks),), FAMILIES.index(name)) for name, corpus in corpora])

    def batch(self, index: Tensor, model: str, crop: int, resolution: int, rng: torch.Generator | None = None):
        """Model inputs for the chosen rows: a random cell-aligned crop when training, the whole frame otherwise."""
        step = SIZE // CELLS
        size = crop // step
        x, y = (torch.randint(CELLS - size + 1, (2,), generator=rng).tolist() if rng is not None else (0, 0))
        images = self.images[index][:, y * step:(y + size) * step, x * step:(x + size) * step]
        images = images.permute(0, 3, 1, 2).float() / 255
        if resolution != crop:
            images = F.interpolate(images, size=(resolution, resolution), mode="bilinear", align_corners=False,
                                   antialias=True)
        if MODELS[model][0] == "trustmark":
            images = images * 2 - 1
        else:
            images = (images - images.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]) / images.new_tensor(
                (0.229, 0.224, 0.225))[None, :, None, None]
        evidence = self.evidence[index][:, :, y:y + size, x:x + size].float()
        code = F.one_hot(self.family[index], len(FAMILIES)).float()[:, :, None, None].expand(-1, -1, size, size)
        return images, torch.cat((evidence, code), dim=1), self.masks[index][:, y:y + size, x:x + size].float(), size


def train(model: nn.Module, data: Data, name: str, *, seed: int, updates: int, batch_size: int, crop: int,
          resolution: int) -> float:
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    rng = torch.Generator().manual_seed(seed)
    start = perf_counter()
    model.train()
    for step in range(updates):
        index = torch.randint(len(data.masks), (batch_size,), generator=rng)
        images, evidence, targets, cells = data.batch(index, name, crop, resolution, rng)
        logits = model(images, evidence, cells)
        probability, truth = logits.sigmoid().flatten(1), targets.flatten(1)
        dice = (2 * (probability * truth).sum(1) + 1) / (probability.sum(1) + truth.sum(1) + 1)
        loss = F.binary_cross_entropy_with_logits(logits, targets) + 1 - dice.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 100 == 0:
            print(f"step {step + 1}/{updates}: loss={loss.item():.4f}, elapsed={perf_counter() - start:.1f} s",
                  flush=True)
    return perf_counter() - start


@torch.inference_mode()
def predict(model: nn.Module, data: Data, name: str, resolution: int, batch_size: int = 2) -> NDArray[np.float32]:
    model.eval()
    out = []
    for index in torch.arange(len(data.masks)).split(batch_size):
        images, evidence, _, cells = data.batch(index, name, SIZE, resolution)
        out.append(model(images, evidence, cells).sigmoid())
    return torch.cat(out).numpy()


def fit_threshold(probabilities: NDArray, masks: NDArray) -> float:
    return float(max(np.linspace(0.05, 0.95, 37), key=lambda t: miou_batch(probabilities >= t, masks).mean()))


def summarise(prediction: NDArray, masks: NDArray) -> dict[str, float]:
    mask = np.asarray(masks, dtype=bool)
    pred = np.asarray(prediction, dtype=bool)
    marked = mask.any(axis=(1, 2))
    intersection = (pred & mask).sum(axis=(1, 2))
    union = (pred | mask).sum(axis=(1, 2))
    return {
        "miou": float(miou_batch(pred, mask).mean()),
        "foreground_iou": float((intersection[marked] / union[marked]).mean()) if marked.any() else 0.0,
    }


def evaluate(corpora: dict[str, Corpus], transform: Callable[[str], NDArray], threshold: float) -> dict[str, dict]:
    out = {}
    for split in ("hard", "held-out"):
        pred = transform(split) >= threshold
        masks = corpora[split].masks
        out[split] = summarise(pred, masks)
        out[split]["regimes"] = {name: summarise(pred[i::3], masks[i::3]) for i, name in enumerate(REGIMES)}
    return out


def stem(args: argparse.Namespace) -> Path:
    scope = "+".join(args.family)
    return args.work / f"{scope}-{args.model}-{args.resolution}-{args.seed}-{args.updates}"


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    corpora = {family: load(args.work, family) for family in args.family}
    model = build_model(args.model)
    crop = SIZE if args.resolution < 256 else args.crop
    seconds = train(model, Data([(family, corpora[family]["train"]) for family in args.family]), args.model,
                    seed=args.seed, updates=args.updates, batch_size=args.batch_size, crop=crop,
                    resolution=args.resolution if args.resolution < 256 else crop)
    path = stem(args)
    torch.save(model.state_dict(), path.with_suffix(".pt"))
    resolution = args.resolution if args.resolution < 256 else SIZE
    maps = {f"{family}/{split}": predict(model, Data([(family, corpora[family][split])]), args.model, resolution)
            for family in args.family for split in SCORED}
    np.savez(path.with_suffix(".npz"), **{key: value.astype(np.float16) for key, value in maps.items()})
    report: dict = {"training_seconds": seconds, "threads": args.threads, "dev": {}}
    for family in args.family:
        masks = corpora[family]["dev"].masks
        threshold = fit_threshold(maps[f"{family}/dev"], masks)
        scores = miou_batch(maps[f"{family}/dev"] >= threshold, masks)
        report["dev"][family] = {"threshold": threshold, "miou": float(scores.mean()),
                                 **{regime: float(scores[i::3].mean()) for i, regime in enumerate(REGIMES)}}
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{path.name}: trained in {seconds:.0f} s; dev {json.dumps(report['dev'])}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work/round4"))
    parser.add_argument("--family", choices=FAMILIES, nargs="+", default=["trustmark"])
    parser.add_argument("--model", choices=tuple(MODELS), default="fused")
    parser.add_argument("--resolution", type=int, choices=(128, 512), default=512,
                        help="128 resizes the frame; 512 trains on native-resolution crops and predicts the frame")
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
