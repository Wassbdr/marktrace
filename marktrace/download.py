"""Find the trained weights. The first run downloads them, checks them and keeps them in the user's cache."""

import hashlib
import json
import os
import sys
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

DEFAULT_WEIGHTS = Path(__file__).with_name("weights") / "trustmark.pt"  # only there after `make weights`
RELEASE = "https://github.com/Wassbdr/marktrace/releases/download/detector-weights-1/trustmark.pt"


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def cached_weights(expected: str) -> Path:
    """The released file with this SHA-256, downloaded only when the cache does not hold it."""
    folder = Path(os.getenv("MARKTRACE_CACHE") or Path.home() / ".cache" / "marktrace")
    target = folder / f"trustmark-{expected[:12]}.pt"
    if target.is_file() and checksum(target) == expected:
        return target
    url = os.getenv("MARKTRACE_WEIGHTS_URL") or RELEASE
    folder.mkdir(parents=True, exist_ok=True)
    print(f"marktrace: first run, downloading the trained weights (49 MB) from {url}", file=sys.stderr, flush=True)
    handle, name = tempfile.mkstemp(dir=folder, suffix=".part")
    part = Path(name)
    try:
        with os.fdopen(handle, "wb") as file, urlopen(url, timeout=30) as response:
            while chunk := response.read(1 << 20):
                file.write(chunk)
        if checksum(part) != expected:
            raise ValueError(f"The weights downloaded from {url} are incomplete or not the expected file "
                             "(wrong SHA-256). Nothing was kept. Run the command again.")
        part.replace(target)
    except (OSError, HTTPException) as exc:
        raise OSError(f"Cannot download the trained weights from {url} ({exc}). The network is needed for the first "
                      f"run only. Without it, copy that file from another computer to {target}") from exc
    finally:
        part.unlink(missing_ok=True)
    return target


def find_weights(weights: str | Path = DEFAULT_WEIGHTS) -> tuple[Path, Path]:
    """The weights and their calibration card. Only the default weights can be downloaded."""
    path = Path(weights)
    card = path.with_suffix(".json")
    if not card.is_file() or not (path.is_file() or path == DEFAULT_WEIGHTS):
        raise FileNotFoundError(f"Missing weights or calibration at {path}. Pass --weights with a .pt file that has "
                                "its .json card next to it, or leave it out to use the released weights.")
    if path.is_file():
        return path, card
    return cached_weights(json.loads(card.read_text())["sha256"]), card
