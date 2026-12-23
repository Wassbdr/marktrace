# Find a watermark on your own images

Use Python 3.10 or 3.11. In a clone of this repository:

```sh
python -m pip install '.[app,onnx]' --extra-index-url https://download.pytorch.org/whl/cpu
marktrace-detect path/to/edited.jpg -o found/
```

The first run downloads two files and keeps them: the trained weights of marktrace (49 MB, from the
[release](https://github.com/Wassbdr/marktrace/releases/tag/detector-weights-1), in `~/.cache/marktrace`) and Adobe's
official Q model (65 MB). After that, no network is needed. marktrace checks the SHA-256 of its weights at every start.

On a computer without a network, download `trustmark.pt` from that release elsewhere and copy it to the path that the
error message gives. `MARKTRACE_CACHE` changes the folder and `MARKTRACE_WEIGHTS_URL` the address.

The command prints one line per image and writes two files per image in `found/`:

- `edited-overlay.png`, your image with the marked cells in teal;
- `edited-mask.png`, 128 by 128 cells, white where the mark is predicted.

Give several images at once to load the model only once. A photo without a mark takes the longest, because every part
of it is tried before the answer ([times](../benchmarks/rivals.md)). `-o mask.png` writes just the mask of a single image.

## Read the result

| Printed | Meaning |
|---|---|
| `trustmark mark in part of the image, 12.3% of its area, message 0110…` | A message was read with enough confidence. The mask says where the mark is. |
| `trustmark mark in most of the image` | The message is readable in the whole frame. The mask leaves out the cells that look edited. |
| `no readable mark` | No message passed the confidence gate, and the mask is empty. It does not prove that the image was never marked: small or strongly compressed pieces are often missed (see the [model card](model_card.md)). |

The message is the 61 bits written by the person who marked the image. If they spell printable characters, the text is
shown too; with random bits that text means nothing.

A file that cannot be read is reported on the error output, the other images are still processed, and the command ends
with status 2.

## Use it from a program

`--json` prints one object per image and per line, with the box around the marked cells in pixels of your image:

```sh
marktrace-detect photos/*.jpg --json > found.jsonl
```

```python
from PIL import Image
from marktrace import ProvenanceDetector

detector = ProvenanceDetector.load()
with Image.open("path/to/edited.jpg") as image:
    result = detector.predict(image)
    result.overlay(image).save("overlay.png")
print(result.method, result.area, result.bounds(image.size), result.message)
```

`result.method` is `None` when nothing was found.

## Other ways to run it

- `python task1_watermark_localisation/app.py`, then <http://127.0.0.1:7860>, shows the same result in a web page on
  your machine.
- `marktrace-export detector.onnx` exports the U-Net alone, not the decoder, the confidence gates or the window search.
