# Marktrace invisible-watermark model card

## Intended use

The product predicts which 128 by 128 cells in an edited image still carry a TrustMark Q watermark.
It does not remove the mark, authenticate an owner or certify that an image is clean. The localizer
uses a 128 px RGB input and a ResNet-50 U-Net initialized from the official TrustMark decoder.

## Data and measurement

The public [protocol and tables](../benchmarks/results.md) use 266 CC0 photos from Wikimedia Commons, split
into 152 training, 38 dev and 76 held-out photos. The product U-Net is trained on 1,200 TrustMark scenes;
dev, hard and held-out have 150 scenes each, balanced across full frames with holes, rectangular pastes and
irregular pastes. [Sources and licences](../benchmarks/invisible-sources.md) list the photo manifest and the
official MIT model terms. No competition photos or messages were used.

The headline benchmark model (one U-Net fused with decoder evidence for TrustMark, WAM and PixelSeal,
0.5960 held-out mIoU) is not the packaged product. The product keeps the TrustMark decoder U-Net, which scores
0.3612 held-out mIoU [0.3263, 0.3971] on its own over three seeds.

The packaged weights were trained again on 23 December 2026 with the same code and seed 0, because the first
file was lost. With gates and box search they score 0.5061 on hard and 0.4362 on held-out when the message is
known, inside the published intervals (0.5038 [0.4870, 0.5204] and 0.4491 [0.4227, 0.4766], three seeds).

## Confidence and failures

The product decodes a BCH message from the full frame and checks soft agreement with its re-encoded bits.
Below the gate it decodes crops around the U-Net mask and on a fixed grid of 142 windows, and uses the best
valid crop as the mask if it passes a second gate. Otherwise it reports `no confident decode` and returns an
empty mask. Each gate sits halfway between the highest false decode and the lowest correct decode above it on
60 marked and 60 unmarked dev scenes: 0.55 for the full frame and 0.84 for crops.

| Split | Decoding | Correct accepts | False accepts | Recall | Precision |
|---|---|---:|---:|---:|---:|
| Hard | Full frame | 17/60 | 0 | 0.283 | 1.000 |
| Hard | Full frame, then local windows | 19/60 | 0 | 0.317 | 1.000 |
| Held-out | Full frame | 4/60 | 0 | 0.067 | 1.000 |
| Held-out | Full frame, then local windows | 13/60 | 0 | 0.217 | 1.000 |

A false accept is a wrong message or any message from an unmarked scene. Zero out of 60 does not mean never:
the first training run, with a crop gate at 0.78, had one on the same held-out scenes. Most marked scenes are still
rejected: small pastes rarely yield a valid BCH decode after crop, resize and JPEG.
A local accept returns the decoded crop as a box, which can include cells outside an irregular paste.
The generator labels where the mark was applied, not where every bit remains recoverable. Synthetic edits of
266 photos with TrustMark Q do not establish accuracy on arbitrary photographs or other decoders.

On very wide or tall inputs, TrustMark Q's official preprocessing decodes a central region rather than
the whole image. If that decode is confident, the product localises within the decoded region and
places its mask back on the original cell grid. Cells outside the decoded view are not assessed.
The showcase is a wide splice that illustrates this case; its centre still has small edited holes
that the predicted mask can miss.

## Rebuild and CPU export

The checkpoint is a file of the release
[`detector-weights-1`](https://github.com/Wassbdr/marktrace/releases/tag/detector-weights-1), downloaded on the first
run. Convolutions are stored in 16 bits, which halves the file. Its calibration card,
`marktrace/weights/trustmark.json`, is in the package and records the SHA-256 digest that the download must have.
`make weights` rebuilds both in `marktrace/weights/`, where they replace the released ones; another
machine gives a different digest and slightly different scores. Do not use weights from an untrusted source.

`marktrace-export detector.onnx` exports just the U-Net and its RGB normalization and sigmoid.
The graph takes float32 NCHW RGB in `[0, 1]` with a dynamic batch axis and emits cell probabilities.
Decoder, gates, window search and overlay run outside the graph.

The U-Net was timed on an Intel Xeon CPU with 8 threads, batch 1 at 128 px, including input normalization
and sigmoid but not file I/O, decoding or the window search: 21.62 ms per image in PyTorch 2.5.1+cpu and
9.99 ms in ONNX Runtime 1.20.1. Maximum absolute difference over 60 hard-set probability maps was 2.4e-07.
