# Murmell

Murmell finds which parts of a spliced, inpainted, or cropped image still carry an invisible provenance watermark.

<img src="showcase/demo.gif" alt="Gradio shows the edited image, decoded regime and predicted watermark mask" width="560">

```sh
python -m pip install -r benchmarks/requirements.txt -e .
make weights
murmell-detect task1_watermark_localisation/examples/edited.png --method auto -o mask.png
```

The CPU rebuild downloads the CC0 photos and the official TrustMark Q weights, then trains the product U-Net once.

**Public benchmark:** blind localisation (the message is not given) on 266 CC0 photos, with held-out photos
disjoint from training. One model covers TrustMark, WAM and PixelSeal; 450 scenes per split, three training seeds,
bootstrap 95% intervals over images and seeds. See the [protocol, per-family tables and ablation](benchmarks/results.md).

| Method | Hard mIoU | Held-out mIoU [95% CI] |
|---|---:|---:|
| Murmell: U-Net fused with decoder evidence | 0.6508 | 0.5960 [0.5622, 0.6321] |
| Evidence head without the image | 0.5625 | 0.5172 [0.4971, 0.5380] |
| Each decoder's own localisation | 0.4481 | 0.4749 [0.4534, 0.4968] |
| ImageNet U-Net without evidence | 0.4123 | 0.3617 [0.3349, 0.3898] |
| All-empty | 0.3250 | 0.3066 [0.2916, 0.3196] |

On WAM images alone, held-out: Murmell 0.8085 [0.7705, 0.8420], WAM native mask 0.6229 [0.5858, 0.6602].
On PixelSeal the held-out margin over bit agreement is +0.0293 [-0.0080, +0.0659], which includes zero.

```text
Edited RGB -+-> family decoder, no message -> evidence maps -+
            |                                                +-> fusion head -> 128 x 128 mask
            +-> ImageNet U-Net -> cell features -------------+
```

**Competition:** team of 3, 1st overall of 44 teams, in the event organised by CISPA and Fraunhofer AISEC with Meta.
The team placed **2nd on Task 1**. The [competition write-up](task1_watermark_localisation/README.md) is separate
from the public benchmark; no competition data were used for the latter.

## Use and reproduce

- [Tutorial](docs/tutorial.md): CLI, Python API, Gradio and ONNX export on your own images.
- [Model card](docs/model_card.md): calibration, known limitations and CPU runtime.
- [Benchmark sources and licences](benchmarks/invisible-sources.md): public images, official embedders and checkpoints.
- [Architecture](docs/architecture.md): regeneration, inputs and evaluation isolation.
- Run `make install`, `make test` and `make lint` for development, or `make showcase` to rebuild the demo.

## Other tasks

| Task | Run | Guide |
|---|---|---|
| 2. Model equality | `make task2` | [Synthetic endpoint benchmark](docs/task2.md) |
| 3. Unlearning | `make task3` | [Synthetic refit backtest](docs/task3.md) |

## Roadmap and known limitations

- The packaged product covers TrustMark only and abstains unless a full-frame or local decode passes its gate.
  The three-family fused model is a benchmark result, not yet in the CLI.
- Full frames with small holes are the weakest regime: held-out mIoU 0.33 on TrustMark and 0.35 on PixelSeal.
- All scenes are synthetic edits of 266 photos. Task 2 and Task 3 use simulations.
- The earlier visible-watermark detector is a different product, preserved in [experiments/visible](experiments/visible/).

[MIT licence](LICENSE).
