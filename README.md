# Marktrace

Localise surviving invisible provenance watermarks (TrustMark, WAM, PixelSeal) after splicing, inpainting or cropping. Built from our 1st-overall solution at the European AI Championship (organised by CISPA and Fraunhofer AISEC with Meta).

<img src="showcase/demo.gif" alt="Gradio shows the edited image, decoded regime and predicted watermark mask" width="560">

## Quickstart (shipped TrustMark CPU / ONNX detector)

When watermarked images are edited or spliced into third-party media (relevant to provenance verification under EU AI Act Article 50), a global watermark decoder can no longer tell *which pixels* carry the mark. `marktrace-detect` packages a CPU-ready TrustMark decoder + 128x128 U-Net pipeline (with optional ONNX Runtime acceleration):

```sh
python -m pip install -r benchmarks/requirements.txt -e '.[onnx]'
make weights
marktrace-detect task1_watermark_localisation/examples/edited.png --method auto -o mask.png
```

`make weights` downloads the CC0 photo split and official TrustMark Q checkpoint, then trains the local U-Net once on CPU. Note the clear scope split: the packaged `marktrace-detect` CLI and Gradio app (`task1_watermark_localisation/app.py`) ship the **TrustMark** path (abstaining unless a full-frame or local window decode clears its calibrated gate), whereas the three-family unified model below is reproduced via the benchmark harness (`make bench`).

## Public multi-family benchmark (266 CC0 photos)

Blind localisation (no ground-truth bit payload given at test time) across 266 CC0 photographs with disjoint training and held-out splits. One unified model covers **TrustMark, Watermark Anything (WAM) and PixelSeal** (450 scenes per split, 3 training seeds, 95% bootstrap confidence intervals over images and seeds; full protocol and ablations in [`benchmarks/results.md`](benchmarks/results.md)):

| Method | Hard `mIoU` | Held-out `mIoU` [95% CI] |
|---|---:|---:|
| **Marktrace: U-Net fused with decoder evidence** | **0.6508** | **0.5960 [0.5622, 0.6321]** |
| Evidence head without the image | 0.5625 | 0.5172 [0.4971, 0.5380] |
| Each decoder's native localisation | 0.4481 | 0.4749 [0.4534, 0.4968] |
| ImageNet U-Net without decoder evidence | 0.4123 | 0.3617 [0.3349, 0.3898] |
| All-empty baseline | 0.3250 | 0.3066 [0.2916, 0.3196] |

On WAM edits alone, Marktrace reaches **0.8085 [0.7705, 0.8420]** held-out `mIoU` against **0.6229 [0.5858, 0.6602]** for WAM's native mask. On PixelSeal, the held-out margin over local bit agreement (`+0.0293 [-0.0080, +0.0659]`) includes zero.

```text
Edited RGB -+-> family decoder, no message -> evidence maps -+
            |                                                +-> fusion head -> 128 x 128 mask
            +-> ImageNet U-Net -> cell features -------------+
```

## European AI Championship provenance

Team Murmell (3 members) finished **1st overall of 44 teams** (`0.9819` combined score) at the European AI Championship Finals in Paris:

- **Task 1 (post-hoc watermark localisation):** `0.8328` `mIoU` on the hidden 70% test split, designed and implemented end to end by Wassim Badraoui ([competition write-up](task1_watermark_localisation/README.md) and [technical report](task1_watermark_localisation/REPORT.md); zero competition data are used in the CC0 benchmark above).
- **Task 2 (black-box model equality) & Task 3 (machine unlearning forecasting):** built by teammates during the competition and packaged here with synthetic CPU reproductions (`make task2`, `make task3`; see [`docs/task2.md`](docs/task2.md) and [`docs/task3.md`](docs/task3.md)).

## Documentation & reproduction

- [Tutorial](docs/tutorial.md): CLI, Python API, Gradio UI and ONNX export (`21.62 ms` PyTorch vs `9.99 ms` ONNX Runtime per 128px image on CPU).
- [Model card](docs/model_card.md), [architecture](docs/architecture.md), and [public benchmark sources & licences](benchmarks/invisible-sources.md).
- Quality checks: `make test` and `make lint`.

## Known limits

- The shipped CLI covers TrustMark only and returns an empty mask when no global or local window decode passes its gate (an empty mask does not prove absence of a watermark).
- Full watermarked frames with small inpainted holes (< 3% area) remain the hardest regime (`0.33` held-out `mIoU` on TrustMark, `0.35` on PixelSeal).

[MIT License](LICENSE).
