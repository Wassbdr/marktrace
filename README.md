# Marktrace

Find which pixels of an edited image still carry an invisible provenance watermark, after splicing, inpainting or cropping.

**1st place overall at the European AI Championship** (AI security, Paris, 21 and 22 November 2026, organised by CISPA and Fraunhofer AISEC with Meta). Team Murmell, 3 people, scored 0.9819 against 0.9153 for 2nd place, among the 44 teams with a score on all three tasks, on the hidden 70 % of the data ([final leaderboard](final_leaderboard.png), [slides](<slides/Murmell - Tasks 1 to 3 (6 min).pdf>)). Wassim Badraoui owned Task 1, watermark localisation, end to end (`0.8328` mIoU). The two teammates led Task 2 (model equality testing) and Task 3 (machine unlearning).

A normal watermark decoder answers "is there a mark?" for a whole image. Once someone pastes a watermarked object into another picture, it cannot say where the mark is. This repository predicts a 128 x 128 mask of the marked cells.

<img src="showcase/demo.gif" alt="Gradio shows the edited image, decoded regime and predicted watermark mask" width="560">

## Quickstart (shipped TrustMark CPU / ONNX detector)

When watermarked images are edited or spliced into third-party media (relevant to provenance verification under EU AI Act Article 50), a global watermark decoder can no longer tell *which pixels* carry the mark. `marktrace-detect` packages a CPU-ready TrustMark decoder + 128x128 U-Net pipeline (with optional ONNX Runtime acceleration):

```sh
python -m pip install -r benchmarks/requirements.txt -e '.[onnx]'
make weights
marktrace-detect task1_watermark_localisation/examples/edited.png --method auto -o mask.png
```

`make weights` downloads the CC0 photo split and official TrustMark Q checkpoint, then trains the local U-Net once on CPU. Note the clear scope split: the packaged `marktrace-detect` CLI and Gradio app (`task1_watermark_localisation/app.py`) ship the **TrustMark** path (abstaining unless a full-frame or local window decode clears its calibrated gate), The three-family model of the benchmark below is not packaged; [`benchmarks/README.md`](benchmarks/README.md) lists the commands that rebuild it.

## Public multi-family benchmark (266 CC0 photos)

Blind localisation (the embedded message is not given to any method) across 266 CC0 photographs with disjoint training and held-out splits. One unified model covers **TrustMark, Watermark Anything (WAM) and PixelSeal** (450 scenes per split, 3 training seeds, 95% bootstrap confidence intervals over images and seeds; full protocol and ablations in [`benchmarks/results.md`](benchmarks/results.md), commands to rebuild it in [`benchmarks/README.md`](benchmarks/README.md)):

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

## Competition and public benchmark are two different measurements

| | Competition, Task 1 | Public benchmark (table above) |
|---|---|---|
| Watermarks | Pixel Seal, TrustMark, StegaStamp | TrustMark, WAM, PixelSeal |
| Images | organisers' data, not in this repository | 266 CC0 photos, synthetic edits |
| Embedded message given to the method | yes | no |
| Score (mIoU) | `0.8328` on the hidden 70 % | `0.5960` on held-out photos |

**The two scores cannot be compared.** StegaStamp is not in the public benchmark because [no licence could be verified for its checkpoint](benchmarks/invisible-sources.md). WAM was not a competition watermark; its own decoder outputs a mask, which gives a native baseline to compare with.

How the competition solution worked: [Task 1 write-up](task1_watermark_localisation/README.md) and [technical report](task1_watermark_localisation/REPORT.md). Tasks 2 and 3 are the teammates' work; the repository has CPU reproductions of their settings on synthetic data (`make task2`, `make task3`, see [`docs/task2.md`](docs/task2.md) and [`docs/task3.md`](docs/task3.md)).

## Documentation & reproduction

- [Tutorial](docs/tutorial.md): CLI, Python API, Gradio UI and ONNX export (`21.62 ms` PyTorch vs `9.99 ms` ONNX Runtime per 128px image on CPU).
- [Model card](docs/model_card.md), [architecture](docs/architecture.md), and [public benchmark sources & licences](benchmarks/invisible-sources.md).
- Quality checks: `make test` and `make lint`.

## Known limits

- The shipped CLI covers TrustMark only and returns an empty mask when no global or local window decode passes its gate (an empty mask does not prove absence of a watermark).
- Full watermarked frames with small inpainted holes (< 3% area) remain the hardest regime (`0.33` held-out `mIoU` on TrustMark, `0.35` on PixelSeal).

[MIT License](LICENSE).
