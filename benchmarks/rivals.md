# marktrace and the trustmark package

Regenerate with `make rivals`. Per-image results: [rivals.json](rivals.json).

No method is told the message, nor whether there is one. Masks are scored on 128 by 128 cells against the pixels
where the mark was applied. Photos were never used for training. Images come in a fixed order. Brackets are
bootstrap 95% intervals over images.

trustmark 0.9.2, torch 2.5.1+cpu, AMD Ryzen 5 5600H with Radeon Graphics, 8 threads.

## Edited images

60 edited images with a TrustMark Q message and the same 60 without (held-out
setting, seed 202617). An empty mask is right on an image without a mark, so the empty row is the score to beat.

| Method | mIoU, marked images | mIoU, all images | Marked images where it finds something | False alarms |
|---|---:|---:|---:|---:|
| marktrace | 0.3971 [0.3405, 0.4514] | 0.6986 [0.6391, 0.7598] | 13/60 | 0/60 |
| trustmark, whole image | 0.3346 [0.2989, 0.3691] | 0.6673 [0.6057, 0.7296] | 4/60 | 0/60 |
| trustmark, 142 windows | 0.3532 [0.3158, 0.3894] | 0.3720 [0.3429, 0.4029] | 60/60 | 55/60 |
| trustmark, box detector | 0.5406 [0.4733, 0.6056] | 0.3187 [0.2661, 0.3740] | 60/60 | 59/60 |
| trustmark, box detector and valid message | 0.3860 [0.3304, 0.4408] | 0.6930 [0.6312, 0.7548] | 10/60 | 0/60 |
| Empty mask | 0.3083 [0.2685, 0.3450] | 0.6541 [0.5896, 0.7188] | 0/60 | 0/60 |

mIoU on marked images, by edit:

| Method | holes | rectangle | object |
|---|---:|---:|---:|
| marktrace | 0.1842 | 0.5419 | 0.4654 |
| trustmark, whole image | 0.1842 | 0.3675 | 0.4520 |
| trustmark, 142 windows | 0.2107 | 0.4533 | 0.3957 |
| trustmark, box detector | 0.3855 | 0.7280 | 0.5082 |
| trustmark, box detector and valid message | 0.1926 | 0.5133 | 0.4520 |
| Empty mask | 0.1054 | 0.3675 | 0.4520 |

marktrace minus each method, on the same marked images. The difference is proven only when its interval
leaves out zero:

| Method | Difference in mIoU |
|---|---:|
| trustmark, whole image | 0.0626 [0.0276, 0.1038] |
| trustmark, 142 windows | 0.0439 [0.0059, 0.0838] |
| trustmark, box detector | -0.1434 [-0.2035, -0.0822] |
| trustmark, box detector and valid message | 0.0112 [-0.0329, 0.0553] |
| Empty mask | 0.0889 [0.0478, 0.1341] |

## Whole photos that nobody edited

10 photos at their own size, first without a mark, then with one over the whole photo.

| Method | False alarms | Marked photos found | mIoU, marked photos | Seconds, no mark (slowest) | Seconds, marked (slowest) |
|---|---:|---:|---:|---:|---:|
| marktrace | 0/10 | 10/10 | 0.9191 | 11.4 (22.6) | 0.4 (2.0) |
| trustmark, whole image | 1/10 | 10/10 | 1.0000 | 0.2 (1.0) | 0.1 (0.2) |
| trustmark, 142 windows | 10/10 | 10/10 | 0.1630 | 10.5 (21.0) | 9.6 (12.5) |
| trustmark, box detector | 10/10 | 10/10 | 0.4346 | 2.5 (7.4) | 2.0 (8.6) |
| trustmark, box detector and valid message | 1/10 | 10/10 | 0.3980 | 3.1 (4.4) | 2.9 (8.1) |
| Empty mask | 0/10 | 0/10 | 0.0000 | 0.0 (0.0) | 0.0 (0.0) |

## Methods

- `holes`: the whole image is marked, then a few areas are replaced. `rectangle` and `object`: a marked
  piece is pasted into an image without a mark.
- *whole image*: `TrustMark.decode`, then everything or nothing.
- *windows*: the same network and error correction on squares of 32, 48, 64 cells, keeping those with a valid
  message. This is what a few lines of Python around the package give.
- *box detector*: every box returned by `TrustMark.localize(return_all=True)`, a model that version 0.9.2
  downloads separately. With *valid message*, only the boxes in which the official decoder reads a message, as
  `decode(DETECTFIRST=True)` does.
- marktrace was tuned on scenes from the same generator, with other photos and milder edits. The TrustMark
  detector was not, which favours marktrace.
