# Public invisible-watermark sources

The public benchmark needs no competition data, metadata, checkpoints or starter kit.

## Images and labels

The source photos are 266 JPEGs from Wikimedia Commons, each tagged CC0 1.0 by its uploader. The
[manifest](photos.csv) records the split, Commons page, author, licence, download URL and SHA-256 of every
photo; `python benchmarks/fetch_photos.py` downloads them and reports any hash mismatch. The photos are not
tracked. They come from 38 search topics with 4 training, 1 dev and 2 held-out photos per topic, so the 152
training, 38 dev and 76 held-out photos are disjoint. The held-out generator also changes the crop, JPEG
quality, patch size, irregular outline and resampling ranges.

The generator applies crop and resize to both image and pixel support. The latter uses
nearest-neighbor resampling and is not JPEG compressed. Each output cell is positive if
at least 8 of its 16 support pixels are marked. The label tracks edit geometry, not
whether the watermark remains decodable after compression. An irregular pasted region is a
polygon cutout of a different licensed photo, not a semantic object annotation.

## Third-party models

| Model | Code and checkpoint terms | Public image and mask outputs |
| --- | --- | --- |
| Adobe TrustMark Q | MIT for both, as stated in the [README](https://github.com/adobe/trustmark#license) and [licence](https://github.com/adobe/trustmark/blob/main/LICENSE). [PyPI](https://pypi.org/project/trustmark/0.9.2/) | Allowed with the source image terms above. |
| StegaStamp | [Code MIT](https://github.com/tancik/StegaStamp/blob/master/LICENSE); the [README](https://github.com/tancik/StegaStamp#encoding-a-message) expects an off-tree SavedModel and does not give that artifact's terms. | Not included: no verified official checkpoint grant. |
| Meta PixelSeal | [Video Seal MIT](https://github.com/facebookresearch/videoseal/blob/f12875a9b5e711e0c6e2dc3a22aca18231ce4a1a/LICENSE); the [README](https://github.com/facebookresearch/videoseal/blob/f12875a9b5e711e0c6e2dc3a22aca18231ce4a1a/README.md) explicitly includes models. [PixelSeal checkpoint](https://dl.fbaipublicfiles.com/videoseal/pixelseal/checkpoint.pth) | Allowed with the source image terms above. |
| Meta WAM | [Code MIT](https://github.com/facebookresearch/watermark-anything/blob/2c08af04d037d5667c02f6ddebbda9ff04581c3e/LICENSE). Use [wam_mit.pth](https://dl.fbaipublicfiles.com/watermark_anything/wam_mit.pth) as explicitly licensed in the [README](https://github.com/facebookresearch/watermark-anything/blob/2c08af04d037d5667c02f6ddebbda9ff04581c3e/README.md), not the noncommercial COCO checkpoint. | Allowed with the source image terms above. |
| MobileSAM | [Apache 2.0](https://github.com/ChaoningZhang/MobileSAM/blob/f706ad9c4eb7f219c00d9050e46328518ffb65d2/LICENSE); the [checkpoint is tracked in the licensed source tree](https://github.com/ChaoningZhang/MobileSAM/tree/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights). | May generate masks for the licensed inputs. |
| SAM ViT-B | [Apache 2.0 code and model](https://github.com/facebookresearch/segment-anything/blob/dca509fe793f601edb92606367a655c15ac00fdf/README.md#license), [checkpoint](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth). | May generate masks for the licensed inputs. |

One file of weights comes from this project. It was trained here from Adobe's TrustMark Q decoder (MIT) and is
attached to the release `detector-weights-1`, with [its notice](../marktrace/weights/NOTICE.md). The other models
are downloaded from their authors. When redistributing model code or weights, include the applicable third-party
notices.

## Running the Meta models

Set `WAM_ROOT`, `WAM_WEIGHTS`, `VIDEOSEAL_ROOT` and `PIXELSEAL_WEIGHTS` to the official checkouts and
checkpoints above; see the [benchmark commands](README.md). TrustMark Q weights are downloaded from Adobe by
the `trustmark` package on first use.
