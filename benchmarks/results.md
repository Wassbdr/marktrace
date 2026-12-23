# Invisible watermark localisation on CPU

Blind setting: no method receives the embedded message. Photos are CC0 from Wikimedia Commons ([manifest](photos.csv)); the held-out and dev photos are disjoint from the training photos. See the [sources and licences](invisible-sources.md) and [commands](README.md).

Scenes per family: TrustMark 1200, WAM 600, PixelSeal 600 for training and 150 each for dev, hard and held-out, balanced over three edit regimes. Hard shares the training photos and edit ranges. Held-out uses unseen photos and stronger JPEG, crop and resampling. Thresholds are fit on dev only. The watermark family of each image is given to every method (it selects the decoder); the message is not. Every learned row is one model trained on all three families with seeds 0, 1 and 2. Brackets are percentile bootstrap 95% intervals over images and seeds (2,000 draws).

## One model, three families (headline)

| Method | Dev mIoU | Hard mIoU [95% CI] | Held-out mIoU [95% CI] |
|---|---:|---:|---:|
| All-empty | 0.3261 | 0.3250 [0.3043, 0.3428] | 0.3066 [0.2916, 0.3196] |
| All-full | 0.1739 | 0.1750 [0.1572, 0.1957] | 0.1934 [0.1804, 0.2084] |
| Decoder's own localisation, dev threshold | 0.4465 | 0.4481 [0.4286, 0.4677] | 0.4749 [0.4534, 0.4968] |
| ImageNet U-Net | 0.4102 | 0.4123 [0.3836, 0.4398] | 0.3617 [0.3349, 0.3898] |
| Evidence head | 0.5562 | 0.5625 [0.5486, 0.5773] | 0.5172 [0.4971, 0.5380] |
| Fused: ImageNet U-Net and evidence | 0.6365 | 0.6508 [0.6313, 0.6692] | 0.5960 [0.5622, 0.6321] |
| Fused: TrustMark decoder U-Net and evidence | 0.5976 | 0.6071 [0.5885, 0.6258] | 0.5837 [0.5575, 0.6105] |

Frozen choice: Fused: ImageNet U-Net and evidence has the higher pooled dev mIoU of the two fused rows and is the marktrace model in every comparison below.

Held-out difference between the marktrace model and the strongest other row (Evidence head): +0.0788 [+0.0517, +0.1113].

## TrustMark

| Method | Dev mIoU | Hard mIoU [95% CI] | Held-out mIoU [95% CI] |
|---|---:|---:|---:|
| All-empty | 0.3260 | 0.3256 [0.2925, 0.3590] | 0.3060 [0.2809, 0.3314] |
| All-full | 0.1740 | 0.1744 [0.1410, 0.2075] | 0.1940 [0.1686, 0.2191] |
| TrustMark window agreement, dev threshold | 0.3233 | 0.3237 [0.2907, 0.3565] | 0.3107 [0.2858, 0.3356] |
| ImageNet U-Net | 0.4064 | 0.4097 [0.3648, 0.4551] | 0.3589 [0.3261, 0.3939] |
| Evidence head | 0.4792 | 0.4888 [0.4802, 0.4988] | 0.4186 [0.3944, 0.4421] |
| Fused: ImageNet U-Net and evidence | 0.5778 | 0.5905 [0.5620, 0.6200] | 0.4590 [0.4214, 0.4998] |
| Fused: TrustMark decoder U-Net and evidence | 0.5374 | 0.5509 [0.5273, 0.5781] | 0.4646 [0.4378, 0.4907] |

Marktrace model minus TrustMark window agreement (dev threshold): hard +0.2668 [+0.2350, +0.2963], held-out +0.1483 [+0.1109, +0.1876].

Held-out mIoU of the marktrace model by regime: holes 0.3341, rectangle 0.4252, object 0.6176.

## WAM

| Method | Dev mIoU | Hard mIoU [95% CI] | Held-out mIoU [95% CI] |
|---|---:|---:|---:|
| All-empty | 0.3265 | 0.3241 [0.2905, 0.3576] | 0.3072 [0.2826, 0.3330] |
| All-full | 0.1735 | 0.1759 [0.1424, 0.2095] | 0.1928 [0.1670, 0.2174] |
| WAM native mask, threshold 0.5 | 0.6075 | 0.6165 [0.5850, 0.6486] | 0.6229 [0.5858, 0.6602] |
| WAM native mask, dev threshold | 0.6075 | 0.6165 [0.5850, 0.6486] | 0.6229 [0.5858, 0.6602] |
| ImageNet U-Net | 0.4095 | 0.4200 [0.3741, 0.4669] | 0.3758 [0.3367, 0.4173] |
| Evidence head | 0.7090 | 0.7214 [0.6940, 0.7492] | 0.7619 [0.7391, 0.7853] |
| Fused: ImageNet U-Net and evidence | 0.7537 | 0.7780 [0.7513, 0.8043] | 0.8085 [0.7705, 0.8420] |
| Fused: TrustMark decoder U-Net and evidence | 0.7111 | 0.7268 [0.6966, 0.7557] | 0.7876 [0.7502, 0.8203] |

Marktrace model minus WAM native mask (dev threshold): hard +0.1615 [+0.1346, +0.1897], held-out +0.1855 [+0.1370, +0.2320].

Held-out mIoU of the marktrace model by regime: holes 0.7952, rectangle 0.7973, object 0.8329.

## PixelSeal

| Method | Dev mIoU | Hard mIoU [95% CI] | Held-out mIoU [95% CI] |
|---|---:|---:|---:|
| All-empty | 0.3259 | 0.3252 [0.2915, 0.3588] | 0.3064 [0.2823, 0.3303] |
| All-full | 0.1741 | 0.1748 [0.1412, 0.2085] | 0.1936 [0.1697, 0.2177] |
| PixelSeal bit agreement, dev threshold | 0.4087 | 0.4041 [0.3899, 0.4182] | 0.4912 [0.4622, 0.5217] |
| ImageNet U-Net | 0.4147 | 0.4073 [0.3620, 0.4541] | 0.3504 [0.3173, 0.3857] |
| Evidence head | 0.4804 | 0.4773 [0.4688, 0.4844] | 0.3712 [0.3495, 0.3914] |
| Fused: ImageNet U-Net and evidence | 0.5779 | 0.5838 [0.5545, 0.6139] | 0.5205 [0.4796, 0.5648] |
| Fused: TrustMark decoder U-Net and evidence | 0.5444 | 0.5436 [0.5206, 0.5694] | 0.4989 [0.4637, 0.5400] |

Marktrace model minus PixelSeal bit agreement (dev threshold): hard +0.1797 [+0.1525, +0.2052], held-out +0.0293 [-0.0080, +0.0659].

Held-out mIoU of the marktrace model by regime: holes 0.3451, rectangle 0.5161, object 0.7002.

## Ablation: what each stage adds

Paired differences on the pooled three-family images, same bootstrap.

| Step | Hard mIoU change [95% CI] | Held-out mIoU change [95% CI] |
|---|---:|---:|
| All-empty to ImageNet U-Net | +0.0874 [+0.0679, +0.1053] | +0.0551 [+0.0350, +0.0808] |
| ImageNet U-Net to Fused: ImageNet U-Net and evidence | +0.2384 [+0.2122, +0.2659] | +0.2343 [+0.1901, +0.2853] |
| Evidence head to Fused: ImageNet U-Net and evidence | +0.0882 [+0.0713, +0.1036] | +0.0788 [+0.0517, +0.1113] |
| Fused: ImageNet U-Net and evidence to Fused: TrustMark decoder U-Net and evidence | -0.0437 [-0.0629, -0.0241] | -0.0123 [-0.0438, +0.0160] |

## Single-family attempts (dev, seed 0)

Shorter runs used to choose the design before any hard or held-out image was scored.

| Family | Attempt | Dev mIoU |
|---|---|---:|
| WAM | Evidence head on WAM extractor outputs, WAM only | 0.7143 |
| WAM | Fused ImageNet U-Net, WAM only | 0.7607 |
| WAM | Fused ImageNet U-Net, three families | 0.7715 |
| TrustMark | ImageNet U-Net, TrustMark only | 0.3919 |
| TrustMark | TrustMark decoder U-Net, TrustMark only | 0.3628 |
| TrustMark | Evidence head, TrustMark only | 0.4786 |
| TrustMark | Fused decoder U-Net, TrustMark only | 0.5120 |
| TrustMark | Fused ImageNet U-Net, three families | 0.5829 |
| PixelSeal | Evidence head, PixelSeal only | 0.4814 |
| PixelSeal | Fused ImageNet U-Net, PixelSeal only | 0.5796 |
| PixelSeal | Fused ImageNet U-Net, three families | 0.5843 |

## TrustMark with the known message (round 3 chain)

Not blind: the decoder U-Net (TrustMark scenes only) is followed by gates and a box search that score crops against the true message. Gates are fit on dev. Kept for comparison with round 3 and because the product localiser is this U-Net.

| Method | Dev mIoU | Hard mIoU [95% CI] | Held-out mIoU [95% CI] |
|---|---:|---:|---:|
| TrustMark decoder U-Net | 0.3653 | 0.3712 [0.3311, 0.4124] | 0.3612 [0.3263, 0.3971] |
| Decoder U-Net and global decode regime | 0.5034 | 0.5033 [0.4865, 0.5200] | 0.4420 [0.4168, 0.4698] |
| Regime and box search | 0.5033 | 0.5038 [0.4870, 0.5204] | 0.4491 [0.4227, 0.4766] |

## Product decode gate

The product does not know the message. It accepts a full-frame BCH decode at agreement 0.55 or, failing that, a decode of a crop (boxes around the U-Net mask plus a fixed grid of 142 windows) at 0.84. Each gate sits halfway between the highest false decode and the lowest correct decode above it on 60 marked and 60 unmarked dev scenes. A false accept is a wrong message or any message from an unmarked scene. Recall is over marked scenes, precision over accepted decodes. These are the weights that the package ships.

| Split | Decoding | Accepted | False accepts | Recall | Precision |
|---|---|---:|---:|---:|---:|
| dev | Full frame | 20/60 | 0 | 0.333 | 1.000 |
| dev | Full frame, then local windows | 25/60 | 0 | 0.417 | 1.000 |
| hard | Full frame | 17/60 | 0 | 0.283 | 1.000 |
| hard | Full frame, then local windows | 19/60 | 0 | 0.317 | 1.000 |
| held-out | Full frame | 4/60 | 0 | 0.067 | 1.000 |
| held-out | Full frame, then local windows | 13/60 | 0 | 0.217 | 1.000 |

## Latency

Product U-Net, batch 1, 128 px, Intel(R) Xeon(R) Processor, 8 threads: PyTorch 21.62 ms, ONNX Runtime 9.99 ms per image.
