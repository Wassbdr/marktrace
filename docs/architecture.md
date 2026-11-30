# Architecture

- **Public corpus.** Official embedders watermark CC0 photos from Wikimedia Commons. Edits carry a
  pixel-support mask through crop and resize; support is pooled to 128 by 128 cells. Training, dev and
  held-out photos are disjoint, and held-out also changes the edit ranges. The scoring code is the competition metric.
- **Evidence maps.** Each family's official decoder is run without the message. WAM and PixelSeal give bit
  logits per pixel; TrustMark is decoded on overlapping windows of three sizes. The message is estimated from the
  most confident locations, and each cell gets its agreement with that estimate, its bit confidence and, for
  WAM, the native detection output. See `murmell/evidence.py`.
- **Benchmark model.** One ImageNet ResNet-50 U-Net for all three families. The evidence maps and a one-hot
  family code join the decoder features at cell resolution through a small dilated convolution head.
- **Unknown-message product.** TrustMark only. A full-frame BCH decode above its gate selects the U-Net mask.
  Otherwise crops around the U-Net mask and on a fixed grid of 142 windows are decoded; a crop above the local
  gate becomes the mask. Otherwise the product abstains with an empty mask. If the official TrustMark decoder
  crops to a central view, the product localises within that view and projects the mask onto the original grid.
- **Export.** The ONNX graph takes float32 RGB in NCHW layout in `[0, 1]` and returns cell probabilities.
  Decoding, gates and the window search remain outside the graph.
- **Scope.** Competition training assets are not needed by the public corpus, benchmark or product.
  The distinct visible-watermark implementation is preserved under `experiments/visible/`.
