# Changelog

## 0.4.0

- Download the trained weights on the first run, check their SHA-256 and keep them: no training is needed any more.
  They were trained again on 23 December 2026 with the same code, because the first file was lost. The gate for
  crops moves from 0.78 to 0.84.
- `marktrace-detect` takes several images, says what it found and the message it read, and writes a colour overlay.
  `--json` prints one object per image. An unreadable file is reported and the others are still processed.
- `Localisation` gains `area`, `bounds`, `overlay`, `message` and `text`.
- Keep the download messages of `trustmark` out of the standard output, where they broke `--json`.
- Read image crops a third faster on a CPU.
- Add `make rivals`: marktrace against the `trustmark` package, whose version 0.9.2 can also locate a mark.

## 0.3.0

- Localise invisible TrustMark Q provenance watermarks and abstain when a message cannot be recovered.
- Rebuild the public Task 1 benchmark with official embedders and separate known-message scoring.
- Export the localizer to ONNX Runtime for CPU inference.
