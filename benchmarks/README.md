# Public invisible-watermark benchmark

Install the [pinned CPU environment](requirements.txt) with Python 3.10 or 3.11, then fetch the 266 CC0 photos
listed in [photos.csv](photos.csv) (about 60 MB, checked against the recorded SHA-256):

```sh
python -m pip install -r benchmarks/requirements.txt -e '.[onnx]'
make photos
```

WAM and PixelSeal need their official source checkouts, the versions in [meta-requirements.txt](meta-requirements.txt)
and the MIT checkpoints listed in the [source notes](invisible-sources.md). No file from Meta or Adobe is tracked here.

```sh
export WAM_ROOT=/path/to/watermark-anything WAM_WEIGHTS=/path/to/wam_mit.pth
export VIDEOSEAL_ROOT=/path/to/videoseal PIXELSEAL_WEIGHTS=/path/to/pixelseal.pth
```

Build the corpora and their evidence maps, train the four model rows on three seeds, then write
[results.md](results.md). Run from `task1_watermark_localisation/`, one job at a time.

```sh
python -m src.invisible_corpus --family trustmark wam pixelseal
for seed in 0 1 2; do
  for model in imagenet evidence imagenet-fused fused; do
    python -m src.invisible_bench --family trustmark wam pixelseal --model "$model" --resolution 128 --seed "$seed"
  done
  python -m src.invisible_bench --family trustmark --model decoder --resolution 128 --seed "$seed"
  python -m src.invisible_compare --maps "work/round4/trustmark-decoder-128-$seed-1600.npz"
done
python -m src.invisible_product work/round4/trustmark-decoder-128-0-1600.pt \
  work/round4/trustmark-decoder-128-0-1600-no-sam-stages.json --resolution 128
python -m src.invisible_onnx_bench work/round4/trustmark-hard-202612-150.npz work/round4/localizer.onnx
python -m src.invisible_report
```

`make weights` from the repository root runs only the TrustMark steps needed by the product. On 8 CPU threads the
TrustMark corpus takes about 80 minutes, one three-family training run about 15 minutes and the gate calibration
about 45 minutes. On a laptop busy with other work, the run of 23 December 2026 took 64 minutes for the corpus, 16 for
the training, 13 for the comparison and 203 for the calibration.

`make rivals` compares marktrace with the `trustmark` package ([rivals.md](rivals.md)). It stops after nine minutes for
whole photos and nine for edited images; `make rivals BENCH_ARGS=--resume` adds edited images in the same order.

Protocol: design choices and thresholds use the dev split only. Hard and held-out were scored once, after the
model list in `src/invisible_report.py` was fixed. `python benchmarks/fetch_photos.py --build` queries Commons
again and rewrites the manifest; it changes the corpus and is not part of a reproduction.
