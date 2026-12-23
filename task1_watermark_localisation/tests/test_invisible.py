import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from src import invisible_data
from src.invisible_bench import Data, EvidenceHead, fit_threshold, summarise
from src.invisible_corpus import Corpus
from src.invisible_data import DEV, HELD_OUT, MAIN, REGIMES, cell_mask, make_invisible_scene, pool
from src.invisible_families import FAMILIES
from src.invisible_product import fit_gate, gate_report, half
from src.metric import score

from marktrace.cli import main
from marktrace.evidence import CHANNELS, evidence_maps, window_evidence
from marktrace.invisible_model import ResNetUnet
from marktrace.localize import search_box
from marktrace.onnx import ProbabilityMask, export_mask_model
from marktrace.provenance import Family, Gates, Localisation, ProvenanceDetector, recover_local
from marktrace.trustmark import TrustMarkAdapter


class ConstantEmbedder:
    family = "fixture"
    bits = 100

    def embed(self, image, message):
        return Image.new("RGB", image.size, "red")


@pytest.fixture
def photos(monkeypatch):
    """Seeded noise in place of the downloaded photo pool."""
    def fake(name):
        rng = np.random.default_rng(sum(map(ord, name)))
        return Image.fromarray(rng.integers(0, 256, (600, 700, 3), dtype=np.uint8))

    monkeypatch.setattr(invisible_data, "photo", fake)


def test_photo_manifest_is_cc0_with_disjoint_splits():
    with invisible_data.MANIFEST.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["licence"] for row in rows} == {"CC0 1.0"}
    assert all(row["page"].startswith("https://commons.wikimedia.org/") and len(row["sha256"]) == 64 for row in rows)
    for column in ("id", "url", "sha256", "title"):
        assert len({row[column] for row in rows}) == len(rows)
    pools = [set(pool(config.pool)) for config in (MAIN, DEV, HELD_OUT)]
    assert all(len(names) >= 30 for names in pools)
    assert not pools[0] & pools[1] and not pools[0] & pools[2] and not pools[1] & pools[2]


def test_seeded_scenes_use_their_pool_and_exact_masks(photos):
    for config in (MAIN, HELD_OUT):
        for index, regime in enumerate(REGIMES):
            scene = make_invisible_scene(ConstantEmbedder(), 7, index, config)
            repeat = make_invisible_scene(ConstantEmbedder(), 7, index, config)
            assert scene.regime == regime
            assert scene.photo in pool(config.pool)
            assert scene.family == "fixture"
            assert (scene.donor is not None) == (regime == "object")
            assert scene.donor is None or (scene.donor in pool(config.pool) and scene.donor != scene.photo)
            assert np.array_equal(scene.message, repeat.message)
            assert np.array_equal(scene.image, repeat.image)
            assert 0 < scene.mask.mean() < 1
            assert np.array_equal(scene.mask, cell_mask(scene.support))
            assert score([scene.mask], [repeat.mask]) == 1


def test_cell_coverage_includes_exact_ties():
    support = np.zeros((512, 512), dtype=bool)
    support[:2, :4] = True
    support[4:6, :4] = True
    support[4, 0] = False
    mask = cell_mask(support)
    assert mask.shape == (128, 128)
    assert mask[0, 0] and mask.sum() == 1


def test_window_evidence_reads_the_message_from_the_marked_windows():
    message = torch.tensor([1.0, -1.0, 1.0, -1.0, -1.0, 1.0])

    def decode(crops):
        marked = crops.mean((1, 2, 3)) > 0.5
        return torch.where(marked[:, None], 6 * message, 0.3 * torch.ones(6))

    image = torch.zeros(1, 3, 512, 512)
    image[..., :256, :256] = 1
    maps, bits = window_evidence(decode, image)
    assert maps.shape == (CHANNELS, 128, 128)
    assert bits.tolist() == (message > 0).tolist()
    assert maps[2, :32, :32].min() > 0.9 and maps[2, 96:, 96:].max() < 0.1


def test_blind_evidence_scores_dense_bit_logits_against_the_estimated_message():
    bits = torch.full((1, 4, 16, 16), 0.01)
    bits[:, :, :8] = torch.tensor([3.0, -3.0, 3.0, 3.0])[None, :, None, None]
    maps, message = evidence_maps([(bits, None), (bits, torch.zeros(1, 16, 16))])
    assert maps.shape == (CHANNELS, 128, 128)
    assert message.tolist() == [1, 0, 1, 1]
    assert maps[0, :60].min() > 0.9 and abs(float(maps[0, 70:].max())) < 0.02
    assert not maps[3].any() and not maps[7].any()


def test_unet_initialises_from_backbone_without_bit_head():
    from torchvision.models import resnet50

    backbone = resnet50(weights=None)
    net = ResNetUnet(backbone).eval()
    assert torch.equal(net.encoder.conv1.weight, backbone.conv1.weight)
    with torch.inference_mode():
        assert net(torch.zeros((1, 3, 32, 32))).shape == (1, 128, 128)


def test_fused_model_and_evidence_head_follow_the_cell_grid_of_a_crop():
    from torchvision.models import resnet50

    channels = CHANNELS + len(FAMILIES)
    corpus = Corpus(np.zeros((2, 512, 512, 3), np.uint8), np.zeros((2, 128, 128), bool), np.zeros((2, 4), np.uint8),
                    np.zeros((2, 4), np.uint8), np.zeros((2, CHANNELS, 128, 128), np.float16))
    data = Data([("wam", corpus)])
    images, evidence, masks, cells = data.batch(torch.arange(2), "fused", 256, 256, torch.Generator().manual_seed(0))
    assert images.shape == (2, 3, 256, 256) and evidence.shape == (2, channels, 64, 64)
    assert masks.shape == (2, 64, 64) and cells == 64
    assert evidence[:, CHANNELS + FAMILIES.index("wam")].all() and evidence[:, CHANNELS:].sum(1).eq(1).all()
    with torch.inference_mode():
        fused = ResNetUnet(resnet50(weights=None), evidence=channels).eval()
        assert fused(images[:, :, :64, :64], evidence[:, :, :16, :16], 16).shape == (2, 16, 16)
        assert EvidenceHead(channels)(images, evidence, cells).shape == (2, 64, 64)


def test_benchmark_threshold_uses_competition_scoring():
    target = np.array([[[False, True], [False, True]]])
    prob = np.array([[[0.4, 0.6], [0.4, 0.6]]])
    threshold = fit_threshold(prob, target)
    assert summarise(prob >= threshold, target) == {"miou": 1.0, "foreground_iou": 1.0}
    assert summarise(np.zeros_like(target), target) == {"miou": 0.25, "foreground_iou": 0.0}


def test_box_search_honors_proposal_budget():
    class Decoder:
        count = 0

        def logits(self, images):
            self.count += len(images)
            return torch.tensor([[1, -1]]).expand(len(images), -1)

    decoder = Decoder()
    scores = np.zeros((128, 128), dtype=np.float32)
    scores[30:65, 30:70] = 1
    found = search_box(decoder, Image.new("RGB", (256, 256)), scores, np.array([1, 0], np.uint8), budget=6)
    assert 0 < decoder.count <= 6
    assert found is not None and found.accuracy == 1.0


def test_auto_decode_uses_gate_and_abstains_without_model_inference():
    class Decoder:
        def __init__(self, confidence):
            self.confidence = confidence

        def recover(self, image):
            return np.array([1, 0], np.uint8), self.confidence

        def logits(self, images):
            raise AssertionError("Full-frame decode must not search boxes.")

    class Localizer(torch.nn.Module):
        count = 0

        def forward(self, inputs):
            self.count += 1
            return torch.ones((len(inputs), 128, 128))

    model = Localizer()
    gates = Gates(0.6, 0.5, 0.5, 0.5, 0.8, 1.01)
    detector = ProvenanceDetector({"low": Family(model, Decoder(0.4), gates, 128),
                                   "high": Family(model, Decoder(0.8), gates, 128)})
    image = Image.new("RGB", (32, 24))
    negative = detector.predict(image, "low")
    assert negative.regime == "no confident decode" and negative.mask.getbbox() is None
    assert negative.method is None and model.count == 0
    positive = detector.predict(image)
    assert positive.method == "high" and positive.regime == "full frame with edits"
    assert positive.mask.getbbox() == (0, 0, 128, 128) and model.count == 1

    local = Family(model, Decoder(0.8), gates, 128, lambda _: (8, 0, 24, 24))
    regional = ProvenanceDetector({"high": local}).predict(image)
    assert regional.regime == "local region"
    assert regional.mask.getbbox() == (32, 0, 96, 128) and model.count == 2


def test_local_windows_recover_a_message_the_full_frame_misses():
    class Decoder:
        def recover_all(self, images):
            return [(np.array([1, 0], np.uint8), 0.9 - abs(image.width - 80) / 100) if image.width < 120 else None
                    for image in images]

        def recover(self, image):
            return self.recover_all([image])[0]

        def logits(self, images):
            return torch.tensor([[4.0, -4.0] if image.width < 120 else [0.0, 0.0] for image in images])

    class Localizer(torch.nn.Module):
        def forward(self, inputs):
            out = torch.full((len(inputs), 128, 128), -9.0)
            out[:, 40:80, 20:60] = 9
            return out

    probability = np.zeros((128, 128), np.float32)
    probability[40:80, 20:60] = 1
    image = Image.new("RGB", (256, 256))
    message, agreement, box = recover_local(Decoder(), image, probability)
    assert message.tolist() == [1, 0] and box == (20, 40, 60, 80) and agreement == pytest.approx(0.9)
    gates = Gates(0.6, 0.5, 0.5, 0.5, 0.8, 1.01, local_confidence=0.7)
    found = ProvenanceDetector({"fixture": Family(Localizer(), Decoder(), gates, 128)}).predict(image)
    assert found.method == "fixture" and found.regime == "local region"
    left, top, right, bottom = found.mask.getbbox()
    assert abs(left - 20) <= 7 and abs(top - 40) <= 7 and abs(right - 60) <= 7 and abs(bottom - 80) <= 7
    strict = Gates(0.6, 0.5, 0.5, 0.5, 0.8, 1.01, local_confidence=0.95)
    assert ProvenanceDetector({"fixture": Family(Localizer(), Decoder(), strict, 128)}).predict(image).method is None


def test_gate_report_counts_wrong_and_clean_decodes_against_precision():
    scores = {"full_true": [0.9, -1.0, -1.0, -1.0], "full_false": [0.2],
              "local_true": [0.8, 0.7, 0.3, -1.0], "local_false": [0.65, 0.1]}
    report = gate_report(scores, 0.5, 0.6)
    assert report["full_frame"] == {"accepted": 1, "marked": 4, "false_accepts": 0, "recall": 0.25, "precision": 1.0}
    assert report["with_local_windows"] == {"accepted": 2, "marked": 4, "false_accepts": 1, "recall": 0.5,
                                            "precision": 2 / 3}


def test_rounded_weights_load_back_as_the_same_mask():
    torch.manual_seed(0)
    model = ResNetUnet(imagenet=False).eval()
    rounded = ResNetUnet(imagenet=False).eval()
    model.encoder.bn1.running_var.fill_(1e-9)  # 16 bits would make it 0
    state = half(model.state_dict())
    assert state["mask.weight"].dtype == torch.float16 and state["encoder.bn1.running_var"].min() > 0
    rounded.load_state_dict(state)
    assert rounded.mask.weight.dtype == torch.float32
    pixels = torch.rand(1, 3, 128, 128) * 2 - 1
    with torch.inference_mode():
        assert torch.allclose(model(pixels), rounded(pixels), atol=0.02)


def test_product_gate_excludes_clean_calibration_decodes():
    assert fit_gate([0.6, 0.3, -1], [0.3, -1]) == (0.45, 1, 0)
    assert fit_gate([0.2, -1], [0.3]) == (1.01, 0, 0)


def test_message_is_read_back_as_its_author_wrote_it():
    datalayer = pytest.importorskip("trustmark.datalayer")
    ecc = datalayer.DataLayer(100, verbose=False, encoding_mode=1)
    adapter = object.__new__(TrustMarkAdapter)
    adapter.model = SimpleNamespace(ecc=ecc)
    bits, text = adapter.read(ecc.encode_text(["mysecret"])[0].astype(np.uint8))
    assert text == "mysecret" and len(bits) == 61
    assert adapter.read(ecc.encode_binary(["1" * 61])[0].astype(np.uint8)) == ("1" * 61, None)


class StubDetector:
    """A mark in the left quarter of images wider than tall, nothing in the others."""
    def predict(self, image, method):
        assert method == "auto"
        mask = Image.new("L", (128, 128))
        if image.width <= image.height:
            return Localisation(mask, None, "no confident decode", None)
        mask.paste(255, (0, 0, 32, 128))
        return Localisation(mask, "trustmark", "local region", 0.8, "1010", "Hi")


def detect(monkeypatch, *arguments):
    monkeypatch.setattr(ProvenanceDetector, "load", lambda path: StubDetector())
    monkeypatch.setattr(sys, "argv", ["marktrace-detect", *map(str, arguments), "--threads", "1"])
    main()


@pytest.fixture
def images(tmp_path):
    Image.new("RGB", (400, 200)).save(tmp_path / "marked.png")
    Image.new("RGB", (200, 400)).save(tmp_path / "plain.png")
    return tmp_path


def test_cli_says_what_it_found_and_where(monkeypatch, images, capsys):
    detect(monkeypatch, images / "marked.png", images / "plain.png", "-o", images / "out")
    marked, plain = capsys.readouterr().out.splitlines()
    assert "trustmark mark in part of the image, 25.0% of its area, message 1010 ('Hi' as text)" in marked
    assert "no readable mark" in plain and "does not prove" in plain
    with Image.open(images / "out" / "marked-mask.png") as mask, Image.open(images / "plain.png") as source, \
            Image.open(images / "out" / "plain-overlay.png") as untouched, \
            Image.open(images / "out" / "marked-overlay.png") as overlay:
        assert mask.getbbox() == (0, 0, 32, 128)
        assert overlay.size == (400, 200)
        assert overlay.getpixel((99, 100)) != (0, 0, 0) and overlay.getpixel((101, 100)) == (0, 0, 0)
        assert untouched.tobytes() == source.tobytes()


def test_cli_json_gives_pixels_of_the_original(monkeypatch, images, capsys):
    detect(monkeypatch, images / "marked.png", images / "plain.png", "--json")
    marked, plain = map(json.loads, capsys.readouterr().out.splitlines())
    assert marked["found"] and marked["marked_area"] == 0.25 and marked["bounds_px"] == [0, 0, 100, 200]
    assert marked["message"] == "1010" and marked["text"] == "Hi"
    assert not plain["found"] and plain["bounds_px"] is None and plain["message"] is None


def test_cli_one_bad_image_does_not_hide_the_others(monkeypatch, images, capsys):
    (images / "broken.png").write_text("not an image")
    with pytest.raises(SystemExit) as stop:
        detect(monkeypatch, images / "missing.png", images / "broken.png", images / "marked.png")
    out, err = capsys.readouterr()
    assert stop.value.code == 2 and "marked.png: trustmark" in out
    assert "not found" in err and "Cannot read image" in err and "Traceback" not in err


@pytest.mark.parametrize(("names", "output", "hint"), [
    (["marked.png", "plain.png"], "mask.png", "Give a folder instead"),
    (["marked.png", "copy/marked.png"], "out", "overwrite each other"),
])
def test_cli_refuses_outputs_that_would_be_lost(monkeypatch, images, capsys, names, output, hint):
    with pytest.raises(SystemExit) as stop:
        detect(monkeypatch, *(images / name for name in names), "-o", images / output)
    assert stop.value.code == 2 and hint in capsys.readouterr().err


def test_cli_single_png_output_is_the_mask(monkeypatch, images):
    detect(monkeypatch, images / "marked.png", "-o", images / "mask.png")
    with Image.open(images / "mask.png") as mask:
        assert mask.size == (128, 128) and mask.getbbox() == (0, 0, 32, 128)


def test_onnx_export_keeps_rgb_normalization(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model = torch.nn.Conv2d(3, 1, 1, bias=False)
    torch.nn.init.constant_(model.weight, 1)
    rgb = torch.stack([torch.zeros(3, 128, 128), torch.ones(3, 128, 128)])
    path = tmp_path / "mask.onnx"
    export_mask_model(model, path, 128)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    actual = session.run(["probability"], {"rgb": rgb.numpy()})[0]
    with torch.inference_mode():
        np.testing.assert_allclose(actual, ProbabilityMask(model)(rgb).numpy(), atol=1e-6)
