import numpy as np
import pytest

from src.eval_cv import evaluate
from src.metric import miou_batch, miou_image, score


def test_metric_perfect_inverted_empty():
    g = np.zeros((8, 8), bool)
    g[2:5, 2:6] = True
    assert miou_image(g, g) == 1.0
    assert miou_image(~g, g) == 0.0
    assert miou_image(np.zeros_like(g), np.zeros_like(g)) == 1.0
    assert np.allclose(miou_batch(np.stack([g, ~g]), np.stack([g, g])), [1, 0])
    assert score([g], [g]) == 1.0


def test_nested_cv_on_synthetic():
    rng = np.random.default_rng(0)
    kinds = ("trustmark", "wam", "pixelseal")
    M = rng.random((30, 32, 32)) > 0.65
    kind = np.array([kinds[i % 3] for i in range(30)])
    fold = np.arange(30) % 5
    rg = (np.arange(30) % 2) == 0
    kw = dict(G=M, F=fold, me=kind, rg=rg, kinds=kinds, verbose=False)
    res, _ = evaluate(M.astype(np.float32), **kw)
    assert res["all"][0] == pytest.approx(1.0)
    has = M.reshape(len(M), -1).any(1) & ~M.reshape(len(M), -1).all(1)
    _, s_inv = evaluate(1 - M.astype(np.float32), **kw)
    assert np.allclose(s_inv[has], 0.0)
