import numpy as np
import torch

from src.cv import make_folds, run_cv
from src.nn import PerFeatureNet, nn_fit_predict, shuffle_within_class, to_feature_tensor


def test_forward_shapes_and_additivity():
    net = PerFeatureNet(n_features=5, n_inputs=3).eval()       # eval: dropout off, so passes are deterministic
    x = torch.randn(4, 5, 3)
    out = net(x)
    assert out.shape == (4,)
    torch.testing.assert_close(out, net.per_feature_scores(x).sum(1) + net.bias)


def test_periodic_embeddings_keep_the_model_additive():
    net = PerFeatureNet(n_features=4, n_inputs=2, periodic=6).eval()
    x = torch.randn(3, 4, 2)
    torch.testing.assert_close(net(x), net.per_feature_scores(x).sum(1) + net.bias)
    assert net.freq.shape == (4, 2, 6)


def test_onecycle_periodic_variant_learns():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(3000, 4)).astype(np.float32)
    y = ((X[:, 0] ** 2 + X[:, 1] + rng.normal(scale=0.5, size=3000)) > 1.5).astype(int)
    fit = nn_fit_predict(n_features=4, epochs=12, batch_size=128, lr=0.01, threads=2, schedule="onecycle",
                         periodic=8)
    res = run_cv("nn_pc", fit, X, y, X[:20], make_folds(y, 3), verbose=False)
    assert res.oof_auc > 0.85


def test_to_feature_tensor_reshapes_blocks_and_fills_nan():
    X = np.array([[1.0, 2.0, 10.0, np.nan]])          # 2 features x 2 blocks
    t = to_feature_tensor(X, n_features=2, mean=np.zeros(4, np.float32), std=np.ones(4, np.float32))
    assert t.shape == (1, 2, 2)
    assert t[0, 0].tolist() == [1.0, 10.0] and t[0, 1].tolist() == [2.0, 0.0]


def test_shuffle_within_class_keeps_class_values_and_feature_inputs_together():
    g = torch.Generator().manual_seed(0)
    x = torch.arange(12, dtype=torch.float32).reshape(6, 1, 2)   # 1 feature, 2 inputs per feature
    x[:, 0, 1] = x[:, 0, 0] * 100                               # second input tied to the first
    y = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    out = shuffle_within_class(x, y, g)
    assert sorted(out[:3, 0, 0].tolist()) == sorted(x[:3, 0, 0].tolist())
    assert sorted(out[3:, 0, 0].tolist()) == sorted(x[3:, 0, 0].tolist())
    torch.testing.assert_close(out[:, 0, 1], out[:, 0, 0] * 100)


def test_nn_learns_an_additive_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 4)).astype(np.float32)
    y = ((X[:, 0] ** 2 + X[:, 1] + rng.normal(scale=0.5, size=3000)) > 1.5).astype(int)
    fit = nn_fit_predict(n_features=4, epochs=30, batch_size=128, threads=2)   # small data: small batches
    res = run_cv("nn", fit, X, y, X[:20], make_folds(y, 3), verbose=False)
    assert res.oof_auc > 0.85
