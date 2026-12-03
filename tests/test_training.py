import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import train_asamyukta  # noqa: E402
import train_samyukta  # noqa: E402
from src.models.classifier import AttentionClassifier, TwoHandMLPClassifier  # noqa: E402


def _data(dim, n=64, classes=3):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, dim)).astype(np.float32)
    y = rng.integers(0, classes, n)
    return {"x_train": x, "y_train": y, "x_val": x[:16], "y_val": y[:16]}


def _train(module, model_cls, dim, seed):
    module.seed_everything(seed)
    model = model_cls(n_classes=3)
    _, state = module.train_one_model(model, _data(dim), 2, 16, 1e-3, "cpu", seed=seed)
    return state


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_one_hand_training_is_repeatable():
    # random_rotate used to draw from an unseeded generator, so no two runs matched.
    a = _train(train_asamyukta, AttentionClassifier, 63, seed=7)
    b = _train(train_asamyukta, AttentionClassifier, 63, seed=7)
    c = _train(train_asamyukta, AttentionClassifier, 63, seed=8)
    assert _same(a, b)
    assert not _same(a, c)


def test_two_hand_training_is_repeatable():
    a = _train(train_samyukta, TwoHandMLPClassifier, 126, seed=7)
    b = _train(train_samyukta, TwoHandMLPClassifier, 126, seed=7)
    assert _same(a, b)
