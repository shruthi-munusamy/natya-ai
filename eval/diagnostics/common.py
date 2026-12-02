"""Shared helpers for the diagnostics in eval/diagnostics/.

asamyukta_split returns the shipped one-hand train/val/test split keyed by
dataset image index (from build_asamyukta_dataset), so a diagnostic can line
up the same held-out images across landmark sources and checkpoints.
Retrained variants pick their best epoch on val; results are scored on test.
"""
import sys
from pathlib import Path

import contextlib
import io

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from src.data.preprocess import (build_asamyukta_dataset, extract_primary_hand,  # noqa: E402
                                 load_landmark_cache, normalize_landmarks)
from src.models.classifier import AttentionClassifier  # noqa: E402

# The live-testing confusion list in the README (dataset spellings). The
# original 222- and 909-image subsets weren't saved, so the rebuilt skew
# test uses every test-split image of these classes instead.
PROBLEM_CLASSES = [
    "Chandrakala", "Suchi", "Bramaram", "Katakamukha_1", "Katakamukha_2",
    "Katakamukha_3", "Hamsasyam", "Sikharam", "Kapith", "Mrigasirsha",
    "Chaturam", "Shukatundam", "Tripathaka", "Mayura", "Mushti",
]


def asamyukta_split(seed: int = 42):
    """Dataset row indices and labels for the shipped one-hand
    train/val/test split, plus every row's normalized primary hand."""
    with contextlib.redirect_stdout(io.StringIO()):
        b = build_asamyukta_dataset(cache_path=str(REPO / "data/landmarks.npz"), seed=seed)
    d = load_landmark_cache(str(REPO / "data/landmarks.npz"))
    x_all = normalize_landmarks(extract_primary_hand(d["features"], d["hand_present"]))
    label_by_index = {}
    for s in ("train", "val", "test"):
        label_by_index.update(zip(b[f"idx_{s}"].tolist(), b[f"y_{s}"].tolist()))
    return {"train_idx": b["idx_train"], "val_idx": b["idx_val"], "test_idx": b["idx_test"],
            "y_train": b["y_train"], "y_val": b["y_val"], "y_test": b["y_test"],
            "class_names": b["class_names"], "x_by_index": x_all,
            "label_by_index": label_by_index}


def load_attention(path, n_classes):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = AttentionClassifier(n_classes=n_classes)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def predict(model, x):
    with torch.no_grad():
        return model(torch.from_numpy(np.asarray(x, dtype=np.float32))).argmax(-1).numpy()


def train_variant(x_train, y_train, x_val, y_val, n_classes, epochs, rotate_prob,
                  max_tilt_deg=0.0, seed=42):
    """Train an attention model with scripts/train_asamyukta.py's loop,
    varying only the augmentation. Returns (best val acc, model)."""
    import train_asamyukta as ta

    ta.seed_everything(seed)
    data = {"x_train": x_train, "y_train": y_train, "x_val": x_val, "y_val": y_val}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    acc, state = ta.train_one_model(AttentionClassifier(n_classes=n_classes), data, epochs,
                                    64, 1e-3, device, rotate_prob=rotate_prob,
                                    max_tilt_deg=max_tilt_deg, seed=seed)
    model = AttentionClassifier(n_classes=n_classes)
    model.load_state_dict(state)
    return acc, model.eval()
