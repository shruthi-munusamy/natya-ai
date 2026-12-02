"""Shared helpers for the diagnostics in eval/diagnostics/.

These reproduce the exact one-hand split used for the shipped model, keyed by
dataset image index, so a diagnostic can line up the same held-out images
across landmark sources and checkpoints. The split depends only on the label
array, its length and the seed, so splitting an index array gives the same
partition as build_asamyukta_dataset.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from src.data.preprocess import (extract_primary_hand, filter_asamyukta,  # noqa: E402
                                 load_landmark_cache, normalize_landmarks)
from src.models.classifier import AttentionClassifier  # noqa: E402

# The live-testing confusion list in the README (dataset spellings). The
# original 222- and 909-image subsets weren't saved, so the rebuilt skew
# test uses every held-out image of these classes instead.
PROBLEM_CLASSES = [
    "Chandrakala", "Suchi", "Bramaram", "Katakamukha_1", "Katakamukha_2",
    "Katakamukha_3", "Hamsasyam", "Sikharam", "Kapith", "Mrigasirsha",
    "Chaturam", "Shukatundam", "Tripathaka", "Mayura", "Mushti",
]


def asamyukta_split(seed: int = 42):
    """Image indices, contiguous labels and class names for the shipped
    one-hand train/val split."""
    d = load_landmark_cache(str(REPO / "data/landmarks.npz"))
    idx = np.where(filter_asamyukta(d["gesture_types"], d["hand_present"]))[0]
    labels, names = d["labels"][idx], d["label_names"][idx]
    unique = np.unique(labels)
    y = np.array([{lid: i for i, lid in enumerate(unique)}[l] for l in labels], dtype=np.int64)
    class_names = [str(names[labels == lid][0]) for lid in unique]
    tr, va, y_tr, y_va = train_test_split(idx, y, test_size=0.2, stratify=y, random_state=seed)
    x_all = normalize_landmarks(extract_primary_hand(d["features"], d["hand_present"]))
    return {"train_idx": tr, "val_idx": va, "y_train": y_tr, "y_val": y_va,
            "class_names": class_names, "x_by_index": x_all,
            "label_by_index": dict(zip(idx.tolist(), y.tolist()))}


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
    import functools
    import train_asamyukta as ta
    from src.data import preprocess as pp

    ta.random_rotate = functools.partial(pp.random_rotate, max_tilt_deg=max_tilt_deg)
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = {"x_train": x_train, "y_train": y_train, "x_val": x_val, "y_val": y_val}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    acc, state = ta.train_one_model(AttentionClassifier(n_classes=n_classes), data, epochs,
                                    64, 1e-3, device, rotate_prob=rotate_prob)
    model = AttentionClassifier(n_classes=n_classes)
    model.load_state_dict(state)
    return acc, model.eval()
