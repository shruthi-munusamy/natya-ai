"""Orientation tests for the one-hand classifier, and the tilt experiment.

Rebuilt in Dec 2026 from the Oct 27-30 session's stress.py and pataka.py.
The checkpoints from before the rotation fix and from the tilt experiment
were overwritten when the fixes shipped, so this retrains those two
variants with the shipped model's settings (seed 42, 80 epochs, batch 64,
lr 1e-3), changing only the augmentation:

  no_rotation   flip only (the model before 7682149)
  roll_tilt35   flip + roll +/-180 deg + tilt +/-35 deg (7682149)
  shipped       flip + roll +/-180 deg (2be0c9c), loaded from checkpoints/

Variants pick their best epoch on val. Each is scored on the test split:
  plain            unchanged
  random_rotation  roll +/-180 and tilt +/-35, seed 0 (as stress.py, whose
                   random_rotate defaulted to 35 deg tilt at the time)
  random_roll      roll +/-180 only, seed 0
  upright          each hand rotated in-plane so wrist->middle MCP points up
plus per-class upright recall for Chandrakala and Bramaram, and the share of
test-split Pataka (dataset label "Pathaka") predicted as Sarpasirsha.

Training takes a few minutes per variant on an M1 (MPS). Run from the repo root:
    python eval/diagnostics/rotation_test.py
"""
import json

import numpy as np

from common import REPO, asamyukta_split, load_attention, predict, train_variant
from src.data.preprocess import random_rotate

OUT = REPO / "eval/diagnostics/rotation_test.json"
EPOCHS = 80


def upright(x):
    """Rotate each hand about the wrist so wrist->MCP points up (-y)."""
    p = x.reshape(len(x), 21, 3).copy()
    a = np.arctan2(p[:, 9, 0], -p[:, 9, 1])
    c, s = np.cos(a), np.sin(a)
    x0, y0 = p[:, :, 0].copy(), p[:, :, 1].copy()
    p[:, :, 0] = c[:, None] * x0 + s[:, None] * y0
    p[:, :, 1] = -s[:, None] * x0 + c[:, None] * y0
    return p.reshape(len(x), -1).astype(np.float32)


def score(model, x_val, y_val, names):
    sets = {
        "plain": x_val,
        "random_rotation": random_rotate(x_val.copy(), max_tilt_deg=35.0, rng=np.random.default_rng(0)),
        "random_roll": random_rotate(x_val.copy(), rng=np.random.default_rng(0)),
        "upright": upright(x_val),
    }
    out = {}
    for name, x in sets.items():
        pred = predict(model, x)
        out[name] = {"acc": float((pred == y_val).mean())}
        if name == "upright":
            for cls in ("Chandrakala", "Bramaram"):
                i = names.index(cls)
                out[name][f"{cls}_recall"] = float((pred[y_val == i] == i).mean())
        if name == "plain":
            p, s = names.index("Pathaka"), names.index("Sarpasirsha")
            out[name]["pataka_as_sarpasirsha"] = float((pred[y_val == p] == s).mean())
            out[name]["n_pataka"] = int((y_val == p).sum())
    return out


def main():
    split = asamyukta_split()
    names = split["class_names"]
    x = split["x_by_index"]
    x_tr, x_va, x_te = x[split["train_idx"]], x[split["val_idx"]], x[split["test_idx"]]
    y_tr, y_va, y_te = split["y_train"], split["y_val"], split["y_test"]

    results = {}
    for name, rotate_prob, tilt in [("no_rotation", 0.0, 0.0), ("roll_tilt35", 0.8, 35.0)]:
        print(f"Training {name} ({EPOCHS} epochs)")
        best, model = train_variant(x_tr, y_tr, x_va, y_va, len(names), EPOCHS, rotate_prob, tilt)
        results[name] = {"best_val_acc": best, **score(model, x_te, y_te, names)}
    shipped = load_attention(REPO / "checkpoints/asamyukta_attention.pt", len(names))
    results["shipped"] = score(shipped, x_te, y_te, names)

    OUT.write_text(json.dumps({"epochs": EPOCHS, "split": "test", "n_test": int(len(y_te)),
                               "models": results}, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
