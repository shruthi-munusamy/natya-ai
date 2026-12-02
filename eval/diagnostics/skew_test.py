"""Train/serve skew test: legacy `mp.solutions` landmarks vs Tasks-API
landmarks on the same images.

Rebuilt in Dec 2026; the original Oct scripts weren't saved. It reproduces
the original setup: a classifier trained on legacy landmarks (the May
configuration: flip augmentation only, 50 epochs; best epoch on val) is
scored on the same test-split images using each API's landmarks. Unlike the
original 222-image check, no scored image was used for training or model
selection.

It also scores the shipped model (trained on Tasks landmarks) on the
test-split images of the live-confusion classes, the counterpart of the
909-image re-check.

Legacy landmarks for the single-hand images are cached in
data/landmarks_legacy_single.npz (about 10 minutes to extract on an M1).
Run from the repo root:
    python eval/diagnostics/skew_test.py
"""
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from common import (PROBLEM_CLASSES, REPO, asamyukta_split, load_attention,
                    predict, train_variant)
from src.data.preprocess import normalize_landmarks

LEGACY_CACHE = REPO / "data/landmarks_legacy_single.npz"
OUT = REPO / "eval/diagnostics/skew_test.json"


def extract_legacy():
    """Primary-hand landmarks from the legacy API, same rule as training:
    the "Left"-labelled hand if present, else the "Right" one."""
    import mediapipe as mp
    from src.data.loader import load_mudra_dataset

    ds = load_mudra_dataset()["train"]
    single = [i for i, g in enumerate(ds["gesture_type"]) if "single" in str(g).lower()]
    feats = np.zeros((len(ds), 63), dtype=np.float32)
    found = np.zeros(len(ds), dtype=bool)
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                                  min_detection_confidence=0.5) as hands:
        for i in tqdm(single, desc="legacy landmarks"):
            r = hands.process(np.array(ds[i]["image"].convert("RGB")))
            if not r.multi_hand_landmarks:
                continue
            by_label = {}
            for lms, hd in zip(r.multi_hand_landmarks, r.multi_handedness):
                by_label[hd.classification[0].label] = np.array(
                    [[p.x, p.y, p.z] for p in lms.landmark], dtype=np.float32).flatten()
            feats[i] = by_label.get("Left", by_label.get("Right"))
            found[i] = True
    np.savez_compressed(LEGACY_CACHE, features=feats, found=found)


def accuracy(pred, y):
    return float((pred == y).mean()) if len(y) else None


def main():
    if not LEGACY_CACHE.exists():
        extract_legacy()
    legacy = np.load(LEGACY_CACHE)
    x_legacy_all = normalize_landmarks(legacy["features"])
    found = legacy["found"]

    split = asamyukta_split()
    names = split["class_names"]
    x_tasks_all = split["x_by_index"]
    y_of = split["label_by_index"]
    tr, va, te = (np.array([i for i in split[f"{s}_idx"] if found[i]]) for s in ("train", "val", "test"))
    y_tr, y_va, y_va_te = (np.array([y_of[i] for i in idx]) for idx in (tr, va, te))

    print(f"Training a legacy-landmark model on {len(tr)} images (flip only, 50 epochs)")
    legacy_val_acc, legacy_model = train_variant(
        x_legacy_all[tr], y_tr, x_legacy_all[va], y_va, len(names), epochs=50, rotate_prob=0.0)

    y_va = y_va_te  # everything below is scored on the test split
    problem = np.isin(y_va, [names.index(c) for c in PROBLEM_CLASSES])
    p_legacy = predict(legacy_model, x_legacy_all[te])
    p_tasks = predict(legacy_model, x_tasks_all[te])
    legacy_ok, tasks_ok = p_legacy == y_va, p_tasks == y_va

    shipped = load_attention(REPO / "checkpoints/asamyukta_attention.pt", len(names))
    va_all = split["test_idx"]
    y_va_all = split["y_test"]
    problem_all = np.isin(y_va_all, [names.index(c) for c in PROBLEM_CLASSES])
    p_shipped = predict(shipped, x_tasks_all[va_all[problem_all]])

    result = {
        "legacy_model": {
            "n_train": int(len(tr)),
            "n_test_paired": int(len(te)),
            "best_val_acc_on_legacy": legacy_val_acc,
            "all_test": {
                "acc_legacy_landmarks": accuracy(p_legacy, y_va),
                "acc_tasks_landmarks": accuracy(p_tasks, y_va),
                "legacy_right_tasks_wrong": int((legacy_ok & ~tasks_ok).sum()),
                "tasks_right_legacy_wrong": int((tasks_ok & ~legacy_ok).sum()),
            },
            "problem_classes": {
                "n": int(problem.sum()),
                "acc_legacy_landmarks": accuracy(p_legacy[problem], y_va[problem]),
                "acc_tasks_landmarks": accuracy(p_tasks[problem], y_va[problem]),
                "legacy_right_tasks_wrong": int((legacy_ok & ~tasks_ok & problem).sum()),
                "tasks_right_legacy_wrong": int((tasks_ok & ~legacy_ok & problem).sum()),
            },
        },
        "shipped_model_problem_classes": {
            "n": int(problem_all.sum()),
            "acc_tasks_landmarks": accuracy(p_shipped, y_va_all[problem_all]),
            "errors": int((p_shipped != y_va_all[problem_all]).sum()),
        },
        "problem_classes": PROBLEM_CLASSES,
        "note": "Rebuilt test; the original 222- and 909-image subsets weren't saved.",
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
