"""How much did feeding two hands in detection order (instead of by
handedness label) cost the two-hand classifier?

Training puts the hand MediaPipe labels "Left" in slot 0 (see
src/features/extractor.py). Until this fix, web/app.js passed hands in
MediaPipe's detection order. This script re-runs the Tasks HandLandmarker on
the held-out two-hand validation images and scores the shipped two-hand
model with both orderings. It also checks that the label follows the image
content: on a horizontally flipped image, the hand labelled "Left" should be
the original "Right" hand, mirrored. If so, mirroring the input swaps the
labels, which is why the browser must give MediaPipe the raw, unmirrored
camera frame (the CSS mirror on the video only affects display).

IMAGE mode on still photos approximates, but is not identical to, the
browser's VIDEO mode, which tracks hands between frames and may order them
differently. The labels here come from Python mediapipe 0.10.21. The browser
ran tasks-vision 0.10.3 until this fix, which gave the opposite label for the
same image, so app.js now pins 0.10.21 as well. Run from the repo root:
    python eval/diagnostics/two_hand_order.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import ImageOps
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.loader import load_mudra_dataset
from src.data.preprocess import (SAMYUKTA_MIN_PER_CLASS, filter_samyukta,
                                 load_landmark_cache, normalize_two_hands)
from src.features.extractor import HAND_MODEL_URL, _ensure_model

OUT = Path("eval/diagnostics/two_hand_order.json")


def samyukta_val_indices():
    """Dataset indices of the two-hand validation split, reproducing
    build_samyukta_dataset's filter and split exactly (the split depends
    only on the labels, their count and the seed)."""
    d = load_landmark_cache()
    labels = d["labels"]
    idx = np.where(filter_samyukta(d["gesture_types"], d["hand_present"]))[0]
    ids, counts = np.unique(labels[idx], return_counts=True)
    keep = set(ids[counts >= SAMYUKTA_MIN_PER_CLASS].tolist())
    idx = idx[np.isin(labels[idx], list(keep))]
    lab = labels[idx]
    order = {lid: i for i, lid in enumerate(np.unique(lab))}
    y = np.array([order[l] for l in lab])
    _, val_idx, _, y_val = train_test_split(idx, y, test_size=0.2, stratify=y, random_state=42)
    return val_idx, y_val


def flat(lms):
    return np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32).flatten()


def main():
    classes = json.load(open("web/models/classes.json"))["samyukta"]
    session = ort.InferenceSession("web/models/samyukta_int8.onnx", providers=["CPUExecutionProvider"])
    detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=_ensure_model(HAND_MODEL_URL)),
        running_mode=vision.RunningMode.IMAGE, num_hands=2, min_hand_detection_confidence=0.5,
    ))
    ds = load_mudra_dataset()["train"]
    val_idx, y_val = samyukta_val_indices()

    rows, flip_checks = [], []
    for i, y in tqdm(list(zip(val_idx, y_val)), desc="two-hand val"):
        img = ds[int(i)]["image"].convert("RGB")
        r = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(img)))
        labels = [h[0].category_name for h in r.handedness]
        if len(r.hand_landmarks) != 2 or sorted(labels) != ["Left", "Right"]:
            continue
        detection = [flat(h) for h in r.hand_landmarks]
        by_label = detection if labels[0] == "Left" else detection[::-1]
        rows.append((int(y), detection, by_label, labels[0] != "Left"))

        if len(flip_checks) < 200:
            rf = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                          data=np.array(ImageOps.mirror(img))))
            lf = [h[0].category_name for h in rf.handedness]
            if len(rf.hand_landmarks) == 2 and sorted(lf) == ["Left", "Right"]:
                # If the label follows the hand's appearance, the flipped image's
                # "Left" hand is the original "Right" hand, mirrored (x -> 1 - x).
                pts = lambda res, lab, name: np.array(
                    [[p.x, p.y] for p in res.hand_landmarks[lab.index(name)]])
                mirrored = lambda a: np.column_stack([1 - a[:, 0], a[:, 1]])
                flipped_left = pts(rf, lf, "Left")
                d_swap = np.abs(flipped_left - mirrored(pts(r, labels, "Right"))).mean()
                d_same = np.abs(flipped_left - mirrored(pts(r, labels, "Left"))).mean()
                flip_checks.append(bool(d_swap < d_same))

    def accuracy(slot):
        x = normalize_two_hands(np.stack([np.concatenate(r[slot]) for r in rows]))
        pred = session.run(None, {"landmarks": x.astype(np.float32)})[0].argmax(-1)
        y = np.array([r[0] for r in rows])
        return float((pred == y).mean()), pred

    old_acc, old_pred = accuracy(1)
    new_acc, new_pred = accuracy(2)
    swapped = np.array([r[3] for r in rows])
    result = {
        "n_val_images": int(len(val_idx)),
        "n_scored": len(rows),
        "detection_order_differs_from_label_order": float(swapped.mean()),
        "accuracy_detection_order_old": old_acc,
        "accuracy_label_order_new": new_acc,
        "accuracy_on_swapped_images_old": float((old_pred[swapped] == np.array([r[0] for r in rows])[swapped]).mean()) if swapped.any() else None,
        "accuracy_on_swapped_images_new": float((new_pred[swapped] == np.array([r[0] for r in rows])[swapped]).mean()) if swapped.any() else None,
        "n_predictions_changed": int((old_pred != new_pred).sum()),
        "mirror_check_n": len(flip_checks),
        "mirror_check_label_follows_appearance": float(np.mean(flip_checks)) if flip_checks else None,
        "classes": classes,
    }
    OUT.write_text(json.dumps(result, indent=2))
    for k, v in result.items():
        if k != "classes":
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
