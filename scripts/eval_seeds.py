"""Seed spread: retrain each classifier with several training seeds on the
fixed train/val/test split (split seed 42) and report mean and standard
deviation of validation and test accuracy.

Seed 42 uses the checkpoints in checkpoints/ (made by the documented
training commands); the other seeds are retrained here with the same
settings into a temporary directory, so the shipped checkpoints are never
overwritten. Writes eval/seed_results.json. Run from the repo root after
training (about an hour on an M1, mostly the one-hand attention model):
    python scripts/eval_seeds.py
"""
import contextlib
import io
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_asamyukta  # noqa: E402
import train_samyukta  # noqa: E402
from src.data.preprocess import build_asamyukta_dataset, build_samyukta_dataset  # noqa: E402
from src.models.classifier import (AttentionClassifier, MLPClassifier,  # noqa: E402
                                   TwoHandAttentionClassifier, TwoHandMLPClassifier)

SEEDS = [42, 1, 2, 3, 4]
OUT = Path("eval/seed_results.json")
MODELS = [
    # name, trainer module, model class, dataset builder, shipped checkpoint
    ("asamyukta_attention", train_asamyukta, AttentionClassifier, build_asamyukta_dataset,
     "checkpoints/asamyukta_attention.pt"),
    ("asamyukta_mlp", train_asamyukta, MLPClassifier, build_asamyukta_dataset,
     "checkpoints/asamyukta_mlp.pt"),
    ("samyukta_attention", train_samyukta, TwoHandAttentionClassifier, build_samyukta_dataset,
     "checkpoints/samyukta_attention.pt"),
    ("samyukta_mlp", train_samyukta, TwoHandMLPClassifier, build_samyukta_dataset,
     "checkpoints/samyukta_mlp.pt"),
]


def scores(model, data):
    model = model.cpu().eval()
    out = {}
    with torch.no_grad():
        for split in ("val", "test"):
            pred = model(torch.from_numpy(data[f"x_{split}"]).float()).argmax(-1).numpy()
            y = data[f"y_{split}"]
            out[f"{split}_top1"] = float((pred == y).mean())
            out[f"{split}_macro_f1"] = float(f1_score(y, pred, average="macro", zero_division=0))
    return out


def mean_sd(values):
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values),
            "min": min(values), "max": max(values)}


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    results = {}
    for name, trainer, cls, build, shipped in MODELS:
        with contextlib.redirect_stdout(io.StringIO()):
            data = build()
        runs = {}
        for seed in SEEDS:
            t0 = time.time()
            if seed == 42:
                ckpt = torch.load(shipped, map_location="cpu", weights_only=False)
                assert ckpt.get("seed") == 42 and ckpt.get("split_seed") == 42, shipped
                model = cls(n_classes=data["n_classes"])
                model.load_state_dict(ckpt["state_dict"])
            else:
                trainer.seed_everything(seed)
                model = cls(n_classes=data["n_classes"])
                with contextlib.redirect_stdout(io.StringIO()):
                    _, state = trainer.train_one_model(model, data, trainer.DEFAULT_EPOCHS, 64,
                                                       1e-3, device, seed=seed)
                model = cls(n_classes=data["n_classes"])
                model.load_state_dict(state)
            runs[seed] = scores(model, data)
            print(f"{name} seed {seed}: val {runs[seed]['val_top1']:.4f} "
                  f"test {runs[seed]['test_top1']:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        results[name] = {
            "per_seed": runs,
            **{k: mean_sd([r[k] for r in runs.values()])
               for k in ("val_top1", "test_top1", "val_macro_f1", "test_macro_f1")},
            "n_val": int(data["n_val"]), "n_test": int(data["n_test"]),
            "epochs": trainer.DEFAULT_EPOCHS,
        }
    OUT.write_text(json.dumps({"seeds": SEEDS, "split_seed": 42, "results": results}, indent=2))
    for name, r in results.items():
        print(f"{name:<22} val {100 * r['val_top1']['mean']:.2f} ± {100 * r['val_top1']['sd']:.2f}   "
              f"test {100 * r['test_top1']['mean']:.2f} ± {100 * r['test_top1']['sd']:.2f}")


if __name__ == "__main__":
    main()
