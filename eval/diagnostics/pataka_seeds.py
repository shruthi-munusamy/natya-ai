"""Seed check for the tilt experiment: test-split Pataka (dataset label
"Pathaka") predicted as Sarpasirsha, for roll+tilt35 and roll-only models
retrained with seeds 1 and 2 (seed 42 results are in rotation_test.json).
Same settings as the shipped model: 80 epochs, rotate_prob 0.8, best epoch
on val.
Output from the Dec 2026 run is in pataka_seeds.txt. Run from the repo root:
    python eval/diagnostics/pataka_seeds.py
"""
import time

from common import asamyukta_split, predict, train_variant

sp = asamyukta_split()
n = sp["class_names"]
x = sp["x_by_index"]
xt, xv, yt, yv = x[sp["train_idx"]], x[sp["val_idx"]], sp["y_train"], sp["y_val"]
xte, yte = x[sp["test_idx"]], sp["y_test"]
P, S = n.index("Pathaka"), n.index("Sarpasirsha")
for tilt in (35.0, 0.0):
    for seed in (1, 2):
        t0 = time.time()
        acc, m = train_variant(xt, yt, xv, yv, len(n), 80, 0.8, tilt, seed=seed)
        p = predict(m, xte[yte == P])
        print(f"tilt={tilt:>4} seed={seed} val={acc:.4f} pataka->sarpasirsha={(p == S).sum()}/{len(p)} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
