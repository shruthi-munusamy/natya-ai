# Diagnostics

One-off experiments behind the claims in the main README. Run each from the
repo root. The 222- and 909-image subsets from October weren't saved, so the
skew test is a rebuilt version. The rotation scripts are rebuilt from code
recovered from the October session, with retrained variants because the
original checkpoints were overwritten.

| Script | Output | What it checks |
|---|---|---|
| `skew_test.py` | `skew_test.json` | Legacy vs Tasks-API landmarks on the same held-out images |
| `rotation_test.py` | `rotation_test.json` | Accuracy under rotation; upright Chandrakala/Bramaram; Pataka→Sarpasirsha |
| `pataka_seeds.py` | `pataka_seeds.txt` | Pataka→Sarpasirsha across two more training seeds |
| `two_hand_order.py` | `two_hand_order.json` | Two-hand slot order and MediaPipe's handedness labels |
| `browser/make_images.py`, `browser/run.mjs` | `browser/results.json` | The app in headless Chrome with a fake camera, before and after the IMAGE-mode fix |

`common.py` reproduces the shipped train/validation split by image index.
