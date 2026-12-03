"""Pick 3 test-split images per class for the browser check and write them,
with a manifest, to data/browser_check/ (gitignored). Run from the repo root:
    python eval/diagnostics/browser/make_images.py
"""
import collections
import contextlib
import io
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from src.data.loader import load_mudra_dataset  # noqa: E402
from src.data.preprocess import build_asamyukta_dataset, build_samyukta_dataset  # noqa: E402

OUT = REPO / "data/browser_check"
PER_CLASS = 3


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load_mudra_dataset()["train"]
    names = json.load(open(REPO / "web/models/mudra_display_names.json"))
    for kind, build in [("one_hand", build_asamyukta_dataset), ("two_hand", build_samyukta_dataset)]:
        with contextlib.redirect_stdout(io.StringIO()):
            d = build()
        picked = collections.defaultdict(list)
        for i, y in zip(d["idx_test"], d["y_test"]):
            if len(picked[y]) < PER_CLASS:
                picked[y].append(int(i))
        manifest = []
        for y, rows in sorted(picked.items()):
            raw = d["class_names"][y]
            for i in rows:
                path = OUT / f"{i}.png"
                ds[i]["image"].convert("RGB").save(path)
                manifest.append({"idx": i, "true": names.get(raw, raw), "path": str(path)})
        (OUT / f"{kind}.json").write_text(json.dumps(manifest, indent=2))
        print(kind, len(manifest), "images")


if __name__ == "__main__":
    main()
