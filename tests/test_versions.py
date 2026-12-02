import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_browser_mediapipe_matches_training_version():
    # Training landmarks come from the Python package; the browser must run
    # the same MediaPipe release, or landmarks and handedness labels differ.
    reqs = (REPO / "requirements.txt").read_text()
    py_version = re.search(r"^mediapipe==([\d.]+)$", reqs, re.M).group(1)
    js_versions = set(re.findall(r"@mediapipe/tasks-vision@([\d.]+)",
                                 (REPO / "web/app.js").read_text()))
    assert js_versions == {py_version}
