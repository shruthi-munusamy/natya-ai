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


def test_browser_hand_detector_matches_training_settings():
    # Running mode, hand count and detection threshold must match the
    # extractor that produced the training landmarks.
    js = (REPO / "web/app.js").read_text()
    block = js[js.index("HandLandmarker.createFromOptions"):]
    block = block[:block.index("});")]
    py = (REPO / "src/features/extractor.py").read_text()
    assert 'runningMode: "IMAGE"' in block and "RunningMode.IMAGE" in py
    assert "numHands: 2" in block and "num_hands=2" in py
    assert "minHandDetectionConfidence: 0.5" in block
    assert "min_detection_confidence: float = 0.5" in py
    assert "handLandmarker.detect(video)" in js and "handLandmarker.detectForVideo" not in js
