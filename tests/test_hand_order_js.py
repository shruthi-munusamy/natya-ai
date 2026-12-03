import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


# Skip locally without node, but never on CI, where a skip would hide the test.
@pytest.mark.skipif(shutil.which("node") is None and not os.environ.get("CI"),
                    reason="node not installed")
def test_browser_hand_order():
    result = subprocess.run(
        ["node", "--test", "tests/js/*.test.js"], cwd=REPO, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
