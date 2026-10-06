"""scripts/fetch_upstream.sh pins every upstream file the harness reads, and refuses a different one.

The shared 1,000 are positions in a seeded shuffle of the split's rows, so a
split file with other rows draws other episodes. Every split the harness can
name and the CityRefer answer key carry a pinned sha256, and a file in place
that does not match it exits 1.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from benchmarks.citynav.paths import SPLIT_FILES
from benchmarks.citynav.paths import REPO_ROOT

_SCRIPT = REPO_ROOT / "scripts" / "fetch_upstream.sh"
_PIN = re.compile(r"^([0-9a-f]{64})  (data/\S+)$", re.MULTILINE)


def _run(root: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "CITYNAV_ROOT": str(root)}
    return subprocess.run(["bash", str(_SCRIPT)], env=env, capture_output=True, text=True)


def test_every_split_and_the_answer_key_is_pinned():
    pinned = {path for _, path in _PIN.findall(_SCRIPT.read_text())}
    want = {f"data/citynav/{name}" for name in SPLIT_FILES.values()} | {"data/cityrefer/objects.json"}
    assert pinned == want


def test_a_missing_file_is_listed_and_a_different_one_refused(tmp_path):
    empty = _run(tmp_path)
    assert empty.returncode == 0, empty.stderr
    assert "missing   data/citynav/citynav_test_unseen.json" in empty.stdout

    (tmp_path / "data" / "citynav" / "citynav_test_unseen.json").write_text("[]")
    refused = _run(tmp_path)
    assert refused.returncode == 1
    assert "MISMATCH  data/citynav/citynav_test_unseen.json" in refused.stdout
