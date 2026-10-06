"""The snap and the replay arrive within one tolerance, and no config moves it.

The replay counts a leg arrived within ``ARRIVAL_TOL_M`` of its target and
the snap stops a leg within the same number. A config block that set the
replay's tolerance alone would have left the snap at its own literal: a
tolerance under the snap's would score every arrived leg unreached.
"""

from __future__ import annotations

import pytest
import yaml

from benchmarks.citynav.paths import REPO_ROOT
from benchmarks.citynav.run import config as run_config


def test_a_config_cannot_set_an_arrival_tolerance(tmp_path, isolated_env):
    data = yaml.safe_load((REPO_ROOT / "configs" / "citynav.yaml").read_text())
    data["flight_model"] = {"arrival_tol_m": 1.0}
    path = tmp_path / "tolerance.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(RuntimeError, match="flight_model"):
        run_config.load_config(str(path))
