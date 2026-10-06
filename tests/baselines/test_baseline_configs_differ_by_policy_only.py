"""A baseline config is the control plus ``policy`` and nothing else.

The comparison stands on the substrate being byte-identical across methods:
the sensor, the prior, the budget, the replay and the ring all come from
``configs/citynav.yaml``, and a baseline yaml that drifted a second key would
be measuring that key under the baseline's name. A baseline file names
``base: citynav.yaml`` and holds only the keys it changes, so its own keys are
its difference.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from benchmarks.citynav.run.config import resolve_config
from benchmarks.citynav.paths import REPO_ROOT

_CONFIGS = REPO_ROOT / "configs"
_BASELINES = sorted(_CONFIGS.glob("baseline_*.yaml"))


def test_there_are_baseline_configs_to_pin() -> None:
    # Vacuity floor: the parametrised test below passes trivially on an
    # empty glob.
    assert len(_BASELINES) >= 2, [p.name for p in _BASELINES]


@pytest.mark.parametrize("path", _BASELINES, ids=[p.stem for p in _BASELINES])
def test_baseline_config_differs_from_the_control_by_policy_only(path: Path) -> None:
    arm = yaml.safe_load(path.read_text())
    assert (path.parent / arm.pop("base")).resolve() == (_CONFIGS / "citynav.yaml").resolve()
    assert arm == {"policy": path.stem.removeprefix("baseline_")}
    assert resolve_config(_CONFIGS / "citynav.yaml").mapping["policy"] == "worlds"
