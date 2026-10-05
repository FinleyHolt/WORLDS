"""A baseline config is the headline arm plus ``policy`` and nothing else.

The comparison stands on the substrate being byte-identical across methods:
the sensor, the prior, the budget, the replay and the ring all come from
``configs/citynav.yaml``, and a baseline yaml that drifted a second key would
be measuring that key under the baseline's name.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
_BASELINES = sorted(_CONFIGS.glob("baseline_*.yaml"))


def test_there_are_baseline_configs_to_pin() -> None:
    # Vacuity floor: the parametrised test below passes trivially on an
    # empty glob.
    assert len(_BASELINES) >= 2, [p.name for p in _BASELINES]


@pytest.mark.parametrize("path", _BASELINES, ids=[p.stem for p in _BASELINES])
def test_baseline_config_differs_from_the_headline_by_policy_only(path: Path) -> None:
    headline = yaml.safe_load((_CONFIGS / "citynav.yaml").read_text())
    arm = yaml.safe_load(path.read_text())
    policy = path.stem.removeprefix("baseline_")
    assert arm.pop("policy") == policy
    assert "policy" not in headline
    assert arm == headline, {
        k: (headline.get(k), arm.get(k))
        for k in set(headline) | set(arm)
        if headline.get(k) != arm.get(k)
    }
