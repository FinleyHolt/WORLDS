"""A config whose effective L, M or Examiner concurrency no run can fly as
stamped is refused at load: M in [1, L] and at least one Examiner call in
flight, a shell override included. Vacuity floor: the shipped config loads.
"""

from __future__ import annotations

import os

import pytest
import yaml

from benchmarks.citynav.paths import REPO_ROOT
from benchmarks.citynav.run import config as run_config

CONTROL = REPO_ROOT / "configs" / "citynav.yaml"
KNOBS = ("SEARCH_LAUNCH_L", "SEARCH_KEEP_M", "SEARCH_EXAMINER_MAX_CONCURRENT")


@pytest.fixture(autouse=True)
def _unset_knobs():
    for name in KNOBS:
        os.environ.pop(name, None)


def _config(tmp_path, **ensemble) -> str:
    data = yaml.safe_load(CONTROL.read_text())
    data["ensemble"].update(ensemble)
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


def test_the_shipped_config_loads():
    run_config.load_config(str(CONTROL))


@pytest.mark.parametrize("ensemble", [{"launch_l": 0}, {"keep_m": 0}, {"launch_l": 2, "keep_m": 3}])
def test_an_m_outside_one_to_l_is_refused(tmp_path, ensemble):
    with pytest.raises(RuntimeError, match="keep_m"):
        run_config.load_config(_config(tmp_path, **ensemble))


@pytest.mark.parametrize("name, value", [("SEARCH_LAUNCH_L", "2"), ("SEARCH_EXAMINER_MAX_CONCURRENT", "0"),
                                         ("SEARCH_EXAMINER_MAX_CONCURRENT", "-1")])
def test_a_shell_override_no_run_can_fly_is_refused(name, value):
    os.environ[name] = value
    with pytest.raises(RuntimeError, match=name):
        run_config.load_config(str(CONTROL))
