"""A config key nothing reads is refused, not carried.

A key no call site reads would export an env var that changes nothing and
still move the config's sha and the manifest's arm. The Reasoner compacts at
``reasoner_budget`` and the Examiner at ``examiner_budget``; any other key in
the block is named at load. Vacuity floor: the shipped config loads.
"""

from __future__ import annotations

import os

import pytest
import yaml

from benchmarks.citynav.paths import REPO_ROOT
from benchmarks.citynav.run import config as run_config
from worlds.search.llm.compactor import budget_for


def test_the_shipped_config_loads_and_its_budgets_reach_the_call_sites():
    for name in ("SEARCH_COMPACT_REASONER_BUDGET", "SEARCH_COMPACT_EXAMINER_BUDGET"):
        os.environ.pop(name, None)
    run_config.load_config(str(REPO_ROOT / "configs" / "citynav.yaml"))
    assert (budget_for("reasoner"), budget_for("examiner")) == (38000, 38000)


@pytest.mark.parametrize("block, key", [("compact", "judge_budget"), ("compact", "enable"), ("ensemble", "keep_count"),
                                        ("sam", "min_area"), ("", "flight_model")])
def test_a_key_no_consumer_reads_is_named(tmp_path, block, key):
    data = yaml.safe_load((REPO_ROOT / "configs" / "citynav.yaml").read_text())
    (data[block] if block else data)[key] = 8000
    path = tmp_path / "stray.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(RuntimeError, match=key):
        run_config.load_config(str(path))


@pytest.mark.parametrize("key", ["max_steps", "altitude_m", "rgb_upscale_px", "examiner_timeout_s",
                                 "sensor", "ensemble.keep_m", "compact.examiner_budget",
                                 "sam.sahi_nms_iou"])
def test_a_key_the_control_declares_is_never_defaulted(tmp_path, key):
    """Every key is the config's: a config without one is refused naming it,
    never flown on a value the code holds."""
    data = yaml.safe_load((REPO_ROOT / "configs" / "citynav.yaml").read_text())
    block, _, name = key.rpartition(".")
    del (data[block] if block else data)[name]
    path = tmp_path / "short.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(RuntimeError, match=f"missing key.*{key}"):
        run_config.load_config(str(path))
