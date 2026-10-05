"""A config key nothing reads is refused, not carried.

The compaction block once declared budgets for roles no call site asks for;
they exported env vars that changed nothing and still moved the config's sha
and the manifest's arm. The Reasoner compacts at ``stage2_3_budget`` and the
Examiner, on the grader agent, at ``grader_budget``; any other key in the
block is named at load. Vacuity floor: the shipped config loads.
"""

from __future__ import annotations

import os

import pytest
import yaml

from worlds.bench import run_citynav as rc
from worlds.search.llm.compactor import budget_for


@pytest.fixture
def _env(monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())


def test_the_shipped_config_loads_and_its_budgets_reach_the_call_sites(_env):
    for name in ("SEARCH_COMPACT_STAGE2_3_BUDGET", "SEARCH_COMPACT_GRADER_BUDGET"):
        os.environ.pop(name, None)
    rc._load_config(str(rc.REPO_ROOT / "configs" / "citynav.yaml"))
    assert (budget_for("stage2_3"), budget_for("grader")) == (38000, 38000)


@pytest.mark.parametrize("block, key", [("compact", "examiner_budget"), ("ensemble", "critic_count")])
def test_a_key_no_consumer_reads_is_named(tmp_path, _env, block, key):
    data = yaml.safe_load((rc.REPO_ROOT / "configs" / "citynav.yaml").read_text())
    data[block][key] = 8000
    path = tmp_path / "stray.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(RuntimeError, match=key):
        rc._load_config(str(path))
