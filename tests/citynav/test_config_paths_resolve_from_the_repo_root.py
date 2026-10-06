"""A relative ``--config`` resolves against the repo root, wherever the run starts.

The README's commands name ``configs/citynav.yaml`` and ``configs/abl/...``,
which live at the repo root. Resolving a relative path against the loading
module's own directory looked under the package (``worlds/bench/configs/``,
where the loader then lived) instead, so a run started outside the root
could not find its config. Vacuity floor: the
loaded config carries the shipped budget.
"""

from __future__ import annotations

from benchmarks.citynav.run.config import load_config


def test_a_relative_config_loads_from_another_directory(tmp_path, monkeypatch, isolated_env):
    monkeypatch.chdir(tmp_path)
    cfg = load_config("configs/abl/no_examiner.yaml")
    assert cfg.max_steps == 200 and cfg.examiner_enabled is False
