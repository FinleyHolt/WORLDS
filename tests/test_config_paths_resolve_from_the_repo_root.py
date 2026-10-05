"""A relative ``--config`` resolves against the repo root, wherever the run starts.

The README's commands name ``configs/citynav.yaml`` and ``configs/abl/...``,
which live at the repo root. Resolving a relative path against the module's
own directory looked under ``worlds/bench/configs/`` instead, so a run
started outside the root could not find its config. Vacuity floor: the
loaded config carries the shipped budget.
"""

from __future__ import annotations

import os

from worlds.bench.run_citynav import _load_config


def test_a_relative_config_loads_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.chdir(tmp_path)
    cfg = _load_config("configs/abl/no_examiner.yaml")
    assert cfg.max_steps == 200 and cfg.examiner_enabled is False
