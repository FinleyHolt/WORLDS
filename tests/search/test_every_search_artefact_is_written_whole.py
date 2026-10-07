"""Every search artefact is written whole or not at all, and a failed write raises.

A writer that logged a failed write and went on would read a full disk as a
stop with no record. The stop's ``stop_round.json``, the tour, the finalized
records and the commit decision go through one writer, flushed to disk
before the rename, and a failure leaves the episode for the runner to
classify.
"""

from __future__ import annotations

import json

import pytest

from worlds.search.reasoning import workdir as workdir_mod
from worlds.search.reasoning.workdir import write_json_atomic


def test_a_write_lands_whole_sorted_and_leaves_no_temporary(tmp_path):
    path = tmp_path / "deep" / "stop_round.json"
    write_json_atomic(path, {"b": 1, "a": [2]})
    assert json.loads(path.read_text()) == {"a": [2], "b": 1}
    assert path.read_text().index('"a"') < path.read_text().index('"b"')
    assert [p.name for p in path.parent.iterdir()] == ["stop_round.json"]


def test_a_failed_write_raises_and_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "stop_round.json"
    write_json_atomic(path, {"stop": 1})

    def full_disk(_fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(workdir_mod.os, "fsync", full_disk)
    with pytest.raises(OSError):
        write_json_atomic(path, {"stop": 2})
    assert json.loads(path.read_text()) == {"stop": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["stop_round.json"]


def test_a_non_finite_number_is_refused_and_nothing_lands(tmp_path):
    path = tmp_path / "compliant_trajectory.json"
    with pytest.raises(ValueError):
        write_json_atomic(path, {"pose": [1.0, float("nan")]})
    assert list(tmp_path.iterdir()) == []
