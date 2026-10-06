"""Landing a row rides out a write the filesystem drops, a bounded number of times.

The flight a row records is already paid for, so a write that fails on the
host's weather (a stale NFS handle, a full disk freed a moment later) is
tried again, ``record.LANDING_ATTEMPTS`` times in all, before the attempt is
given up as infra. A write that keeps failing raises; nothing loops.
Vacuity floor: the first writes really failed, and the row landed once.
"""

from __future__ import annotations

import errno
import json

import pytest

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.run import record


def _flaky(monkeypatch, fails: int):
    real = _episodes.append_row
    calls = {"n": 0}

    def append(root, row):
        calls["n"] += 1
        if calls["n"] <= fails:
            raise OSError(errno.ESTALE, "Stale file handle")
        real(root, row)

    monkeypatch.setattr(record.episodes, "append_row", append)
    monkeypatch.setattr(record.time, "sleep", lambda _s: None)
    return calls


def _rec() -> dict:
    return {"episode_id": "e", "map_name": "birmingham_block_1", "metrics": {"SR": 1}}


def test_a_dropped_ledger_write_is_tried_again(tmp_path, monkeypatch):
    calls = _flaky(monkeypatch, fails=record.LANDING_ATTEMPTS - 1)
    workdir = tmp_path / "citynav_20260101_000000_e"
    workdir.mkdir()
    record.write_attempt(_rec(), workdir=workdir, out_root=tmp_path, status="ok")
    assert calls["n"] == record.LANDING_ATTEMPTS
    lines = (tmp_path / _episodes.EPISODES_JSONL).read_text().splitlines()
    assert [json.loads(line)["episode_id"] for line in lines] == ["e"]


def test_a_write_that_keeps_failing_raises_after_its_attempts(tmp_path, monkeypatch):
    calls = _flaky(monkeypatch, fails=100)
    with pytest.raises(OSError):
        record.infra_row("e", workdir=None, out_root=tmp_path, error="ConnectError")
    assert calls["n"] == record.LANDING_ATTEMPTS
