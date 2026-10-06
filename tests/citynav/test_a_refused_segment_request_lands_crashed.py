"""An episode whose every SAHI tile the segmenter refuses lands ``crashed``, once.

A 4xx (other than 408 and 429) is the request the client built, refused
(``worlds/perception/sam/detect_client.py::SamRequestRefused``): the method's
fault, scored as a failure. Read as tiles that failed, it once raised
``SamServerOutage``, an infra row re-queued on every resume and never
scored. Vacuity floor: the row names the refusal, and the resume flew
nothing.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import worlds.perception.sam.detect_client as dc
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.run import cli


def test_an_episode_whose_every_tile_is_refused_lands_crashed_once(wire, monkeypatch):
    real_post = wire.sam.post

    def refuse(path, body):
        if path.rstrip("/").endswith("/segment"):
            return 422, {"detail": "concepts: too many items"}
        return real_post(path, body)

    wire.sam.post = refuse
    monkeypatch.setattr(dc, "time", SimpleNamespace(sleep=lambda _s: None, perf_counter=time.perf_counter))
    wire.run()
    wire.run()  # the resume flies nothing: the episode is answered
    rows, _ = _rows.read_ledger(wire.out / "episodes.jsonl")
    (row,) = rows
    assert row["status"] == "crashed" and row["error"].startswith("SamRequestRefused")
    assert "422" in row["error"]
    assert cli._done_ids(wire.out) == {row["episode_id"]}
