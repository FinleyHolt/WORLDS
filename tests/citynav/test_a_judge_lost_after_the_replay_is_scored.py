"""A Judge the transport loses after the replay leaves the episode scored, not re-queued.

When the sweep commits nothing, the Judge is asked once more after the
replay (``run/adjudicate.py::judge_after_replay``), where its commit can no
longer move the scored pose. A transport fault there once re-queued the
episode as infra, so a resume re-rolled exactly the episodes whose Judge the
serve dropped. It now lands ``ok``, scored on the pose the replay reached,
with ``commit_path`` saying why nothing was committed. A defect there still
lands ``crashed``. Vacuity floor: the sweep's Judge was asked, and so was the
one after the replay.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from benchmarks.citynav.run import adjudicate, cli, episode_runner
from worlds.search import SearchLoop


@pytest.fixture
def fly(tmp_path, monkeypatch, stub_block, replay_cfg, write_tour, citynav_row):
    def run(after_replay):
        workdir = write_tour(tmp_path / "citynav_20260101_000000_ep", [(0.0, 60.0)])
        stub_block()
        calls: list[str] = []

        def judge(self, **_kw):
            calls.append("judge")
            if len(calls) == 1:
                return None  # the sweep's Judge commits nothing
            raise after_replay

        monkeypatch.setattr(SearchLoop, "update_compile", lambda self, **kw: None)
        monkeypatch.setattr(SearchLoop, "judge_tour_end", judge)
        replay_cfg.perception_resume_mask_cache = False
        row, infra = episode_runner.run_episode(
            citynav_row(), replay_cfg, {"birmingham_block_1": [{}]}, SimpleNamespace(workdir=None),
            tmp_path, workdir=workdir,
        )
        return row, infra, calls

    return run


def test_a_post_replay_judge_the_serve_dropped_is_scored(tmp_path, fly):
    row, infra, calls = fly(httpx.ConnectError("Connection refused"))
    assert calls == ["judge", "judge"]
    assert infra is None and row["status"] == "ok"
    assert row["commit_path"] == adjudicate.COMMIT_PATH_JUDGE_LOST_TO_TRANSPORT
    assert row["commit_fid"] is None and row["metrics"]["SR"] in (0, 1)
    assert row["metrics"]["steps_taken"] > 0
    assert cli._done_ids(tmp_path) == {row["episode_id"]}


def test_a_post_replay_judge_defect_still_crashes(fly):
    row, infra, calls = fly(KeyError("buildings_9"))
    assert calls == ["judge", "judge"]
    assert infra is None and row["status"] == "crashed" and row["commit_path"] == "crash"
