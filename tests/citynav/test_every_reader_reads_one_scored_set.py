"""Every reader starts from one read: the pick, the restriction, the scored episodes and the manifest's ring.

An episode is scored when its picked attempt carries ``metrics.SR``, the bit
the runner lands on every ``ok`` and ``crashed`` row; a row that carries
metrics without one is scored by no reader, rather than by some readers as a
failure. A reader that measures against the ring takes the radius the run's
manifest records (``config_resolved.success_radius_m``) and refuses a manifest
that records none, so no reader measures against a radius the run did not
score with.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.analysis import arm_table, failure_stages, rows, run_report, replay_at_budget
from benchmarks.citynav.analysis import candidate_coverage as cc
from benchmarks.citynav.analysis import trajectory_outcomes as to
from tests.citynav.synthetic_run import (
    CONTROL_CONFIG,
    episode,
    finish_run,
    flown_episode,
    manifest,
)


def test_a_row_without_sr_is_scored_by_no_reader(tmp_path):
    episode(tmp_path, "hit", sr=1)
    episode(tmp_path, "miss", sr=0)
    episode(tmp_path, "no_sr", sr=0, metrics={"SR": None})
    finish_run(tmp_path)

    # Three selected, two scored: the read says so rather than score it a miss.
    with pytest.raises(SystemExit, match="scores 2 of the 3 episodes .* 1 landed without an SR"):
        rows.load_scored(tmp_path)
    assert set(rows.load_scored(tmp_path, allow_partial=True).episodes) == {"hit", "miss"}
    assert rows.episodes_of(tmp_path, allow_partial=True) == {"hit", "miss"}
    r = run_report.report(tmp_path, allow_partial=True)
    assert (r["scored"], r["SR"]) == (2, 1)
    assert arm_table.arm_row(tmp_path, allow_partial=True)["n"] == 2
    assert to.read(tmp_path, allow_partial=True)["n"] == 2


@pytest.mark.parametrize(("ring", "hits"), [(20.0, 0), (30.0, 1)])
def test_the_ring_is_the_one_the_manifest_records(tmp_path, capsys, ring, hits, replay_cfg):
    cfg = replay_cfg
    # The replay ends at the commit, 25 m short of the target.
    flown_episode(tmp_path, "short", cfg, stops=[(0.0, 30.0)], commit=(0.0, 60.0), target=(0.0, 85.0))
    finish_run(tmp_path, manifest({**CONTROL_CONFIG, "success_radius_m": ring}))

    r = replay_at_budget.read(tmp_path, 200)
    assert (r["ring_m"], r["hit_budget"]) == (ring, hits)
    to.render(to.read(tmp_path))
    assert f"against the {ring:g} m region" in capsys.readouterr().out


def test_a_manifest_without_a_ring_refuses_the_readers_that_measure_against_it(tmp_path, replay_cfg):
    cfg = replay_cfg
    flown_episode(tmp_path, "near", cfg, stops=[(0.0, 30.0)], commit=(0.0, 60.0), target=(0.0, 60.0))
    finish_run(tmp_path, manifest({"max_steps": 200}))
    with pytest.raises(SystemExit, match="success_radius_m"):
        replay_at_budget.read(tmp_path, 200)
    with pytest.raises(SystemExit, match="success_radius_m"):
        to.read(tmp_path)


def test_arms_scored_against_different_rings_are_not_one_table(tmp_path):
    for name, ring in (("k1", 20.0), ("k2", 30.0)):
        episode(tmp_path / name, "e0", sr=1)
        finish_run(tmp_path / name, manifest({**CONTROL_CONFIG, "success_radius_m": ring}))
    with pytest.raises(SystemExit, match="different rings"):
        cc.table([tmp_path / "k1", tmp_path / "k2"], tmp_path / "tiles")
    with pytest.raises(SystemExit, match="different rings"):
        failure_stages.read_roots([tmp_path / "k1", tmp_path / "k2"], tmp_path / "tiles")
