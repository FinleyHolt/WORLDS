"""A reader restricted to another run's episodes covers exactly those episodes.

A control that flew a whole split reads beside an ablation only over the
episodes the ablation drew. The restriction lands on the pick, so every figure
a reader derives covers one set: the headline, the aborts, and the
shorter-budget column alike, and the attempt, crash, infra and replicate
counts beside them.
"""

from __future__ import annotations

from pathlib import Path

from benchmarks.citynav.analysis import arm_table, replay_at_budget, run_report
from benchmarks.citynav.analysis.rows import episodes_of
from tests.citynav.synthetic_run import episode, finish_run, flown_episode


def _episode(root: Path, name: str, *, stop, commit, target, cfg) -> None:
    """One episode the shipped replay flies, so it re-flies to its row's pose."""
    flown_episode(root, name, cfg, stops=[stop], commit=commit, target=target)


def test_both_readers_cover_exactly_the_episodes_restricted_to(tmp_path, capsys, replay_cfg):
    cfg = replay_cfg
    control = tmp_path / "control"
    control.mkdir()
    # Two episodes the arm also drew, and one only the control flew.
    _episode(control, "shared_hit", stop=(0.0, 30.0), commit=(0.0, 60.0), target=(0.0, 60.0), cfg=cfg)
    _episode(control, "shared_miss", stop=(0.0, 30.0), commit=(0.0, 60.0), target=(0.0, 900.0), cfg=cfg)
    _episode(control, "control_only", stop=(0.0, 30.0), commit=(0.0, 60.0), target=(0.0, 60.0), cfg=cfg)

    arm = tmp_path / "arm"
    arm.mkdir()
    _episode(arm, "shared_hit", stop=(0.0, 30.0), commit=(0.0, 60.0), target=(0.0, 60.0), cfg=cfg)
    _episode(arm, "shared_miss", stop=(0.0, 30.0), commit=(0.0, 60.0), target=(0.0, 900.0), cfg=cfg)
    finish_run(control)
    finish_run(arm)

    only = episodes_of(arm)
    assert only == {"shared_hit", "shared_miss"}

    # Vacuity floor: unrestricted, the control is three episodes at 2/3, so a
    # restriction that silently dropped everything or nothing would show here.
    whole = run_report.report(control)
    assert (whole["scored"], whole["SR"]) == (3, 2)

    restricted = run_report.report(control, only)
    assert (restricted["scored"], restricted["SR"]) == (2, 1)
    run_report.render(restricted)
    out = capsys.readouterr().out
    assert "restricted: 2 scored of the 2 episodes" in out
    # The read counters cover the restricted episodes too.
    assert "replicates_discarded=0" in out and "attempts=2" in out

    everything = replay_at_budget.read(control, 200, 0.5)
    assert everything["replayable"] == 3 and everything["sr_replayable"] == 2
    subset = replay_at_budget.read(control, 200, 0.5, only=only)
    assert subset["selected"] == 2 and subset["replayable"] == 2 and subset["sr_replayable"] == 1


def test_the_documented_command_reads_the_full_run_over_an_arms_episodes(tmp_path, capsys, replay_cfg):
    cfg = replay_cfg
    full, arm = tmp_path / "full", tmp_path / "arm"
    full.mkdir()
    arm.mkdir()
    for name, target in (("shared_hit", (0.0, 60.0)), ("shared_miss", (0.0, 900.0)),
                         ("full_only", (0.0, 60.0))):
        _episode(full, name, stop=(0.0, 30.0), commit=(0.0, 60.0), target=target, cfg=cfg)
    for name, target in (("shared_hit", (0.0, 60.0)), ("shared_miss", (0.0, 900.0))):
        _episode(arm, name, stop=(0.0, 30.0), commit=(0.0, 60.0), target=target, cfg=cfg)
    finish_run(full)
    finish_run(arm)

    assert run_report.main([str(full), "--episodes-of", str(arm)]) == 0
    out = capsys.readouterr().out
    assert f"over the 2 episodes {arm} scores" in out
    assert "restricted: 2 scored of the 2 episodes restricted to" in out
    assert "SR = 1/2 (50.0%)" in out


def test_the_attempt_counts_cover_the_restricted_episodes(tmp_path):
    episode(tmp_path, "a", sr=1)
    episode(tmp_path, "b", sr=0)
    # Outside the restriction: an infra casualty, a crash and its re-fly.
    episode(tmp_path, "out", sr=0, status="infra", row={"error": "WorkerDied"},
            stamp="20260101_000000")
    episode(tmp_path, "out", sr=0, status="crashed", stamp="20260101_010000")
    episode(tmp_path, "out", sr=1, stamp="20260101_020000")
    finish_run(tmp_path)

    whole = run_report.report(tmp_path)
    assert (whole["attempts"], whole["replicates_discarded"], whole["crashed_attempts"],
            whole["infra_attempts"], whole["infra_episodes"]) == (5, 1, 1, 1, 1)

    restricted = run_report.report(tmp_path, {"a", "b"})
    assert (restricted["attempts"], restricted["replicates_discarded"],
            restricted["crashed_attempts"], restricted["infra_attempts"],
            restricted["infra_episodes"], restricted["infra_errors"]) == (2, 0, 0, 0, 0, {})
    assert arm_table.arm_row(tmp_path, {"a", "b"})["infra"] == 0
