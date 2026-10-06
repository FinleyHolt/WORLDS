"""A reader restricted to another run's episodes covers exactly those episodes.

A control that flew a whole split reads beside an ablation only over the
episodes the ablation drew. The restriction lands on the pick, so every figure
a reader derives covers one set: the headline, the aborts, and the
shorter-budget column alike.
"""

from __future__ import annotations

from pathlib import Path

from benchmarks.citynav.analysis import replay_at_budget, run_report
from benchmarks.citynav.analysis.rows import scored_episode_ids
from benchmarks.citynav.tests.synthetic_run import flown_episode, replay_cfg


def _episode(root: Path, name: str, *, stop, commit, target, cfg) -> None:
    """One episode the shipped replay flies, so it re-flies to its row's pose."""
    flown_episode(root, name, cfg, stops=[stop], commit=commit, target=target)


def test_both_readers_cover_exactly_the_episodes_restricted_to(tmp_path, capsys):
    cfg = replay_cfg()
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

    only = scored_episode_ids(arm)
    assert only == {"shared_hit", "shared_miss"}

    # Vacuity floor: unrestricted, the control is three episodes at 2/3, so a
    # restriction that silently dropped everything or nothing would show here.
    whole = run_report.report(control)
    assert set(whole) == {"shared_hit", "shared_miss", "control_only"}
    assert sum(1 for m in whole.values() if m["SR"]) == 2

    restricted = run_report.report(control, only)
    assert set(restricted) == only
    assert sum(1 for m in restricted.values() if m["SR"]) == 1
    out = capsys.readouterr().out
    assert "restricted: 2 scored of the 2 episodes" in out
    # The read counters describe the ROOT. An episode outside the restriction
    # is not a replicate, and counting it as one reads as a duplicate-attempt
    # problem the run does not have.
    assert "replicates_discarded=0" in out and "attempts=3" in out

    everything = replay_at_budget.read(control, 200, cfg, 20.0, 0.5)
    assert everything["replayable"] == 3 and everything["sr_replayable"] == 2
    subset = replay_at_budget.read(control, 200, cfg, 20.0, 0.5, only=only)
    assert subset["selected"] == 2 and subset["replayable"] == 2 and subset["sr_replayable"] == 1


def test_the_documented_command_reads_the_full_run_over_an_arms_episodes(tmp_path, capsys):
    cfg = replay_cfg()
    full, arm = tmp_path / "full", tmp_path / "arm"
    full.mkdir()
    arm.mkdir()
    for name, target in (("shared_hit", (0.0, 60.0)), ("shared_miss", (0.0, 900.0)),
                         ("full_only", (0.0, 60.0))):
        _episode(full, name, stop=(0.0, 30.0), commit=(0.0, 60.0), target=target, cfg=cfg)
    for name, target in (("shared_hit", (0.0, 60.0)), ("shared_miss", (0.0, 900.0))):
        _episode(arm, name, stop=(0.0, 30.0), commit=(0.0, 60.0), target=target, cfg=cfg)

    assert run_report.main([str(full), "--episodes-of", str(arm)]) == 0
    out = capsys.readouterr().out
    assert f"over the 2 episodes {arm} scores" in out
    assert "restricted: 2 scored of the 2 episodes restricted to" in out
    assert "SR = 1/2 (50.0%)" in out
