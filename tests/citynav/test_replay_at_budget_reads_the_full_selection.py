"""The shorter-budget reader reports the full selection, and its own-budget SR is run_report's.

An episode that never flew (here a pre-takeoff abort) did not move at any
budget, so it keeps its recorded failure in the full-selection reading, and so
does one the method raised on, whatever pose its replay reached. The
replayable reading drops both and states how many remain, the set Fig. 3c
draws both budgets on.
"""

from __future__ import annotations

from benchmarks.citynav.analysis import replay_at_budget, run_report
from tests.citynav.synthetic_run import episode, finish_run, flown_episode


def test_the_full_selection_keeps_aborts_as_failures_and_matches_run_report(tmp_path, capsys, replay_cfg):
    cfg = replay_cfg
    # Reached well inside 100 actions.
    flown_episode(tmp_path, "near", cfg, stops=[(0.0, 30.0)], commit=(0.0, 60.0), target=(0.0, 60.0))
    # 650 m north: 130 forward moves, so 100 actions end short and 200 arrive.
    flown_episode(tmp_path, "far", cfg, stops=[(0.0, 600.0)], commit=(0.0, 650.0), target=(0.0, 650.0))
    flown_episode(tmp_path, "miss", cfg, stops=[(0.0, 30.0)], commit=(0.0, 60.0), target=(300.0, 0.0))
    episode(tmp_path, "abort", sr=0, osr=0, commit_path="none", commit_fid=None, steps=0)
    finish_run(tmp_path)

    r = replay_at_budget.read(tmp_path, 100, 0.5)
    assert (r["selected"], r["replayable"], r["never_flew"], r["aborted"]) == (4, 3, 1, 1)
    assert (r["sr_replayable"], r["hit_budget"]) == (2, 1)

    replay_at_budget.render(r, 100)
    out = capsys.readouterr().out
    assert "full selection (n=4; an episode that never flew or crashed keeps its recorded " \
           "outcome): SR@200 = 2/4 (50.0%)  SR@100 = 1/4 (25.0%)" in out
    assert "replayable (n=3): SR@200 = 2/3 (66.7%)  SR@100 = 1/3 (33.3%)" in out

    run_report.main([str(tmp_path)])
    assert "SR = 2/4 (50.0%)" in capsys.readouterr().out


def test_a_flown_episode_without_a_trajectory_is_excluded_and_counted(tmp_path, replay_cfg):
    cfg = replay_cfg
    flown_episode(tmp_path, "near", cfg, stops=[(0.0, 30.0)], commit=(0.0, 60.0), target=(0.0, 60.0))
    episode(tmp_path, "lost", sr=1, steps=40)  # flew, but its trajectory is not on disk
    finish_run(tmp_path)
    r = replay_at_budget.read(tmp_path, 100, 0.5, max_mismatch=0.5)
    assert (r["selected"], r["replayable"], r["missing"]) == (2, 1, 1)


def test_a_crashed_episode_keeps_its_recorded_failure_at_every_budget(tmp_path, capsys, replay_cfg):
    cfg = replay_cfg
    flown_episode(tmp_path, "near", cfg, stops=[(0.0, 30.0)], commit=(0.0, 60.0), target=(0.0, 60.0))
    # The same flight, then the method raised: the runner scored it a failure,
    # and re-flying its replay at 100 actions would land it inside the ring.
    flown_episode(tmp_path, "raised", cfg, stops=[(0.0, 30.0)], commit=(0.0, 60.0), target=(0.0, 60.0),
                  status="crashed", commit_path="crash", commit_fid=None, metrics={"SR": 0})
    finish_run(tmp_path)

    r = replay_at_budget.read(tmp_path, 100, 0.5)
    assert (r["selected"], r["replayable"], r["crashed"], r["never_flew"]) == (2, 1, 1, 0)
    assert (r["sr_replayable"], r["hit_budget"], r["sr_kept"]) == (1, 1, 0)
    replay_at_budget.render(r, 100)
    out = capsys.readouterr().out
    assert "never flew 0 (aborted before takeoff 0); crashed 1;" in out
    assert "SR@200 = 1/2 (50.0%)  SR@100 = 1/2 (50.0%)" in out


def test_the_budget_reader_mutes_the_replays_warnings_and_never_its_errors(tmp_path, monkeypatch, caplog):
    """A shorter budget cuts walks by design, and the replay warns of each
    cut; an error is something else, and reaches the log."""
    import logging

    def read(*a, **k):
        logging.getLogger("benchmarks.citynav.run.replay").warning("replay budget: a cut walk")
        logging.getLogger("benchmarks.citynav.run.replay").error("a fault the read must show")
        return {}

    monkeypatch.setattr(replay_at_budget, "read", read)
    monkeypatch.setattr(replay_at_budget, "render", lambda r, budget: None)
    caplog.set_level(logging.WARNING)
    replay_at_budget.main([str(tmp_path), "--budget", "100"])
    said = [r.getMessage() for r in caplog.records]
    assert "a fault the read must show" in said
    assert "replay budget: a cut walk" not in said


def test_a_trajectory_missing_what_the_replay_records_is_refused(tmp_path, replay_cfg):
    """Every reader of the flight reads the replay's record through one
    loader, which names a record that lacks a key the readers take."""
    import json

    import pytest

    workdir = flown_episode(tmp_path, "near", replay_cfg, stops=[(0.0, 30.0)], commit=(0.0, 60.0),
                            target=(0.0, 60.0))
    finish_run(tmp_path)
    path = workdir / "run" / "compliant_trajectory.json"
    record = json.loads(path.read_text())
    del record["walk_steps"]
    path.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="walk_steps"):
        replay_at_budget.read(tmp_path, 100, 0.5)


def test_the_replay_reads_no_config(tmp_path):
    """The re-fly reads its budget and the recorded trajectory, nothing a
    config holds, so the reader takes no ``--config``."""
    import pytest

    with pytest.raises(SystemExit) as refused:
        replay_at_budget.main([str(tmp_path), "--config", "configs/citynav.yaml"])
    assert refused.value.code == 2
