"""run_report prints aborts and crashes on their own lines and scores both as failures.

An abort committed nothing and never flew (``commit_path: none``, zero
steps); a crash is an episode the runner landed as a scored failure
(``status: crashed``). A ``<reason>:none`` commit path (the post-replay Judge
lost to the transport) committed nothing too. Both stay in every denominator. SPL is the mean over
every scored episode with an unsuccessful one scoring 0, whatever its row
carries; SR given entry is SR over OSR.
"""

from __future__ import annotations


from benchmarks.citynav.analysis import rows, run_report
from tests.citynav.synthetic_run import episode, finish_run


def _run(root) -> None:
    episode(root, "hit_a", sr=1, spl=0.8)
    episode(root, "hit_b", sr=1, spl=0.6)
    episode(root, "entered_left", sr=0, osr=1)
    # A pre-takeoff abort whose start sat inside the ring: SR is 0 and its
    # stale spl_pos must not count.
    episode(root, "abort", sr=0, osr=0, spl=1.0, commit_path="none", commit_fid=None, steps=0)
    episode(root, "crash", sr=0, osr=0, status="crashed", commit_path="crash", commit_fid=None,
            steps=0, row={"error": "ValueError: boom"})
    episode(root, "flew_no_commit", sr=0, osr=0, commit_path="none", commit_fid=None, steps=30)
    # The post-replay Judge lost to the transport: flown, scored, nothing committed.
    episode(root, "judge_lost", sr=0, osr=0, commit_path="judge_lost_to_transport:none",
            commit_fid=None, steps=30)
    finish_run(root)


def test_aborts_and_crashes_are_their_own_lines_and_stay_in_the_denominator(tmp_path, capsys):
    _run(tmp_path)
    assert run_report.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "scored=7 " in out
    # The read counts the crashed attempt apart, inside the denominator.
    assert "no_metrics=0  crashed_attempts=1  infra_attempts=0" in out
    assert "SR = 2/7 (28.6%)" in out
    assert "OSR = 3/7 (42.9%)" in out
    assert "SPL = 0.200 (mean over 7; an unsuccessful episode scores 0)" in out
    assert "aborted before takeoff (no commit, never flew; scored as failures) = 1" in out
    assert "crashed (scored as failures) = 1" in out
    assert "no commitment = 3 (aborted 1, flew without a commit 2)" in out
    assert "conversion(SR|OSR)=2/3 (66.7%)" in out


def test_a_clean_attempt_supersedes_a_crashed_one(tmp_path, capsys):
    episode(tmp_path, "e0", sr=0, status="crashed", stamp="20260101_000000")
    episode(tmp_path, "e0", sr=1, stamp="20260101_010000")
    finish_run(tmp_path)
    episodes = rows.load_scored(tmp_path).episodes
    assert episodes["e0"].metrics["SR"] == 1
    assert run_report.outcome_counts(episodes)["crashed"] == 0
    # The header counts the superseded crashed ATTEMPT; the outcome line counts
    # crashed EPISODES, and the episode's result is the clean attempt.
    run_report.main([str(tmp_path)])
    out = capsys.readouterr().out
    assert "attempts=2  replicates_discarded=1  no_metrics=0  crashed_attempts=1" in out
    assert "crashed (scored as failures) = 0" in out


def test_a_success_without_spl_is_counted(tmp_path):
    episode(tmp_path, "e0", sr=1, metrics={"spl_pos": None})
    episode(tmp_path, "e1", sr=1, spl=0.5)
    finish_run(tmp_path)
    mean, missing = run_report.spl(rows.load_scored(tmp_path).metrics)
    assert (mean, missing) == (0.25, 1)


def test_a_flight_mission_that_flew_and_observed_no_stop_is_no_abort(tmp_path, capsys):
    """A flight row's steps are the stops it observed: a mission that flew
    its first leg and ended there (``ended_by: unimaged``) has zero steps and
    a track past its launch, so it flew without a commit."""
    episode(tmp_path, "unimaged", sr=0, osr=0, commit_path="none", commit_fid=None, steps=0,
            row={"visited_xy": [[0.0, 0.0], [40.0, 30.0]]})
    episode(tmp_path, "no_tour", sr=0, osr=0, commit_path="none", commit_fid=None, steps=0,
            row={"visited_xy": [[0.0, 0.0]]})
    finish_run(tmp_path)
    assert run_report.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "aborted before takeoff (no commit, never flew; scored as failures) = 1" in out
    assert "no commitment = 2 (aborted 1, flew without a commit 1)" in out
