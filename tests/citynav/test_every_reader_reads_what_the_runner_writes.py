"""Every reader reads the run root the runner writes.

The readers were written against a contract; this drives the runner's own
writers into one run root (``flown_run``) and runs every reader in
``analysis/`` over it, so a writer and a reader that disagree fail here rather
than on a release run. A run that has not re-flown its infrastructure casualty
is unfinished, and every reader refuses it; the run then resumes into its own
root as the batch loop does, re-flying only that episode, and every reader
reads the finished root. Vacuity floor: every reader's headline names all five
episodes.
"""

from __future__ import annotations

import json
import shutil

import pytest

from benchmarks.citynav.analysis import (
    ab_report,
    arm_table,
    candidate_coverage,
    examiner_calibration,
    graph_growth,
    episode_trace,
    failure_stages,
    leg_accuracy,
    replay_at_budget,
    run_report,
    stage_cost,
    trajectory_outcomes,
    verification,
    vote_override,
)


def test_every_reader_reads_the_root_the_runner_writes(tmp_path, monkeypatch, capsys, flown_run):
    root, resume = flown_run.root, flown_run.resume
    COMMITTED = flown_run.COMMITTED
    ledger = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
    # Flown in order: the commit, the slow call, the crash, the abort, the outage.
    commits, slow, crashes, aborts, outage = ledger
    assert [r["status"] for r in ledger] == ["ok", "ok", "crashed", "ok", "infra"]
    assert commits["commit_path"] == "judge" and commits["commit_fid"] == COMMITTED
    assert slow["llm_usage"]["timed_out"] == 1
    assert crashes["commit_path"] == "crash"
    assert aborts["commit_path"] == "none" and aborts["metrics"]["steps_taken"] == 0
    assert outage["error"] == "ConnectError" and "metrics" not in outage

    # Unfinished: the infrastructure casualty is no miss, and no reader scores
    # the run without it.
    for main in (run_report.main, arm_table.main, candidate_coverage.main, replay_at_budget.main,
                 trajectory_outcomes.main, leg_accuracy.main, graph_growth.main,
                 verification.main, examiner_calibration.main, stage_cost.main,
                 failure_stages.main, vote_override.main):
        with pytest.raises(SystemExit, match="scores 4 of the 5 episodes its manifest selects: "
                                             "1 only ever infrastructure casualties"):
            main([str(root)])

    resume()
    statuses = [json.loads(line)["status"] for line in (root / "episodes.jsonl").read_text().splitlines()]
    assert statuses == ["ok", "ok", "crashed", "ok", "infra", "ok"]

    capsys.readouterr()
    assert run_report.main([str(root)]) == 0
    out = capsys.readouterr().out
    assert "bake: verified " in out and "split and 1 ortho rasters' SHA256SUMS entries match" in out
    assert ("scored=5  selected=5  attempts=6  replicates_discarded=0  "
            "no_metrics=0  crashed_attempts=1  infra_attempts=1") in out  # infra apart
    assert "PARTIAL" not in out
    assert "SR = 3/5 (60.0%)" in out and "OSR = 3/5 (60.0%)" in out
    assert "aborted before takeoff (no commit, never flew; scored as failures) = 1" in out
    assert "crashed (scored as failures) = 1" in out
    assert "no commitment = 1 (aborted 1, flew without a commit 0)" in out
    assert "provenance prior: selected 3  SR = 3/3 (100.0%)" in out

    assert arm_table.main([str(root), "--json"]) == 0
    (arm,) = json.loads(capsys.readouterr().out)
    assert (arm["n"], arm["selected"], arm["SR_pct"], arm["crashed"], arm["no_commit"], arm["infra"]) == (
        5, 5, 60.0, 1, 1, 1)
    assert arm["policy"] == "worlds" and arm["effort"] == "0.99"

    # A second arm: the same run under another root, as a paired reader sees it.
    twin = tmp_path / "twin"
    shutil.copytree(root, twin)
    assert ab_report.main([str(root), str(twin), "--allow-mismatch", "model"]) == 0
    out = capsys.readouterr().out
    assert "selection: identical" in out and "bake: identical" in out
    assert "A/B paired: n=5" in out and "Δ (B - A)=+0.000" in out

    assert candidate_coverage.main([str(root), str(twin)]) == 0
    out = capsys.readouterr().out
    assert "Table II over the 3 episodes every arm planned and judged (of 5 every arm scored)" in out
    assert out.count("    100.0%        0.0%") == 2

    r = replay_at_budget.read(root, 100)
    assert (r["scored"], r["selected"], r["replayable"], r["never_flew"], r["aborted"], r["crashed"]) == (
        5, 5, 3, 1, 1, 1)
    assert (r["mismatch"], r["missing"], r["sr_replayable"]) == (0, 0, 3)
    replay_at_budget.render(r, 100)
    assert "full selection (n=5;" in capsys.readouterr().out

    assert trajectory_outcomes.main([str(root)]) == 0
    out = capsys.readouterr().out
    assert "trajectory outcomes over 5 scored episodes" in out
    assert "    finished inside      3/5 (60.0%)" in out

    legs = leg_accuracy.read(root)
    assert (legs["episodes"], len(legs["completed"]), legs["cut"], legs["not_started"]) == (3, 3, 0, 0)
    leg_accuracy.render(leg_accuracy.summary(root, legs))
    assert "sensing legs over 3 episodes with a recorded flight: 3 completed" in capsys.readouterr().out

    # Every reader prints the same numbers as JSON on --json, and nothing else.
    for main, argv, headline, expected in (
        (run_report.main, [root], lambda j: j[0]["scored"], 5),
        (arm_table.main, [root], lambda j: j[0]["n"], 5),
        (ab_report.main, [root, twin, "--allow-mismatch", "model"], lambda j: j["paired"]["n"], 5),
        (candidate_coverage.main, [root, twin], lambda j: j["paired"], 3),
        (replay_at_budget.main, [root, "--budget", "100"], lambda j: j["roots"][0]["scored"], 5),
        (trajectory_outcomes.main, [root], lambda j: j[0]["n"], 5),
        (leg_accuracy.main, [root], lambda j: j[0]["completed"], 3),
        (graph_growth.main, [root], lambda j: (j[0]["episodes"], j[0]["crashed_left_out"]), (4, 1)),
        (verification.main, [root], lambda j: (j[0]["episodes_with_stops"], j[0]["stops"]), (3, 3)),
        (examiner_calibration.main, [root], lambda j: (j[0]["verdicts"], j[0]["unplaced"]), (0, 0)),
        (stage_cost.main, [root], lambda j: (j[0]["n"], j[0]["usage_mismatch"]), (5, 0)),
        (failure_stages.main, [root], lambda j: j[0]["n"], 5),
        (vote_override.main, [root], lambda j: (j[0]["judge_commits"], j[0]["no_commit"]), (3, 2)),
        (episode_trace.main, [root, commits["episode_id"]], lambda j: j["commit"]["fid"], COMMITTED),
    ):
        assert main([*map(str, argv), "--json"]) == 0
        assert headline(json.loads(capsys.readouterr().out)) == expected, main.__module__
