"""The row the runner writes is the row the canonical reader scores.

The writer and the reader are the two halves of one contract, and nothing
else pins them together: the writer could stamp a key the reader ignores, or
drop one it needs, and every test on either side would still pass. This flies
a fake episode's record through ``record.write_attempt`` and asks
``run_report`` for its SR.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav import episodes
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis import run_report
from benchmarks.citynav.run import record
from tests.citynav.synthetic_run import NO_USAGE, finish_run
from benchmarks.citynav.scoring import score_goal_prediction_citynav_native
from worlds.search import commit_decision


def _rec(episode_id: str, *, final_xy, target_xy, steps: int = 42) -> dict:
    metrics = score_goal_prediction_citynav_native(
        final_pos_xy=final_xy,
        pred_xy=final_xy,
        target_xy=target_xy,
        pos_trajectory=[(0.0, 0.0), final_xy],
        pred_trajectory=[final_xy],
        success_dist_m=20.0,
    )
    metrics["steps_taken"] = steps
    metrics["referent_bucket"] = "car"
    metrics["compile_s"] = 600.0
    return {
        "episode_id": episode_id,
        "map_name": "birmingham_block_5",
        "description": "the yellow car in the parking lot",
        "start_xy": [0.0, 0.0],
        "target_xy": list(target_xy),
        "pred_xy": list(final_xy),
        "final_pos_xy": list(final_xy),
        "visited_xy": [[0.0, 0.0], list(final_xy)],
        "metrics": metrics,
        "llm_usage": dict(NO_USAGE),
    }


def _land(root, episode_id, *, final_xy, target_xy, fallback=None, usage=None, wall_s=None):
    workdir = record.mint_workdir(root, episode_id)
    decision = {"terminal": commit_decision.COMMIT_TERMINAL, "target_fid": "prior_17",
                "world_xy_resolved": list(final_xy)}
    if fallback is not None:
        decision["fallback"] = fallback
    commit_decision.write_commit_decision(
        commit_decision.commit_decision_path(workdir),
        {"decision": commit_decision.stamp_commit_path(decision)},
    )
    rec = _rec(episode_id, final_xy=final_xy, target_xy=target_xy)
    if usage is not None:
        rec["llm_usage"] = usage
    if wall_s is not None:
        rec["metrics"]["compile_s"] = wall_s
    return record.write_attempt(
        rec,
        workdir=workdir,
        out_root=root,
        status=episodes.STATUS_OK,
    )


def test_a_landed_row_carries_the_keys_the_reader_asks_for(tmp_path):
    row = _land(tmp_path, "block::1#0", final_xy=(5.0, 0.0), target_xy=(0.0, 0.0))
    assert row["status"] == episodes.STATUS_OK
    assert row["metrics"]["SR"] == 1
    assert row["metrics"]["success_criterion"] == "ring"
    assert row["metrics"]["scoring_basis"] == "final_pos_xy"
    assert row["commit_fid"] == "prior_17"
    # No ``fallback`` on the decision means the Judge answered for itself.
    assert row["commit_path"] == commit_decision.COMMIT_PATH_JUDGE
    assert row["sr_pred"] == 1
    assert row["flew"] is True
    # The reader's predicates, asked of the row as written.
    assert _rows.is_complete(row)
    assert not _rows.is_infra_abort(row)
    assert not _rows.is_provisional(row)
    # ``workdir`` is relative to the ledger, and the attempt stamp parses
    # out of its name -- that is how replicates of one episode are ordered.
    assert not row["workdir"].startswith("/")
    assert _rows.attempt_stamp(row)


def test_run_report_scores_the_run_the_writer_produced(tmp_path, capsys):
    _land(tmp_path, "block::1#0", final_xy=(5.0, 0.0), target_xy=(0.0, 0.0))
    _land(tmp_path, "block::2#1", final_xy=(500.0, 0.0), target_xy=(0.0, 0.0),
          fallback="rank0_consensus")
    record.infra_row("block::3#2", workdir=None, out_root=tmp_path,
                     error="cuda_oom")
    finish_run(tmp_path)

    # The infra attempt never got a fair run: it is no miss, and a run that
    # has not re-flown it is unfinished, so the read refuses it ...
    with pytest.raises(SystemExit, match="scores 2 of the 3 episodes its manifest selects: "
                                         "1 only ever infrastructure casualties"):
        run_report.main([str(tmp_path)])
    # ... and reads its two scored episodes when told the run is partial.
    assert run_report.main([str(tmp_path), "--allow-partial"]) == 0
    out = capsys.readouterr().out
    assert "scored=2  selected=3 " in out and "*** PARTIAL (--allow-partial)" in out
    assert "SR = 1/2" in out
    assert "infra_attempts=1" in out
    assert "criterion: the 20 m ring on the drone's final replay pose" in out
    # The two commit tiers, each named.
    assert "judge=1" in out
    assert "rank0_consensus=1" in out
    assert "sr_pred" in out
    # The committed fid the writer read off flight/commit_decision.json is
    # the one the provenance strata read.
    assert "provenance prior: selected 2  SR = 1/2 (50.0%)" in out


def test_arm_table_reads_the_run_the_writer_produced(tmp_path):
    from benchmarks.citynav.analysis import arm_table

    _land(tmp_path, "block::1#0", final_xy=(5.0, 0.0), target_xy=(0.0, 0.0), wall_s=3600.0,
          usage={"prompt_tokens": 1000, "completion_tokens": 100, "requests": 7})
    finish_run(tmp_path)
    row = arm_table.arm_row(tmp_path)
    assert (row["n"], row["SR_pct"], row["no_commit"], row["requests"], row["worker_h"]) == (1, 100.0, 0, 7, 1)


def test_a_flying_row_is_no_readers_result_and_the_done_set_reflies_it(tmp_path, capsys):
    """The pre-flight floor (``status: flying``) is no result. The batch
    loop's done-set re-flies the episode it names, and every reader drops it
    the same way, so the two never disagree on what the run answered: here
    the floor sits inside the ring, and a reader that scored it would count a
    success the episode never flew."""
    from benchmarks.citynav.run import cli

    _land(tmp_path, "block::1#0", final_xy=(5.0, 0.0), target_xy=(0.0, 0.0))
    workdir = record.mint_workdir(tmp_path, "block::9#9")
    floor = _rec("block::9#9", final_xy=(0.0, 0.0), target_xy=(0.0, 0.0), steps=0)
    floor.update(status=episodes.STATUS_FLYING, provisional=True, workdir=workdir.name)
    assert floor["metrics"]["SR"] == 1
    episodes.write_episode_json(workdir, floor)
    episodes.append_row(tmp_path, floor)
    finish_run(tmp_path)

    assert cli._done_ids(tmp_path) == {"block::1#0"}
    with pytest.raises(SystemExit, match="scores 1 of the 2 episodes its manifest selects"):
        run_report.main([str(tmp_path)])
    read = _rows.load_scored(tmp_path, allow_partial=True)
    assert set(read.episodes) == {"block::1#0"}
    assert run_report.main([str(tmp_path), "--allow-partial"]) == 0
    assert "SR = 1/1 (100.0%)" in capsys.readouterr().out


def test_cost_is_over_every_row_the_writer_produced(tmp_path, capsys):
    """Every landed row carries a token record, so the cost is over every
    scored episode: one that sent no request spends zero and counts."""
    _land(tmp_path, "block::1#0", final_xy=(5.0, 0.0), target_xy=(0.0, 0.0), wall_s=1800.0,
          usage={"prompt_tokens": 1000, "completion_tokens": 100, "requests": 7})
    _land(tmp_path, "block::2#1", final_xy=(5.0, 0.0), target_xy=(0.0, 0.0), wall_s=1800.0,
          usage={"prompt_tokens": 3000, "completion_tokens": 200, "requests": 3})
    _land(tmp_path, "block::3#2", final_xy=(5.0, 0.0), target_xy=(0.0, 0.0), wall_s=3600.0)
    finish_run(tmp_path)

    run_report.main([str(tmp_path)])
    out = capsys.readouterr().out
    assert "cost per episode (over all 3 scored): mean input=1.3k generated=0.1k" in out
    assert "cost totals: worker h=2  input=4,000  generated=300  requests=10" in out
