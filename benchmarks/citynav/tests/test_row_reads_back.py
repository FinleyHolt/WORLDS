"""The row the runner writes is the row the canonical reader scores.

The writer and the reader are the two halves of one contract, and nothing
else pins them together: the writer could stamp a key the reader ignores, or
drop one it needs, and every test on either side would still pass. This flies
a fake episode's record through ``record.write_attempt`` and asks
``run_report`` for its SR.
"""

from __future__ import annotations

import json

from benchmarks.citynav import episodes
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis import run_report
from benchmarks.citynav.run_benchmark import record
from worlds.bench.eval import score_goal_prediction_citynav_native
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

    scored = run_report.report(tmp_path)
    out = capsys.readouterr().out

    # Two scored episodes; the infra attempt never got a fair run and is
    # excluded rather than counted as a miss.
    assert len(scored) == 2
    assert "SR = 1/2" in out
    assert "infra(re-queued)=1" in out
    assert "criterion: 20 m ring" in out or "ring" in out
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
    row = arm_table.arm_row(tmp_path)
    assert (row["n"], row["SR_pct"], row["no_commit"], row["requests"], row["worker_h"]) == (1, 100.0, 0, 7, 1)


def test_the_provisional_floor_is_never_scored(tmp_path):
    workdir = record.mint_workdir(tmp_path, "block::9#9")
    workdir.mkdir(parents=True, exist_ok=True)
    floor = _rec("block::9#9", final_xy=(0.0, 0.0), target_xy=(0.0, 0.0), steps=0)
    floor["status"] = episodes.STATUS_FLYING
    floor["provisional"] = True
    episodes.write_episode_json(workdir, floor)
    assert _rows.is_provisional(json.loads((workdir / episodes.EPISODE_JSON).read_text()))


def test_cost_totals_sum_only_the_rows_that_carry_a_token_record(tmp_path, capsys):
    """An episode with no token record is outside the token sums and the line
    says how many it covers.

    Reading a missing record as zero understates an arm by however many
    episodes went unmeasured, and nothing about the total would look wrong.
    The wall is summed over every scored row either way.
    """
    _land(tmp_path, "block::1#0", final_xy=(5.0, 0.0), target_xy=(0.0, 0.0), wall_s=1800.0,
          usage={"prompt_tokens": 1000, "completion_tokens": 100, "requests": 7})
    _land(tmp_path, "block::2#1", final_xy=(5.0, 0.0), target_xy=(0.0, 0.0), wall_s=1800.0,
          usage={"prompt_tokens": 3000, "completion_tokens": 200, "requests": 3})
    _land(tmp_path, "block::3#2", final_xy=(5.0, 0.0), target_xy=(0.0, 0.0), wall_s=3600.0)

    run_report.report(tmp_path)
    out = capsys.readouterr().out
    assert "cost: token record on 2 of 3 scored episodes; wall clock on 3" in out
    assert "cost per episode: mean input=2.0k generated=0.1k" in out
    assert "cost totals: worker h=2  input=4,000  generated=300  requests=10" in out
