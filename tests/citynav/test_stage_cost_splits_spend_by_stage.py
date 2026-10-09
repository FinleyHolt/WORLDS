"""stage_cost splits each episode's tokens, requests and call-seconds by the stage that spent them.

The stage is read off what the transcript records for every call: the
caller (``reasoner``, ``examiner``, ``judge``, ``compactor``) and the call's
params. A Reasoner call under the ``stage1_plan`` schema is Interpret, under
``stage2_tour_plan`` Ask; a Reasoner tool turn offering ``record_evidence``
is a stop round, any other Reasoner tool turn Ground. Every number is a mean
over the scored episodes; a call with no answer is counted apart. The
transcript's totals are checked against the row's ``llm_usage``, and the
compile's ``race.json`` is read beside them.
"""

from __future__ import annotations

from benchmarks.citynav.analysis import stage_cost
from tests.citynav.synthetic_run import episode, finish_run, llm_call, write_json

GROUND_TOOLS = ("search_features", "get_feature_context", "done_querying")
STOP_TOOLS = ("search_features", "get_feature_context", "record_evidence")


def _u(prompt: int, completion: int) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion}


def test_spend_splits_by_stage(tmp_path, capsys):
    full = episode(tmp_path, "full", sr=1, usage={"requests": 7, "prompt_tokens": 2800,
                                                   "completion_tokens": 280})
    llm_call(full, "reasoner", schema="stage1_plan", usage=_u(100, 10), seconds=2.0)
    llm_call(full, "reasoner", tools=GROUND_TOOLS, usage=_u(200, 20), seconds=3.0)
    llm_call(full, "reasoner", tools=GROUND_TOOLS, usage=None)  # culled mid-call
    llm_call(full, "reasoner", schema="stage2_tour_plan", usage=_u(300, 30))
    llm_call(full, "reasoner", tools=STOP_TOOLS, usage=_u(400, 40))
    llm_call(full, "examiner", schema="examiner_verdict", usage=_u(500, 50))
    llm_call(full, "judge", schema="judge_decision", usage=_u(600, 60), seconds=10.0)
    llm_call(full, "compactor", usage=_u(700, 70))
    write_json(full / "compile" / "turn_0000" / "race.json", {
        "interpret": {"n_launch": 5, "harvested_indices": [0, 1, 2, 3, 4], "cancelled_indices": [],
                      "valid_durations_ms": [10.0, 11.0, 12.0, 13.0], "reason": "all_done"},
        # Slot 0 finished first with an invalid plan: harvested, but not kept.
        "ground_and_ask": {"n_launch": 5, "harvested_indices": [0, 1, 2, 3], "cancelled_indices": [4],
                           "valid_durations_ms": [50.0, 60.0, 70.0], "reason": "first_m"},
    })
    # Its row books one request more than its transcript records.
    short = episode(tmp_path, "short", sr=0, usage={"requests": 2, "prompt_tokens": 100,
                                                     "completion_tokens": 10})
    llm_call(short, "reasoner", schema="stage1_plan", usage=_u(100, 10), seconds=4.0)
    episode(tmp_path, "aborted", sr=0, commit_path="none", commit_fid=None, steps=0)
    finish_run(tmp_path)

    (r,) = stage_cost.read_roots([tmp_path])
    s = r["stages"]
    assert r["n"] == 3
    # Means over the three scored episodes.
    assert s["interpret"] == {"requests": 2 / 3, "prompt": 200 / 3, "completion": 20 / 3,
                              "call_s": 2.0, "unanswered": 0}
    assert s["ground"]["requests"] == 1 / 3 and s["ground"]["unanswered"] == 1
    assert s["ground"]["call_s"] == 1.0
    for stage, prompt in (("ask", 300), ("stop_round", 400), ("examiner", 500), ("judge", 600),
                          ("compaction", 700)):
        assert s[stage]["prompt"] == prompt / 3, stage
    assert s["other"]["requests"] == 0
    assert (r["no_transcript"], r["usage_mismatch"]) == (1, 1)
    assert r["races"]["ground_and_ask"] == {"races": 1, "launched": 5, "kept": 3, "cancelled": 1,
                                            "reasons": {"first_m": 1}}
    assert r["races"]["interpret"]["kept"] == 4

    assert stage_cost.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "judge" in out and "stop_round" in out
    assert "1 episodes whose transcript totals differ from their row's llm_usage" in out
    assert "ground_and_ask: 1 races, per race launched 5.0, kept 3.0, cancelled 1.0 (first_m=1)" in out


def test_a_baselines_calls_are_other(tmp_path):
    workdir = episode(tmp_path, "b", sr=0, usage={"requests": 1, "prompt_tokens": 50,
                                                   "completion_tokens": 5})
    llm_call(workdir, "reasoner", schema="visa_verify", usage=_u(50, 5))
    finish_run(tmp_path)
    (r,) = stage_cost.read_roots([tmp_path])
    assert r["stages"]["other"]["prompt"] == 50 and r["usage_mismatch"] == 0
