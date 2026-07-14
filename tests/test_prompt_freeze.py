#!/usr/bin/env python
"""Freeze the LLM-visible prompt bytes that the reported benchmark result depends on.

The benchmark number is a function of exactly what the language model reads: the
frozen module-level prompt constants (T1), the strings produced when the real
prompt builders render fixed synthetic inputs (T2), and a handful of inline
literals the tool layer keys on (SCAN). This test hashes those bytes and compares
them against ``tests/prompt_freeze_baseline.json``. If it fails, you changed what
the LLM sees, and the reported number no longer applies to the current code.

Runs under pytest and standalone::

    python -m pytest tests/test_prompt_freeze.py -q
    python tests/test_prompt_freeze.py                 # check against baseline
    python tests/test_prompt_freeze.py --write-baseline # regenerate baseline
"""

import hashlib
import importlib
import inspect
import json
import os
import sys

BASELINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt_freeze_baseline.json")

# Logical name -> import path. Module renames update ONLY this map.
MODULE_PATHS = {
    "stage_prompts": "worlds.search.reasoning.stage_prompts",
    "reasoner_agent": "worlds.search.reasoning.reasoner_agent",
    "examiner_agent": "worlds.search.reasoning.examiner_agent",
    "grader_agent": "worlds.search.reasoning.grader_agent",
    "judge": "worlds.search.reasoning.judge",
    "repair": "worlds.search.reasoning.repair",
    "compactor": "worlds.search.llm.compactor",
    "tools": "worlds.search.llm.tools",
    "sensor_spec": "worlds.perception.sensor_spec",
    "reasoner_loop": "worlds.search.reasoning.reasoner_loop",
}

# Inline literals (not module attributes) that must survive verbatim.
SOURCE_SCANS = {
    "judge:no_mllm_line": ("judge", "(no MLLM observations archived this tour)"),
    "tools:centroid_key": ("tools", '"centroid"'),
    "tools:world_xy_key": ("tools", '"world_xy"'),
    # Inline tool-result prose the model reads verbatim as tool output:
    # truncation-fallback hint, non-serialisable error hint, and the
    # get_feature_context bucket-cap recall hint.
    "tools:trunc_fallback_hint": (
        "tools",
        "Narrow the query so the result fits within the limit.",
    ),
    "tools:nonserialisable_hint": (
        "tools",
        "Tool returned a non-serialisable object; report to maintainers.",
    ),
    "tools:gfc_related_to_hint": ("tools", "Re-call with related_to="),
    "compactor:summary_prefix": ("compactor", "[Compaction summary]"),
    # The inline ``[Repair] `` label each agent prepends to the head of every
    # correction turn (``render_repair_message`` renders the body only; the
    # prefix is added separately by the agents). This is LLM-visible prose,
    # so pin the literal here the way ``compactor:summary_prefix`` pins its.
    "reasoner:repair_prefix": ("reasoner_agent", "[Repair] "),
    "grader:repair_prefix": ("grader_agent", "[Repair] "),
    # Mid-mission follow-on operator-intel turn built inline in reasoner_loop.py
    # on a live path (compiler forwards delta_intel here). Pin the static
    # header + body wording; the interpolated delta text is not pinned.
    "reasoner_loop:follow_on_intel_header": (
        "reasoner_loop",
        "FOLLOW-ON OPERATOR INTEL (new report, mid-mission):",
    ),
    "reasoner_loop:follow_on_intel_body": (
        "reasoner_loop",
        "This is an update to the same search, not a new mission. ",
    ),
}


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _canon(v):
    if isinstance(v, dict):
        return {str(k): _canon(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (set, frozenset)):
        return sorted(json.dumps(_canon(x), sort_keys=True) for x in v)
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if callable(v):
        return "<callable %s>" % getattr(v, "__qualname__", type(v).__name__)
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return "<%s.%s>" % (type(v).__module__, type(v).__qualname__)


def _const_hashes(logical, mod):
    """T1: every non-dunder str / container / number module attribute (canonical)."""
    import types

    out = {}
    for name, val in vars(mod).items():
        if name.startswith("__"):
            continue
        if isinstance(val, (types.ModuleType, type)) or callable(val):
            continue
        if isinstance(val, str):
            out["T1:%s:%s" % (logical, name)] = _sha(val.encode())
        elif isinstance(val, (dict, list, tuple, set, frozenset, int, float, bool)):
            try:
                blob = json.dumps(_canon(val), sort_keys=True)
            except Exception:
                continue
            out["T1:%s:%s" % (logical, name)] = _sha(blob.encode())
    return out


def _fixtures(mods):
    """T2: real prompt builders over fixed synthetic inputs (interpolation glue)."""
    hp = mods["stage_prompts"]
    ra = mods["reasoner_agent"]
    ss = mods["sensor_spec"]
    rp = mods["repair"]
    jd = mods["judge"]
    ex = mods["examiner_agent"]
    cp = mods["compactor"]
    fx = {}

    fx["intel_full"] = hp.build_intel_packet(
        "FIXTURE instruction: find the red car north of the plaza.",
        "FIXTURE tile summary: 100x100 grid, 3 categories.",
        evidence_brief="- [text:fixture 0s ago] fixture evidence line",
        prior_bindings_block="FIXTURE prior bindings block",
    )
    fx["intel_min"] = hp.build_intel_packet("FIXTURE instruction.", "FIXTURE tile.")
    fx["tools_packet"] = hp.build_tools_packet()
    fx["receipt_full"] = hp.build_receipt_packet(
        expected_anchors=["the plaza", "red car"],
        grounded_feature_ids=["fid_001", "fid_002"],
    )
    fx["receipt_empty"] = hp.build_receipt_packet(
        expected_anchors=[], grounded_feature_ids=[]
    )
    fx["tour_plan_union"] = hp.build_tour_plan_packet(
        expected_anchors=["the plaza"],
        grounded_feature_ids=["fid_001"],
        sam_concept_union=["red car", "tree", "building"],
    )
    fx["tour_plan_no_union"] = hp.build_tour_plan_packet(
        expected_anchors=[], grounded_feature_ids=[], sam_concept_union=None
    )
    fx["stop_decision_min"] = hp.build_stop_decision_packet(
        stop_id="s0",
        pose_xy=(100.0, 200.0),
        alt_m=120.0,
        heading_deg=0.0,
        step_idx=1,
        observations_with_verdicts=[],
    )
    # Populated companion so all three sub-renderers hit their non-empty
    # branch: the observation-verdict block, the question-forest walk, and
    # the judge extension-request block (their static prose is otherwise
    # unpinned, since the empty fixture takes every empty branch).
    fx["stop_decision_full"] = hp.build_stop_decision_packet(
        stop_id="s0",
        pose_xy=(100.0, 200.0),
        alt_m=120.0,
        heading_deg=0.0,
        step_idx=1,
        observations_with_verdicts=[
            {
                "observation": {
                    "target_fid": "fid_001",
                    "view_intent": "confirm",
                    "view_face": "any",
                    "question_ids": ["q0"],
                },
                "verdict": {
                    "predicates_passed": ["is red"],
                    "predicates_failed": [],
                    "predicates_unknown": [],
                    "confidence": 0.9,
                    "reasoning": "FIXTURE reasoning",
                },
            }
        ],
        questions=[{"id": "q0", "kind": "leaf", "text": "FIXTURE leaf"}],
        candidate_fids=["fid_001"],
        atomic_rollup_by_fid={
            "fid_001": {"q0": [{"prose_answer": "FIXTURE answer", "stop_id": "s0"}]}
        },
        prior_extension_request={
            "round": 1,
            "reason": "FIXTURE reason",
            "viewpoints_to_revisit": [
                {
                    "target_fid": "fid_001",
                    "view_intent": "confirm",
                    "view_face": "north",
                    "rationale": "FIXTURE rationale",
                }
            ],
        },
    )

    gimbal = ss.resolve_sensor("gimbal_1008_90")
    fx["sensor_gimbal_desc"] = gimbal.description

    # Repair templates: render each registered template over one fixed
    # synthetic finding so the repair body bytes are pinned. Iterating
    # the module's own registry means a new template is auto-covered. The
    # inline ``[Repair] `` prefix the agents prepend to the body is pinned
    # separately via the ``*:repair_prefix`` SOURCE_SCANS entries.
    for tname in sorted(rp._REPAIR_TEMPLATES):
        fx_finding = rp.RepairFinding(
            kind="fixture_kind",
            offender_id="fid_007",
            offender_value="detected_9",
            explanation="FIXTURE explanation line",
            context={
                "grounded": ["fid_001", "fid_002"],
                "suggested_action_if_any": "call done_querying",
                "suggested_next_action": "emit submit_tour_plan",
                "grounded_hint": "FIXTURE grounded hint",
            },
        )
        policy = rp.RepairPolicy(site="fixture", max_attempts=1, template=tname)
        fx["repair_%s" % tname] = rp.render_repair_message(
            policy=policy, findings=[fx_finding]
        )

    # Judge user message: fixed blocks with one alive hypothesis carrying
    # a ranked candidate + verdicts, empty MLLM archive. Both the
    # extension-allowed and cap-reached branches are pinned.
    judge_blocks = jd.JudgeBlocks(
        operator_intel="FIXTURE operator intel: red car north of the plaza.",
        parser_decomposition="red car; near the plaza",
        alive_reasoner_candidates={
            0: [
                {
                    "target_fid": "fid_001",
                    "rank": 0,
                    "prose_belief": "FIXTURE best candidate belief",
                    "question_verdicts": [
                        {
                            "question_id": "q0",
                            "verdict": "pass",
                            "evidence": "FIXTURE evidence",
                        }
                    ],
                }
            ]
        },
        mllm_leaf_observations=[],
        neighbours_block="FIXTURE neighbours block",
    )
    fx["judge_user_full"] = jd.build_judge_user_message(
        judge_blocks, allow_extension=True, extensions_so_far=0, max_extensions=2
    )
    fx["judge_user_forced"] = jd.build_judge_user_message(
        judge_blocks, allow_extension=False, extensions_so_far=2, max_extensions=2
    )

    # Examiner user messages: bundle render + verdict-commit packet, plus
    # the empty-predicate ``(none)`` branch of the commit packet.
    ex_bundle = ex.ExaminerBundle(
        operator_intel="FIXTURE operator intel: red car north of the plaza.",
        parser_decomposition="red car; near the plaza",
        candidate_fid="fid_001",
        candidate_anchor_summary="FIXTURE anchor summary",
        candidate_attributes_so_far={"color": {"red": 3, "blue": 1}},
        required_predicates=["is red", "north of plaza"],
        expected_predicates=["near a tree"],
        cache_view="  (no prior stops)",
        frame_idx=1,
        stop_id="s0",
    )
    fx["examiner_bundle"] = ex._render_bundle_user_message(ex_bundle)
    # ExaminerMemory.cache_view render: the memory snapshot spliced verbatim
    # into the examiner LLM user message (via ExaminerBundle.cache_view). Pin
    # both branches with the real renderer: an empty memory (the
    # ``(no prior stops on this tour)`` literal) and a populated memory folding
    # one verdict (the ordered per-candidate ``passed=/failed=/unknown=/
    # last_confidence=`` line, with the ``(current)`` tag on the lead fid).
    _ex_memory = ex.ExaminerMemory()
    fx["examiner_cache_view_empty"] = _ex_memory.cache_view()
    _ex_memory.update_from_verdict(
        ex.ExaminerVerdict(
            candidate_fid="fid_001",
            predicates_passed=["is red"],
            predicates_failed=["north of plaza"],
            predicates_unknown=["near a tree"],
            confidence=0.82,
        ),
        required_predicates=["is red", "north of plaza"],
        step_idx=0,
    )
    fx["examiner_cache_view_populated"] = _ex_memory.cache_view(
        candidate_fid="fid_001"
    )
    fx["examiner_verdict_commit"] = ex._build_verdict_commit_packet(
        candidate_fid="fid_001", required_predicates=["is red", "north of plaza"]
    )
    fx["examiner_verdict_commit_empty"] = ex._build_verdict_commit_packet(
        candidate_fid="fid_001", required_predicates=[]
    )
    # VL crop-label prefix: LLM-visible prose sent to the multimodal Examiner.
    # Cover the populated branch and the empty-list branch.
    fx["examiner_vl_crop_prefix"] = ex._render_vl_crop_prefix(
        [("gray roof", b""), ("red car", b"")]
    )
    fx["examiner_vl_crop_prefix_empty"] = ex._render_vl_crop_prefix([])

    # Compactor summarizer user turn: the plain-text excerpt the summarizer
    # reads. Cover all three render branches — a plain user message, an
    # assistant-with-tool_calls message, and a tool result message.
    fx["compact_user"] = cp._render_compact_user(
        [
            {"role": "user", "content": "FIXTURE user turn"},
            {
                "role": "assistant",
                "content": "FIXTURE assistant",
                "tool_calls": [
                    {
                        "id": "c0",
                        "function": {
                            "name": "search_features",
                            "arguments": '{"q": "red car"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "name": "search_features",
                "tool_call_id": "c0",
                "content": "FIXTURE tool result",
            },
        ]
    )

    r_bare = ra.Reasoner(vllm_url="http://fixture:8001/v1", model="fixture-model")
    fx["reasoner_system_bare"] = r_bare.messages[0]["content"]
    r_sensor = ra.Reasoner(
        vllm_url="http://fixture:8001/v1",
        model="fixture-model",
        sensor_description=gimbal.description,
    )
    fx["reasoner_system_gimbal"] = r_sensor.messages[0]["content"]

    return {"T2:%s" % k: _sha(v.encode()) for k, v in fx.items()}


def collect():
    """Build the full hash dict: T1 constants + T2 fixtures + SCAN literals."""
    mods = {k: importlib.import_module(p) for k, p in MODULE_PATHS.items()}
    hashes = {}
    for logical, mod in mods.items():
        hashes.update(_const_hashes(logical, mod))
    hashes.update(_fixtures(mods))
    for key, (logical, needle) in SOURCE_SCANS.items():
        src = inspect.getsource(mods[logical])
        lines = [ln for ln in src.splitlines() if needle in ln]
        if not lines:
            hashes["SCAN:%s" % key] = "MISSING"
        else:
            hashes["SCAN:%s" % key] = _sha("\n".join(lines).encode())
    return hashes


def _load_baseline():
    with open(BASELINE_PATH) as f:
        return json.load(f)


def _diff(base, current):
    drift = []
    for k in sorted(set(base) | set(current)):
        old, new = base.get(k), current.get(k)
        if old != new:
            tag = "REMOVED" if new is None else ("ADDED" if old is None else "CHANGED")
            drift.append("%s: %s" % (tag, k))
    drift += ["MISSING LITERAL: %s" % k for k, v in current.items() if v == "MISSING"]
    return drift


def test_prompt_bytes_are_frozen():
    """The LLM-visible prompt bytes must match the committed baseline."""
    base = _load_baseline()
    current = collect()
    drift = _diff(base, current)
    assert not drift, "prompt bytes drifted (%d):\n  %s" % (len(drift), "\n  ".join(drift))


def _write_baseline():
    hashes = collect()
    with open(BASELINE_PATH, "w") as f:
        json.dump(hashes, f, indent=1, sort_keys=True)
        f.write("\n")
    print("baseline: %d hashes -> %s" % (len(hashes), BASELINE_PATH))
    return 0


def _check():
    drift = _diff(_load_baseline(), collect())
    if drift:
        print("PROMPT FREEZE FAILED (%d drifts):" % len(drift))
        for d in drift:
            print("  " + d)
        return 1
    print("prompt freeze OK (%d hashes)" % len(_load_baseline()))
    return 0


def main(argv):
    if "--write-baseline" in argv:
        return _write_baseline()
    return _check()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
