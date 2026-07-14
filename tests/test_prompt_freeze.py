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
}

# Inline literals (not module attributes) that must survive verbatim.
SOURCE_SCANS = {
    "judge:no_mllm_line": ("judge", "(no MLLM observations archived this tour)"),
    "tools:centroid_key": ("tools", '"centroid"'),
    "tools:world_xy_key": ("tools", '"world_xy"'),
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

    gimbal = ss.resolve_sensor("gimbal_1008_90")
    fx["sensor_gimbal_desc"] = gimbal.description
    try:
        fx["sensor_d455_desc"] = ss.resolve_sensor("quadcopter_d455").description
    except Exception:
        pass  # registry entry may be absent in bare-bones builds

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
