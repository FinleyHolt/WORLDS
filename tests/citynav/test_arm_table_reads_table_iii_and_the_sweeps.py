"""arm_table prints Table III's statistics per arm and Fig. 3d's best-SR-within-budget line.

Each arm's identity (policy, launched/retained Reasoners, reasoning effort) is
read off its run manifest. Tokens are per-episode means and requests the
per-episode median over every scored episode, worker hours the sum of wall
clocks, and every column is over the restricted episodes when the full run is
read on an arm's episodes.
"""

from __future__ import annotations

import re

import pytest

from benchmarks.citynav.analysis import arm_table
from tests.citynav.synthetic_run import episode, finish_run, manifest


def _usage(prompt: int, completion: int, requests: int) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion, "requests": requests}


def test_table_iii_columns_over_the_arms_episodes(tmp_path, capsys):
    full, k1 = tmp_path / "full", tmp_path / "k1"
    # Three shared episodes and one only the full run flew.
    for eid, sr, prompt, req in (("a", 1, 1_000_000, 100), ("b", 1, 2_000_000, 110), ("c", 0, 6_000_000, 130)):
        episode(full, eid, sr=sr, usage=_usage(prompt, prompt // 10, req), wall_s=3600.0)
    episode(full, "outside", sr=1, usage=_usage(9_000_000, 900_000, 999), wall_s=36_000.0)
    episode(k1, "a", sr=1, usage=_usage(500_000, 40_000, 40), wall_s=1800.0)
    episode(k1, "b", sr=0, usage=_usage(700_000, 60_000, 50), wall_s=1800.0)
    # A K=1 no-commit abort: its Reasoners spent tokens before no plan was
    # valid, and the row carries them like any other.
    episode(k1, "c", sr=0, commit_path="none", commit_fid=None, steps=0,
            usage=_usage(300_000, 20_000, 30), wall_s=1800.0)
    finish_run(full, manifest(selection={"sample_offset": 0, "limit": 0}))
    finish_run(k1, manifest(search_env_flags={"SEARCH_LAUNCH_L": "1", "SEARCH_KEEP_M": "1"}))

    assert arm_table.main([str(full), str(k1), "--episodes-of", str(k1)]) == 0
    out = capsys.readouterr().out
    rows = arm_table.table([full, k1], arm_table._rows.episodes_of(k1))
    control, one = rows
    assert (control["n"], control["SR_pct"], control["K"]) == (3, 66.7, "5/3")
    assert control["input_k"] == 3000.0  # (1M + 2M + 6M) / 3, the outside episode left out
    assert control["requests"] == 110  # the median, not the mean of 113.3
    assert control["worker_h"] == 3
    assert (one["n"], one["K"], one["no_commit"]) == (3, "1/1", 1)
    # (500k + 700k + 300k) / 3 with the abort in the denominator; the median of 40, 50, 30.
    assert one["input_k"] == 500.0 and one["requests"] == 40.0 and one["worker_h"] == 2
    assert "over the 3 episodes" in out
    control_line = next(line for line in out.splitlines() if line.startswith("full "))
    assert "0.533" in control_line.split()  # SPL to run_report's three decimals


def test_the_frontier_carries_the_best_sr_at_or_below_each_spend(tmp_path, capsys):
    roots = []
    # (name, effort, generated tokens per episode, SR over two episodes)
    for name, effort, gen, srs in (("e099", "0.99", 130_000, (1, 0)), ("e09", "0.9", 38_000, (1, 0)),
                                   ("e00", "0.0", 24_000, (1, 1)), ("e05", "0.5", 11_000, (0, 0))):
        root = tmp_path / name
        for i, sr in enumerate(srs):
            episode(root, f"ep{i}", sr=sr, usage=_usage(10 * gen, gen, 50))
        roots.append(finish_run(root, manifest(method={"reasoning_effort": effort})))
    line = arm_table.frontier(arm_table.table(roots))["worlds"]
    assert [(p["label"], p["generated_k"], p["SR_pct"], p["best_SR_pct"]) for p in line] == [
        ("e05", 11.0, 0.0, 0.0),
        ("e00", 24.0, 100.0, 100.0),
        ("e09", 38.0, 50.0, 100.0),
        ("e099", 130.0, 50.0, 100.0),
    ]
    assert arm_table.main([*map(str, roots), "--frontier"]) == 0
    assert "frontier, worlds: best SR within a per-episode generated-token budget" in capsys.readouterr().out


def test_rungs_that_tie_on_spend_share_their_best_sr():
    rows = [{"policy": "worlds", "label": label, "effort": "0.5", "generated_k": 11.3, "SR_pct": sr}
            for label, sr in (("a_low", 40.0), ("b_med", 45.0))]
    line = arm_table.frontier(rows)["worlds"]
    assert [p["best_SR_pct"] for p in line] == [45.0, 45.0]


def test_a_path_that_is_not_a_run_root_refuses(tmp_path):
    episode(tmp_path / "visa", "e0", sr=1)
    finish_run(tmp_path / "visa", manifest(method={"policy": "visa"}))
    # An unmatched shell glob reaches the reader as its own literal text.
    for missing in (tmp_path / "effort" / "visa_*", tmp_path):
        with pytest.raises(SystemExit, match=re.escape(f"{missing}: not a run root")):
            arm_table.main([str(tmp_path / "visa"), str(missing)])


def test_k_is_a_worlds_arms_alone(tmp_path):
    # A baseline's config inherits the Reasoner flags it never reads.
    flags = {"SEARCH_LAUNCH_L": "5", "SEARCH_KEEP_M": "3"}
    for policy in ("worlds", "visa", "geonav"):
        episode(tmp_path / policy, "e0", sr=1)
        finish_run(tmp_path / policy, manifest(method={"policy": policy}, search_env_flags=flags))
    rows = arm_table.table([tmp_path / p for p in ("worlds", "visa", "geonav")])
    assert [r["K"] for r in rows] == ["5/3", None, None]
