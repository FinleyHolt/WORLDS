"""The no-examiner arm removes exactly the Examiner call.

``examiner_enabled: false`` reaches the loop as ``SEARCH_EXAMINER=0``; at a
stop the loop then pairs every observation with an empty verdict without
calling the Examiner, the stop packet lists the observations under a header
that says no examiner ran (no verdict lines), and the Judge's verdict block
says the same. With the flag on, the packet and the call are the headline's.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from benchmarks.citynav.run.config import _SCALAR_YAML_TO_ENV, _fmt_env
from worlds.search.reasoning.judge import JudgeBlocks, build_judge_user_message
from worlds.search.reasoning.stage_prompts import build_stop_decision_packet
from worlds.search.search_loop import SearchLoop, SearchLoopConfig

OBS = [{"target_fid": "building_1", "question_ids": ["h0.q1"]}]


@pytest.fixture
def _loop(bare_search_loop):
    """A loop whose Examiner and sweep only record that they ran."""

    def make(examiner_enabled: bool, verdicts: list[dict]) -> tuple[SearchLoop, list[str]]:
        calls: list[str] = []
        loop = bare_search_loop(
            state=SimpleNamespace(cross_pollinate_records=[]),
            _cfg=SimpleNamespace(examiner_enabled=examiner_enabled),
            verify_arrival=lambda **kw: (calls.append("examiner"), verdicts)[1],
            _run_cross_pollination_sweep=lambda **kw: calls.append("sweep") or 0,
            _tool_ctx_for_examiner=lambda: None,
        )
        return loop, calls

    return make


def _prep(loop: SearchLoop):
    return loop.advance_at_stop_prep(
        stop_id="stop_000", pose_xy=(0.0, 0.0), alt_m=120.0, heading_deg=0.0,
        observations=OBS, step_idx=1, frame_idx=1,
    )


def test_the_flag_reaches_the_loop_from_the_yaml(monkeypatch):
    assert _SCALAR_YAML_TO_ENV["examiner_enabled"] == "SEARCH_EXAMINER"
    monkeypatch.setenv("SEARCH_EXAMINER", _fmt_env(False))
    assert SearchLoopConfig.from_env().examiner_enabled is False
    monkeypatch.setenv("SEARCH_EXAMINER", _fmt_env(True))
    assert SearchLoopConfig.from_env().examiner_enabled is True


def test_off_skips_the_examiner_and_keeps_the_sweep(_loop):
    loop, calls = _loop(False, [{"predicates_passed": ["p"]}])
    prep = _prep(loop)
    assert calls == ["sweep"]
    assert prep.observations_with_verdicts == [{"observation": OBS[0], "verdict": {}}]


def test_on_is_the_headline_call(_loop):
    loop, calls = _loop(True, [{"predicates_passed": ["p"]}])
    prep = _prep(loop)
    assert calls == ["examiner", "sweep"]
    assert prep.observations_with_verdicts[0]["verdict"] == {"predicates_passed": ["p"]}


def test_the_packet_lists_observations_without_verdicts():
    entry = {"observation": {"target_fid": "building_1", "resolved_leaves": [{"id": "h0.q1", "text": "is the roof red?"}]},
             "verdict": {}}
    kw = dict(stop_id="s", pose_xy=(0.0, 0.0), alt_m=120.0, heading_deg=0.0, step_idx=1,
              observations_with_verdicts=[entry])
    off = build_stop_decision_packet(examiner_enabled=False, **kw)
    assert "listed without verdicts: no examiner runs in this" in off
    assert "Your observations at this stop (no examiner in this arm)" in off
    assert "is the roof red?" in off
    assert "predicates_" not in off and "Examiner results" not in off
    on = build_stop_decision_packet(**kw)
    assert "Examiner verdicts on the leaf questions" in on
    assert "Examiner results on your observations" in on
    assert "predicates_passed: []" in on


def test_the_judge_block_says_no_examiner_ran():
    kw = dict(operator_intel="x", parser_decomposition="", alive_reasoner_candidates={}, neighbours_block="")
    off = build_judge_user_message(JudgeBlocks(examiner_enabled=False, **kw), allow_extension=False,
                                   extensions_so_far=0, max_extensions=0)
    assert "this arm runs no runtime examiner" in off
    on = build_judge_user_message(JudgeBlocks(**kw), allow_extension=False, extensions_so_far=0, max_extensions=0)
    assert "no runtime examiner verdicts archived this tour" in on
