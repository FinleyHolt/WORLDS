"""The Judge's prompt is bounded against the window discovery measured.

Every test that reaches the Judge through an episode stubs ``run_judge``, so
this drives the real bounding step: it must resolve the served window and
trim the bulkiest block until the prompt fits.
"""

from __future__ import annotations

import worlds.llm.endpoint_spec as endpoint_spec
from worlds.search.llm import compactor
from worlds.search.reasoning import judge
from worlds.search.reasoning.judge import JudgeBlocks


def _spec(window: int) -> endpoint_spec.EndpointSpec:
    return endpoint_spec.EndpointSpec(
        base_url="http://127.0.0.1:1/v1", model_id="inkling-small", max_model_len=window,
        tokenizer_name="thinkingmachines/Inkling-Small-NVFP4", output_reserve=40_000,
    )


def _blocks(neighbours: str) -> JudgeBlocks:
    return JudgeBlocks(operator_intel="x", parser_decomposition="", alive_reasoner_candidates={},
                       neighbours_block=neighbours)


def test_a_prompt_inside_the_window_passes_through(monkeypatch):
    monkeypatch.setattr(endpoint_spec, "_SPEC", _spec(262_144))
    monkeypatch.setattr(compactor, "_estimate_input_tokens", lambda messages, model: 1_000)
    blocks = _blocks("n" * 100)
    out = judge._bound_blocks_for_budget(blocks, model="inkling-small", allow_extension=False,
                                         extensions_so_far=0, max_extensions=2)
    assert out is blocks


def test_a_prompt_past_the_window_is_trimmed_to_fit(monkeypatch):
    window = 262_144
    cap = window - judge._JUDGE_OUTPUT_RESERVE - judge._JUDGE_PROMPT_MARGIN
    monkeypatch.setattr(endpoint_spec, "_SPEC", _spec(window))
    # one token per character of the user message: the 400k-char neighbours block alone overflows
    monkeypatch.setattr(compactor, "_estimate_input_tokens",
                        lambda messages, model: len(messages[-1]["content"]))
    out = judge._bound_blocks_for_budget(_blocks("n" * 400_000), model="inkling-small",
                                         allow_extension=False, extensions_so_far=0, max_extensions=2)
    rendered = judge.build_judge_user_message(out, allow_extension=False, extensions_so_far=0,
                                              max_extensions=2)
    assert len(rendered) <= cap
