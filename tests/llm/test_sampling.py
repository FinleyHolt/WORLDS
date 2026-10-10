from __future__ import annotations

import dataclasses
import json

import pytest

from worlds.llm import endpoint_spec
from worlds.llm.model_card import GEMMA4_26B_A4B, QWEN38_FLASH_NEXT
from worlds.llm.sampling import thinking_sampling_kwargs

# Every call samples under the served model's card: Inkling's, unless a test
# installs another.
pytestmark = pytest.mark.usefixtures("served_spec")


@pytest.fixture(autouse=True)
def _no_ambient_sampling_env(monkeypatch) -> None:
    """The envelope pins below measure the CODE, not the shell.

    The effort is an arm-file export, and a shell that sourced an arm and
    then ran pytest fails the exact-equality pins with a diff that names the
    arm's own value — which reads as a broken envelope rather than a
    polluted environment. Each test that wants one sets it back.
    """
    monkeypatch.delenv("SEARCH_SAMPLING_REASONING_EFFORT", raising=False)


@pytest.fixture
def _arm_effort(monkeypatch) -> None:
    """The effort a loaded run config exports."""
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")


def test_thinking_sampling_kwargs_are_flat_top_level_keys(_arm_effort) -> None:
    # The one deployed envelope, pinned exactly — a key added or removed
    # here changes every reasoner call. A nested envelope (extra_body)
    # is dropped wholesale by hosted OpenAI-compatible endpoints; flat
    # top-level keys are the contract. Inkling's card declares no penalty
    # term, so the request carries no presence_penalty key at all.
    assert thinking_sampling_kwargs(temperature=0.6) == {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 64,
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "0.99",
    }


def test_reasoning_effort_rides_as_a_string_when_the_arm_names_one(
    monkeypatch,
) -> None:
    # The arm names its effort and the request carries it, verbatim and at
    # the top level: the run sends the arm's string as written, so the
    # assertion is on the serialized bytes (a str that json.dumps quotes),
    # not merely on the dict value.
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    kwargs = thinking_sampling_kwargs(temperature=1.0)
    assert kwargs["reasoning_effort"] == "0.99"
    assert isinstance(kwargs["reasoning_effort"], str)
    assert '"reasoning_effort": "0.99"' in json.dumps(kwargs)
    # It rides alongside the card envelope, replacing none of it.
    assert kwargs["top_p"] == 0.95
    assert kwargs["top_k"] == 64
    assert kwargs["chat_template_kwargs"] == {"enable_thinking": True}


def test_reasoning_effort_is_never_parsed_into_a_number(monkeypatch) -> None:
    # Every rung stays the string the arm wrote: a named level is not
    # mapped to its float, and a numeric one is not parsed and re-emitted:
    # the run sends the arm's string as written.
    for named in ("high", "max", "none"):
        monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", named)
        assert thinking_sampling_kwargs(temperature=1.0)["reasoning_effort"] == named
    for numeric in ("0.99", "0.0", "0.7"):
        monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", numeric)
        got = thinking_sampling_kwargs(temperature=1.0)["reasoning_effort"]
        assert got == numeric and not isinstance(got, float)


def test_an_unset_reasoning_effort_refuses_the_call(monkeypatch) -> None:
    # Unset, the request would omit the field and ride the served chat
    # template's own default (Inkling's: 0.9), an effort no arm asked for
    # and no manifest records. A default invented here would be the same
    # silent arm, so the call is refused instead.
    monkeypatch.delenv("SEARCH_SAMPLING_REASONING_EFFORT", raising=False)
    with pytest.raises(RuntimeError, match="reasoning_effort"):
        thinking_sampling_kwargs(temperature=1.0)
    # An empty export reads as unset, not as an empty-string effort.
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "")
    with pytest.raises(RuntimeError, match="reasoning_effort"):
        thinking_sampling_kwargs(temperature=1.0)
    # A call's own rung needs no arm effort: the reshape call sends "none".
    assert thinking_sampling_kwargs(temperature=1.0, reasoning_effort="none")["reasoning_effort"] == "none"


def test_inklings_fields_keep_their_order() -> None:
    # The JSON body follows the dict's order, so the order is part of the
    # served bytes the Inkling card must leave unmoved.
    on = thinking_sampling_kwargs(temperature=1.0, reasoning_effort="0.99")
    off = thinking_sampling_kwargs(temperature=1.0, reasoning_effort="none")
    order = ["temperature", "top_p", "top_k", "chat_template_kwargs", "reasoning_effort"]
    assert list(on) == order and list(off) == order
    assert off["chat_template_kwargs"] == {"enable_thinking": True}
    assert off["reasoning_effort"] == "none"


@pytest.fixture
def _qwen_served(monkeypatch, served_spec) -> None:
    """A spec whose served model is Qwen3.8-Flash-Next."""
    monkeypatch.setattr(endpoint_spec, "_SPEC",
                        dataclasses.replace(served_spec, model_id="qwen38-flash-next-nvfp4"))


@pytest.mark.parametrize("effort", ["xhigh", "medium", "low"])
def test_qwen_thinking_calls_sample_under_its_published_envelope(_qwen_served, monkeypatch, effort) -> None:
    # generation_config.json of RadixArk/Qwen3.8-Flash-Next-NVFP4: top_p
    # 0.95, top_k 20, and no other term.
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", effort)
    assert thinking_sampling_kwargs(temperature=1.0) == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": effort,
    }


def test_qwen_thinking_off_is_its_template_switch_alone(_qwen_served) -> None:
    # Its template raises on effort none with thinking on, and reads no
    # effort with thinking off.
    off = thinking_sampling_kwargs(temperature=1.0, reasoning_effort="none")
    assert off == {"temperature": 1.0, "top_p": 0.95, "top_k": 20,
                   "chat_template_kwargs": {"enable_thinking": False}}
    off["chat_template_kwargs"]["enable_thinking"] = True  # a caller's edit stays its own
    assert QWEN38_FLASH_NEXT.thinking_off == {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.mark.parametrize("effort", ["0.99", "0.5", "high", "max", "minimal"])
def test_an_effort_qwen_does_not_take_is_refused(_qwen_served, monkeypatch, effort) -> None:
    # Its template raises on any effort but xhigh, medium and low, so an
    # Inkling rung is refused here rather than sent.
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", effort)
    with pytest.raises(ValueError, match=f"reasoning_effort={effort} is not one"):
        thinking_sampling_kwargs(temperature=1.0)


@pytest.fixture
def _gemma_served(monkeypatch, served_spec) -> None:
    """A spec whose served model is Gemma 4 26B-A4B (NVFP4)."""
    monkeypatch.setattr(endpoint_spec, "_SPEC",
                        dataclasses.replace(served_spec, model_id="gemma4-26b-a4b-nvfp4"))


def test_gemma_thinking_calls_sample_under_its_card(_gemma_served, monkeypatch) -> None:
    # generation_config.json of nvidia/Gemma-4-26B-A4B-NVFP4: top_p 0.95,
    # top_k 64; presence_penalty 1.0 off the train_seen loop measurement.
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "high")
    on = thinking_sampling_kwargs(temperature=1.0)
    assert on == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "presence_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "high",
    }
    assert json.dumps(on["presence_penalty"]) == "1.0"


def test_gemma_thinking_off_is_its_template_switch_alone(_gemma_served) -> None:
    # Its template reads enable_thinking and no effort.
    off = thinking_sampling_kwargs(temperature=1.0, reasoning_effort="none")
    assert off == {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "presence_penalty": 1.0,
                   "chat_template_kwargs": {"enable_thinking": False}}
    off["chat_template_kwargs"]["enable_thinking"] = True  # a caller's edit stays its own
    assert GEMMA4_26B_A4B.thinking_off == {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.mark.parametrize("effort", ["0.99", "0.5", "low", "medium", "xhigh", "max", "minimal"])
def test_an_effort_gemma_does_not_take_is_refused(_gemma_served, monkeypatch, effort) -> None:
    # Its template has no graded effort, so the card takes one thinking-on
    # value and refuses every other rather than send it.
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", effort)
    with pytest.raises(ValueError, match=f"reasoning_effort={effort} is not one"):
        thinking_sampling_kwargs(temperature=1.0)
