from __future__ import annotations

import json

import pytest

from worlds.llm.sampling import thinking_sampling_kwargs


@pytest.fixture(autouse=True)
def _no_ambient_sampling_env(monkeypatch) -> None:
    """The envelope pins below measure the CODE, not the shell.

    All three of these are arm-file exports, and a shell that sourced an
    arm and then ran pytest fails the exact-equality pins with a diff that
    names the arm's own value — which reads as a broken envelope rather
    than a polluted environment. Each test that wants one sets it back.
    """
    for name in (
        "SEARCH_SAMPLING_TEMPERATURE",
        "SEARCH_SAMPLING_PRESENCE_PENALTY",
        "SEARCH_SAMPLING_REASONING_EFFORT",
    ):
        monkeypatch.delenv(name, raising=False)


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
    assert thinking_sampling_kwargs(temperature=0.6, model_id="inkling-small") == {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 64,
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "0.99",
    }


def test_sampling_env_overrides_swap_only_their_field(monkeypatch, _arm_effort) -> None:
    # Envelope-sweep instrumentation: each override replaces exactly its
    # field — including to 0.0, the greedy end of the sweep — and leaves
    # the rest of the envelope (and thinking mode) untouched.
    monkeypatch.setenv("SEARCH_SAMPLING_TEMPERATURE", "0.0")
    monkeypatch.setenv("SEARCH_SAMPLING_PRESENCE_PENALTY", "0")
    kwargs = thinking_sampling_kwargs(temperature=1.0)
    assert kwargs["temperature"] == 0.0
    assert kwargs["presence_penalty"] == 0.0
    assert kwargs["top_p"] == 0.95
    assert kwargs["top_k"] == 64
    assert kwargs["chat_template_kwargs"] == {"enable_thinking": True}


def test_an_unknown_alias_draws_the_inkling_envelope(_arm_effort) -> None:
    # The Inkling card is the fallback: an alias the cards do not name, and
    # a process with no spec installed, sample exactly as the paper's model.
    inkling = thinking_sampling_kwargs(temperature=1.0, model_id="inkling-small")
    assert thinking_sampling_kwargs(temperature=1.0, model_id="some-other-model") == inkling
    assert thinking_sampling_kwargs(temperature=1.0) == inkling


def test_reasoning_effort_rides_as_a_string_when_the_arm_names_one(
    monkeypatch,
) -> None:
    # The arm names its effort and the request carries it, verbatim and at
    # the top level. The WIRE TYPE is the point: a serve that takes the
    # field refuses a JSON float for it (``invalid type: floating point
    # 0.99, expected a string``), so the assertion is on the serialized
    # bytes — a str that json.dumps quotes — not merely on the dict value.
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    kwargs = thinking_sampling_kwargs(temperature=1.0, model_id="inkling-small")
    assert kwargs["reasoning_effort"] == "0.99"
    assert isinstance(kwargs["reasoning_effort"], str)
    assert '"reasoning_effort": "0.99"' in json.dumps(kwargs)
    # It rides alongside the card envelope, replacing none of it.
    assert kwargs["top_p"] == 0.95
    assert kwargs["top_k"] == 64
    assert kwargs["chat_template_kwargs"] == {"enable_thinking": True}


def test_reasoning_effort_is_never_parsed_into_a_number(monkeypatch) -> None:
    # Every rung stays the string the arm wrote: a named level is not
    # mapped to its float, and a numeric one is not parsed and re-emitted.
    # Either translation would send the type the serve rejects.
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
