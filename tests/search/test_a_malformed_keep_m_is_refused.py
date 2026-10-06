"""A malformed M is refused, not read as "keep every Reasoner".

``SEARCH_KEEP_M`` is the paper's M, the plans the Ground-and-Ask race keeps.
A value that is not an integer raises when the compiler is built, naming
the value, instead of quietly turning the keep-first-M race off.
"""

from __future__ import annotations

import pytest

from worlds.search.reasoning.compiler import WorldsCompiler


@pytest.mark.parametrize("raw", ["three", "3.5", " "])
def test_a_keep_m_that_is_not_an_integer_raises(monkeypatch, raw):
    monkeypatch.setenv("SEARCH_KEEP_M", raw)
    with pytest.raises(ValueError, match="SEARCH_KEEP_M"):
        WorldsCompiler(model="m", vllm_url="http://serve.invalid", api_key="k")


def test_an_integer_keep_m_is_m(monkeypatch):
    monkeypatch.setenv("SEARCH_KEEP_M", "3")
    assert WorldsCompiler(model="m", vllm_url="http://serve.invalid", api_key="k").keep_m == 3
