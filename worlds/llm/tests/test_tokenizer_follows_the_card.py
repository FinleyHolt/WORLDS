"""The paper's served alias draws Inkling's tokenizer repo, and the env
override wins over it."""

from worlds.llm.tokenizer import _hf_tokenizer_name


def test_the_papers_alias_resolves_through_its_card(monkeypatch):
    monkeypatch.delenv("SEARCH_COMPACT_TOKENIZER_NAME", raising=False)
    assert _hf_tokenizer_name("inkling-small") == "thinkingmachines/Inkling-Small-NVFP4"
    monkeypatch.setenv("SEARCH_COMPACT_TOKENIZER_NAME", "/models/local")
    assert _hf_tokenizer_name("inkling-small") == "/models/local"
