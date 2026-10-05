"""A served alias draws its tokenizer from its model card; discovery aborts
the run when the served model's tokenizer cannot be named."""

from worlds.llm.tokenizer import _hf_tokenizer_name


def test_the_papers_alias_resolves_through_its_card(monkeypatch):
    monkeypatch.delenv("SEARCH_COMPACT_TOKENIZER_NAME", raising=False)
    assert _hf_tokenizer_name("inkling-small") == "thinkingmachines/Inkling-Small-NVFP4"
    assert _hf_tokenizer_name("qwen/qwen3.6-35b-a3b") == "Qwen/Qwen3.6-35B-A3B"
    monkeypatch.setenv("SEARCH_COMPACT_TOKENIZER_NAME", "/models/local")
    assert _hf_tokenizer_name("inkling-small") == "/models/local"
