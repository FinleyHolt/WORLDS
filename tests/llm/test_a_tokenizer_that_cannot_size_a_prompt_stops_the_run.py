"""A tokenizer that cannot size a prompt stops the run where it is found.

Compaction sizes every prompt with the served model's tokenizer and its chat
template. Discovery loads the tokenizer and renders the template once, and
refuses either failure by name; a worker whose own load fails refuses to
start; the compactor never sizes a prompt without one. The tokenizer's
identity in the manifest covers its chat template as well as its
``tokenizer.json``.
"""

from __future__ import annotations

import json
import shutil

import pytest

from benchmarks.citynav.run import cli
from worlds.llm import endpoint_spec
from worlds.llm.endpoint_spec import EndpointDiscoveryError, EndpointSpec
from worlds.search.llm.compactor import estimate_input_tokens


def _copy(tiny_tokenizer, tmp_path, name: str, template: str | None):
    """The tiny tokenizer under ``name`` with ``template`` as its chat
    template (none when ``None``)."""
    directory = tmp_path / name
    shutil.copytree(tiny_tokenizer, directory)
    config_path = directory / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config.pop("chat_template")
    if template is not None:
        config["chat_template"] = template
    config_path.write_text(json.dumps(config))
    return directory


def test_discovery_refuses_a_tokenizer_with_no_chat_template(tiny_tokenizer, tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_COMPACT_TOKENIZER_NAME", str(_copy(tiny_tokenizer, tmp_path, "notpl", None)))
    with pytest.raises(EndpointDiscoveryError, match="chat template"):
        endpoint_spec._require_tokenizer("inkling-small")


def test_the_tokenizer_identity_covers_its_chat_template(tiny_tokenizer, tmp_path, monkeypatch):
    shas = []
    for name, template in (("a", "{% for m in messages %}{{ m['content'] }}{% endfor %}"),
                           ("b", "{% for m in messages %}{{ m['role'] }}{% endfor %}")):
        monkeypatch.setenv("SEARCH_COMPACT_TOKENIZER_NAME", str(_copy(tiny_tokenizer, tmp_path, name, template)))
        shas.append(endpoint_spec._require_tokenizer("inkling-small")[1])
    assert shas[0] != shas[1]


def test_a_worker_whose_tokenizer_fails_to_load_refuses_to_start(tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_COMPACT_TOKENIZER_NAME", str(tmp_path / "missing"))
    monkeypatch.setattr(endpoint_spec, "_SPEC", None)
    spec = EndpointSpec(base_url="http://127.0.0.1:9/v1", model_id="inkling-small", max_model_len=262_144,
                        tokenizer_name=str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="tokenizer"):
        cli._winit(str(tmp_path / "config.yaml"), str(tmp_path / "out"), spec)


def test_the_compactor_never_sizes_a_prompt_without_a_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_COMPACT_TOKENIZER_NAME", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="tokenizer"):
        estimate_input_tokens([{"role": "user", "content": "x"}], model="inkling-small")


#: A chat template that renders a lone user turn and refuses a tool turn.
_NO_TOOL_TURN = ("{% for m in messages %}{% if m['role'] == 'tool' %}{{ raise_exception('no tool role') }}"
                 "{% endif %}{{ m['content'] }}{% endfor %}")


def test_discovery_refuses_a_template_that_cannot_render_a_tool_turn(tiny_tokenizer, tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_COMPACT_TOKENIZER_NAME", str(_copy(tiny_tokenizer, tmp_path, "notool", _NO_TOOL_TURN)))
    with pytest.raises(EndpointDiscoveryError, match="chat template"):
        endpoint_spec._require_tokenizer("inkling-small")


def test_the_compactor_raises_on_a_prompt_its_template_cannot_render(tiny_tokenizer, tmp_path, monkeypatch):
    template = "{% for m in messages %}{{ m['content'] + 1 }}{% endfor %}"
    monkeypatch.setenv("SEARCH_COMPACT_TOKENIZER_NAME", str(_copy(tiny_tokenizer, tmp_path, "typeerr", template)))
    with pytest.raises(TypeError):
        estimate_input_tokens([{"role": "user", "content": "x"}], model="inkling-small")
