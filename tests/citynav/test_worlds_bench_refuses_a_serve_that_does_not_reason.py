"""``worlds-bench`` refuses, before any episode, a serve whose structured answers carry no reasoning.

On the fake wire (``tests/wire.py``) the chat serve answers discovery's
strict ``json_schema`` probe without ``reasoning_content``, as a serve whose
grammar applies from the first token does. The run stops at discovery, exit
1 with the refusal printed: no manifest, no ledger, no episode request.
``--check`` reports the same refusal on its ``llm`` line.
"""

from __future__ import annotations


def _no_reasoning(body: dict) -> dict:
    return {"role": "assistant", "content": '{"answer": 30}'}


def test_the_run_stops_at_discovery(wire, capsys):
    wire.serve.script["probe"] = _no_reasoning
    assert wire.run() == 1
    (refusal,) = [line for line in capsys.readouterr().out.splitlines() if "refusing to fly" in line]
    assert "reasoning_content" in refusal
    assert wire.serve.roles() == ["probe"]
    assert not (wire.out / "run_manifest.json").exists()
    assert not (wire.out / "episodes.jsonl").exists()


def test_check_names_the_refusal(wire, capsys):
    wire.serve.script["probe"] = _no_reasoning
    assert wire.run("--check") == 1
    (llm,) = [line for line in capsys.readouterr().out.splitlines() if " llm " in line]
    assert "FAIL" in llm and "reasoning_content" in llm
