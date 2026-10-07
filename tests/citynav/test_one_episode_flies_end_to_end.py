"""One CityNav episode flies end to end through the real code, with only the wire faked.

``worlds-bench`` (``cli.main``) runs one episode on the tiny bake: the split
is a file under a ``CITYNAV_ROOT``, discovery probes the
serve's ``/v1/models`` and the segmenter's ``/health`` and loads a tokenizer
from a local directory, the compiler launches the control's five Reasoners,
the sweep crops the synthetic ortho, segments it over HTTP and folds the mask
into the graph, the Examiner grades the stop, every kept Reasoner records its
evidence, the Judge commits, the replay flies the stops and the commit leg,
the row lands on the ledger and ``run_report`` reads it. The two endpoints are
loopback servers (``tests/wire.py``): a chat serve that answers each role off
the request itself, and a segmenter that masks the red pixels it is sent.
Nothing else is replaced but ``load_env`` (a developer's ``.env`` is not this
test's input).

Variants on the same wire: the No-Examiner arm, a Judge whose answer does not
parse, a serve that stops answering mid-run, and a baseline policy.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

import worlds.llm.http as http
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis import run_report
from benchmarks.citynav.run import cli
from benchmarks.citynav.paths import REPO_ROOT
from benchmarks.citynav.run.action_snap import ARRIVAL_TOL_M
from tests.citynav.conftest import INSTRUCTION, QUESTION, TARGET_NAME

def _ledger(out: Path) -> list[dict]:
    rows, undecodable = _rows.read_ledger(out / "episodes.jsonl")
    assert undecodable == 0
    return rows


def _attempt(out: Path, row: dict) -> Path:
    return out / row["workdir"]


def test_one_episode_flies_through_the_real_pipeline(wire, capsys):
    assert wire.run() == 0
    (row,) = _ledger(wire.out)
    attempt = _attempt(wire.out, row)

    # The compile wrote a tour with at least one stop.
    (tour_path,) = sorted(attempt.glob("compile/turn_*/tour.json"))
    tour = json.loads(tour_path.read_text())
    assert len(tour["stops"]) >= 1
    # Perception ran over HTTP and upserted the red mask as a runtime node.
    assert wire.sam.requests and all(r["concepts"] for r in wire.sam.requests)
    assert row["metrics"]["detected_nodes"] >= 1
    # The Examiner graded the stop's candidate on its marked view.
    roles = wire.serve.roles()
    assert "examine" in roles and "verdict" in roles
    (first_examine,) = wire.serve.bodies("examine")[:1]
    parts = first_examine["messages"][1]["content"]
    assert any(p.get("type") == "image_url" for p in parts)
    stop = json.loads((attempt / "compile" / "turn_0000" / "stop_000" / "stop_round.json").read_text())
    (graded,) = [o["verdict"] for o in stop["observations_with_verdicts"] if o["verdict"]]
    assert graded["candidate_fid"] == "buildings_1"
    assert graded["predicates_passed"] == [QUESTION] and graded["confidence"] == 0.85
    # Every kept Reasoner's stop round recorded the building as its leader.
    evidence = sorted(attempt.glob("flight/turns/turn_0000/r*/evidence.json"))
    assert len(evidence) == 3  # the control keeps M = 3 of its L = 5
    for path in evidence:
        leader = json.loads(path.read_text())["leader"]
        assert leader["target_fid"] == "buildings_1"
        assert [v["verdict"] for v in leader["question_verdicts"]] == ["strongly_supports"]
    # The Judge committed the object the Reasoners named, on its own answer.
    assert roles.count("judge") == 1
    assert (row["commit_fid"], row["commit_path"]) == ("buildings_1", "judge")
    decision = json.loads((attempt / "flight" / "commit_decision.json").read_text())
    assert decision["decision"]["target_fid"] == "buildings_1"
    # It read the Examiner's verdict: the archive the stop folded reached its prompt.
    verdicts = _judge_message(wire.serve).split("RUNTIME EXAMINER VERDICTS", 1)[1]
    verdicts = verdicts.split("RUNTIME NEIGHBOURS:", 1)[0]
    assert re.search(r"candidate buildings_1 @ stop_\d+: confidence=0\.85", verdicts), verdicts
    assert f"passed: [{QUESTION!r}]" in verdicts
    # The replay flew every stop, then the commit leg.
    flown = json.loads((attempt / "run" / "compliant_trajectory.json").read_text())
    assert flown["commit_reached"] and len(flown["leg_end_poses"]) == len(tour["stops"]) + 1
    assert all(math.dist(end[:2], xy) <= ARRIVAL_TOL_M
               for end, xy in zip(flown["leg_end_poses"], flown["tour_xy"]))
    # The row is ok, scored against the episode's target.
    assert row["status"] == "ok"
    assert row["target_xy"] == list(wire.target)
    ne = ((row["final_pos_xy"][0] - wire.target[0]) ** 2 + (row["final_pos_xy"][1] - wire.target[1]) ** 2) ** 0.5
    assert row["metrics"]["NE"] == pytest.approx(ne, abs=0.01) and row["metrics"]["SR"] == 1
    # The run root reads back through the canonical reader.
    capsys.readouterr()
    assert run_report.main([str(wire.out)]) == 0
    out = capsys.readouterr().out
    assert "SR = 1/1 (100.0%)" in out and row["commit_path"] == "judge"


def test_every_request_goes_out_under_the_operators_model_id(wire, monkeypatch):
    """The manifest records ``LLM_MODEL`` as the wire id, so every chat
    request the run sends carries that id."""
    monkeypatch.setenv("LLM_MODEL", "inkling-small-alias")
    assert wire.run() == 0
    # A Reasoner the race cancels mid-send reaches the serve with no body.
    sent = [body for _role, body in wire.serve.requests if body]
    assert sent and {body.get("model") for body in sent} == {"inkling-small-alias"}
    manifest = json.loads((wire.out / "run_manifest.json").read_text())
    assert manifest["endpoints"]["wire_model_id"] == "inkling-small-alias"


def _judge_message(serve) -> str:
    (body,) = serve.bodies("judge")[-1:]
    return body["messages"][-1]["content"]


def test_the_no_examiner_arm_never_calls_the_examiner_and_the_judge_still_commits(wire):
    assert wire.run("--config", str(REPO_ROOT / "configs" / "abl" / "no_examiner.yaml")) == 0
    (row,) = _ledger(wire.out)
    roles = wire.serve.roles()
    assert "examine" not in roles and "verdict" not in roles
    assert "stop_round" in roles and roles.count("judge") == 1
    assert (row["status"], row["commit_fid"], row["commit_path"]) == ("ok", "buildings_1", "judge")
    # The Judge reads perception through the neighbours block: the runtime
    # detection the sweep folded in sits beside the committed building.
    message = _judge_message(wire.serve)
    assert "this arm runs no runtime examiner" in message
    neighbours = message.split("RUNTIME NEIGHBOURS:", 1)[1]
    assert "Neighbours of buildings_1 within 80 m:" in neighbours
    assert "detected_" in neighbours and " class=" in neighbours


# What the no-Examiner arm may say about an Examiner: that none runs, and the
# scripted Reasoner's own evidence sentence (the stub's words, not served text).
_NO_EXAMINER_STATEMENTS = re.compile(
    r"no examiner runs in this arm|\(no examiner in this arm\)"
    r"|RUNTIME EXAMINER VERDICTS \(tour-stop candidate checks\):\n  \(this arm runs no runtime examiner"
    r"|the Examiner passed it at this stop")


def _strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


def test_the_no_examiner_arm_serves_no_text_that_promises_an_examiner(wire):
    assert wire.run("--config", str(REPO_ROOT / "configs" / "abl" / "no_examiner.yaml")) == 0
    served = {role: "\n".join(_strings(wire.serve.bodies(role)))
              for role in set(wire.serve.roles()) - {"probe", "compact"}}
    assert {"interpret", "ground", "ask", "stop_round", "judge"} <= set(served)
    promises = {role: sorted(set(re.findall(r".{0,40}examiner.{0,40}", _NO_EXAMINER_STATEMENTS.sub("", text), re.I)))
                for role, text in served.items()}
    assert {role: found for role, found in promises.items() if found} == {}
    assert not any("⟦" in text or "⟧" in text for text in served.values())


def test_the_control_serves_its_examiner_text_whole(wire):
    assert wire.run() == 0
    served = "\n".join(_strings([wire.serve.bodies(role) for role in set(wire.serve.roles())]))
    assert "the per-stop examiner grades them against live" in served
    assert "⟦" not in served and "⟧" not in served


def _garbage(body: dict) -> dict:
    return {"role": "assistant", "content": "I would pick the building, probably.", "reasoning_content": ""}


def _constrained_only(serve):
    """A Judge that answers only when its schema closes ``target_fid`` to the
    groundable candidates (the constrained re-judge)."""

    def answer(body: dict) -> dict:
        schema = body["response_format"]["json_schema"]["schema"]
        if "enum" not in schema["properties"]["target_fid"]:
            return _garbage(body)
        return serve.judge(body)

    return answer


@pytest.mark.parametrize("judge, commit_path, calls", [
    (lambda serve: _garbage, "judge_unanswered:rank0_consensus", 16),
    (_constrained_only, "judge_unanswered:reasoned_constrained", 9),
], ids=["no_judge_answer_parses", "the_constrained_rejudge_answers"])
def test_a_judge_whose_answer_does_not_parse_takes_the_ladder(wire, judge, commit_path, calls):
    """Eight repair turns per Judge call, then the next tier: the constrained
    re-judge, and below it the Reasoners' rank-0 consensus. Either way the
    commit is the building every Reasoner ranked first."""
    wire.serve.script["judge"] = judge(wire.serve)
    assert wire.run() == 0
    (row,) = _ledger(wire.out)
    assert wire.serve.roles().count("judge") == calls
    assert (row["status"], row["commit_fid"], row["commit_path"]) == ("ok", "buildings_1", commit_path)
    assert row["metrics"]["SR"] == 1


RATIONALE = "Is detected_0 the red car parked beside the Timet building?"


def _second_pass_then_commit(serve):
    """A Judge that first asks to look again at the detection beside the
    building, an object no Reasoner asked about, then commits."""

    def answer(body: dict) -> dict:
        if len(serve.bodies("judge")) > 1:
            return serve.judge(body)
        request = {"terminal": "request_second_pass", "target_fid": "buildings_1",
                   "rationale": "the car beside the building was never graded",
                   "viewpoints_to_revisit": [{"target_fid": "detected_0", "rationale": RATIONALE}],
                   "reason": "look at the car"}
        return {"role": "assistant", "content": json.dumps(request), "reasoning_content": "look"}

    return answer


def test_a_judge_extension_over_an_object_nobody_asked_about_is_graded(wire):
    """The Examiner grades, at the appended stop, the Judge's reason for the
    look as the one required predicate, and the Judge's next pass reads the
    verdict like any other."""
    wire.serve.script["judge"] = _second_pass_then_commit(wire.serve)
    assert wire.run() == 0
    (row,) = _ledger(wire.out)
    assert wire.serve.roles().count("judge") == 2
    asked = [b for b in wire.serve.bodies("examine")
             if "CANDIDATE: detected_0" in json.dumps(b["messages"][1]["content"])]
    assert asked, "the Examiner was not called over the Judge's object"
    message = json.dumps(asked[0]["messages"][1]["content"])
    predicates = message.split("REQUIRED PREDICATES:", 1)[1]
    assert RATIONALE in predicates and INSTRUCTION not in predicates
    verdicts = _judge_message(wire.serve).split("RUNTIME EXAMINER VERDICTS", 1)[1]
    verdicts = verdicts.split("RUNTIME NEIGHBOURS:", 1)[0]
    assert "candidate detected_0 @ stop_" in verdicts and RATIONALE in verdicts
    assert (row["status"], row["commit_path"]) == ("ok", "judge")


def test_a_serve_that_stops_answering_lands_an_infra_row(wire, monkeypatch):
    """Discovery reaches the serve, then nothing does: every connection is
    refused. The attempt never got a fair run, so it lands ``infra``, out of
    every denominator, and a resume flies it again."""
    discover = cli.discover_and_install

    def discover_then_go_down():
        spec = discover()
        wire.serve.close()
        return spec

    monkeypatch.setattr(cli, "discover_and_install", discover_then_go_down)
    monkeypatch.setattr(http, "_back_off", lambda _delay_s, _cancel_event: None)
    assert wire.run() == 1
    (row,) = _ledger(wire.out)
    assert row["status"] == "infra" and "metrics" not in row
    assert row["error"] == "CompileInfraError"
    assert cli._done_ids(wire.out) == set()
    with pytest.raises(SystemExit, match="1 only ever infrastructure casualties"):
        run_report.main([str(wire.out)])


def _visa(body: dict) -> dict:
    """The ViSA-inspired policy's two calls: the instruction analysis, then a
    verification that stops on the first mark it is shown."""
    text = json.dumps(body["messages"])
    if "three-stage verification" in text:
        marks = [int(m) for m in re.findall(r"\[(\d+)\]", text)]
        answer = {
            "attribute_match": {"candidate_marks": marks[:1], "pending_marks": [], "reasoning": "red"},
            "spatial_topology": {"consistent_marks": marks[:1], "reasoning": "beside it"},
            "geographic_boundary": {"valid_marks": marks[:1], "reasoning": "on Holford Drive"},
            "verdict": "stop" if marks else "move", "target_mark": marks[0] if marks else 0,
            "guidance": "", "guidance_concepts": [],
        }
    else:
        answer = {"target": {"phrase": "red car", "class": "car", "attributes": ["red"]},
                  "landmarks": [TARGET_NAME], "surroundings": ["industrial building"],
                  "concepts": ["car"]}
    return {"role": "assistant", "content": json.dumps(answer), "reasoning_content": "thought"}


def test_a_baseline_policy_flies_the_same_wire(wire):
    wire.serve.script["baseline"] = _visa
    assert wire.run("--config", str(REPO_ROOT / "configs" / "baseline_visa.yaml")) == 0
    (row,) = _ledger(wire.out)
    roles = set(wire.serve.roles())
    assert roles == {"probe", "baseline"}  # discovery's probe, then no engine role
    assert wire.sam.requests
    # The verifier stopped on the one mark it was shown: the red mask the
    # segmenter found, which is the car beside the building, not the building.
    assert (row["status"], row["commit_path"], row["commit_fid"]) == ("ok", "visa:stop", "mark_1")
    assert row["metrics"]["steps_taken"] > 0 and row["metrics"]["SR"] == 0
    manifest = json.loads((wire.out / "run_manifest.json").read_text())
    assert manifest["method"]["policy"] == "visa"


def test_the_judge_and_the_summarizer_wait_as_long_as_a_reasoner(wire, monkeypatch):
    from tests.wire import classify

    waits: dict[str, set] = {}
    post = http.post_chat_completion

    def timed(base_url, api_key, body, *, timeout, **kw):
        waits.setdefault(classify(body), set()).add(timeout)
        return post(base_url, api_key, body, timeout=timeout, **kw)

    monkeypatch.setattr(http, "post_chat_completion", timed)
    monkeypatch.setenv("SEARCH_COMPACT_REASONER_BUDGET", "9000")
    wire.serve.script["compact"] = lambda body: {"role": "assistant", "content": "- Resolved bindings: buildings_1"}
    assert wire.run() == 0
    assert waits["judge"] == waits["compact"] == waits["stop_round"] == {http.reasoner_timeout_s()}
