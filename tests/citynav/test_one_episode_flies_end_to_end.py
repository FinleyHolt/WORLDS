"""One CityNav episode flies end to end through the real code, with only the wire faked.

``worlds-bench`` (``cli.main``) runs one episode on the tiny bake: the split
and answer key are files under a ``CITYNAV_ROOT``, discovery probes the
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
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import worlds.llm.endpoint_spec as endpoint_spec
import worlds.llm.http as http
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis import run_report
from tests.wire import ScriptedServe, SegmentServe, write_tiny_tokenizer
from benchmarks.citynav.run import cli
from benchmarks.citynav.paths import REPO_ROOT
from worlds.sws.graph import load_graph

BLOCK = "birmingham_block_13"
TARGET_NAME = "Timet"
INSTRUCTION = "Fly to the Timet industrial building on Holford Drive, the one with a red car beside it."
QUESTION = "Is a red car parked beside the building?"


def _world_xy(tiles: Path, fid: str) -> tuple[float, float]:
    """Where the runtime grounds ``fid``: its grid centroid's cell centre
    (``SearchLoop._grid_centroid_to_world_xy``) over the block's bounds."""
    meta = json.loads((tiles / f"{BLOCK}_meta.json").read_text())
    row, col = load_graph(str(tiles / BLOCK)).nodes[fid].centroid
    b = meta["bounds"]
    return (b["x_min"] + (int(col) + 0.5) * 2.0, b["y_min"] + (int(row) + 0.5) * 2.0)


@pytest.fixture
def wire(tmp_path, monkeypatch, on_tiny_bake):
    """The run's world: the tiny bake, a CITYNAV_ROOT holding one split row and
    its answer key, the two loopback endpoints, and a local tokenizer. Returns
    a namespace with ``serve``, ``sam``, ``out`` (the run root), ``target``
    (the answer key's position) and ``run(*argv)`` (``worlds-bench``)."""
    serve = ScriptedServe(target_query=TARGET_NAME, question=QUESTION, concepts=["car", "industrial building"])
    sam = SegmentServe()
    tokenizer = tmp_path / "tokenizer"
    write_tiny_tokenizer(tokenizer)

    target = _world_xy(on_tiny_bake.tiles, "buildings_1")
    root = tmp_path / "citynav"
    (root / "data" / "citynav").mkdir(parents=True)
    (root / "data" / "cityrefer").mkdir(parents=True)
    row = {"area": "birmingham", "block": "13", "descriptions": [INSTRUCTION], "ann_ids": [3],
           "object_ids": [11], "target_positions": [[target[0], target[1], 12.0]],
           "trajectory": [[1210.0, 1205.0, 120.0]]}
    (root / "data" / "citynav" / "citynav_test_unseen.json").write_text(json.dumps([row]))
    (root / "data" / "cityrefer" / "objects.json").write_text(json.dumps({BLOCK: [{
        "id": 11, "object_name": TARGET_NAME, "object_type": "Building",
        "position": [target[0], target[1], 12.0], "dimension": [40.0, 30.0, 10.0],
        "contour": [], "descriptions": [INSTRUCTION],
    }]}))

    for name in ("LLM_MODEL", "LLM_BASE_URL", "SEARCH_ENDPOINT_SPEC_OVERRIDE",
                 "SEARCH_ENDPOINT_OFFLINE", "SEARCH_COMPILE_WORKDIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CITYNAV_ROOT", str(root))
    monkeypatch.setenv("SEARCH_REASONER_URL", f"http://127.0.0.1:{serve.port}/v1")
    monkeypatch.setenv("SAM_SERVER_URL", f"http://127.0.0.1:{sam.port}")
    monkeypatch.setenv("SEARCH_COMPACT_TOKENIZER_NAME", str(tokenizer))
    monkeypatch.setenv("LLM_API_KEY", "")
    # Discovery installs one spec per process; this test's process is the run.
    monkeypatch.setattr(endpoint_spec, "_SPEC", None)
    monkeypatch.setattr(cli, "load_env", lambda: None)

    out = tmp_path / "run"

    def run(*argv: str) -> int:
        return cli.main(["--limit", "1", "--out-dir", str(out), *argv])

    yield SimpleNamespace(serve=serve, sam=sam, out=out, target=target, run=run)
    serve.close()
    sam.close()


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
    # The replay flew every stop, then the commit leg.
    flown = json.loads((attempt / "run" / "compliant_trajectory.json").read_text())
    assert flown["stops_reached"] == len(tour["stops"]) and flown["commit_reached"]
    assert len(flown["leg_end_poses"]) == len(tour["stops"]) + 1
    # The row is ok, scored against the episode's target.
    assert row["status"] == "ok"
    assert row["target_xy"] == list(wire.target)
    ne = ((row["final_pos_xy"][0] - wire.target[0]) ** 2 + (row["final_pos_xy"][1] - wire.target[1]) ** 2) ** 0.5
    assert row["metrics"]["NE"] == pytest.approx(ne, abs=0.01) and row["metrics"]["SR"] == 1
    # The run root reads back through the canonical reader.
    capsys.readouterr()
    assert run_report.main([str(wire.out)]) == 0
    out = capsys.readouterr().out
    assert "SR = 1/1 (100.0%)" in out and "commit_path: judge=1/1" in out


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
    look and the operator's instruction, and the Judge's next pass reads the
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
    assert RATIONALE in predicates and INSTRUCTION in predicates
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
    assert roles == {"baseline"}  # no engine role ran
    assert wire.sam.requests
    # The verifier stopped on the one mark it was shown: the red mask the
    # segmenter found, which is the car beside the building, not the building.
    assert (row["status"], row["commit_path"], row["commit_fid"]) == ("ok", "visa:stop", "mark_1")
    assert row["metrics"]["steps_taken"] > 0 and row["metrics"]["SR"] == 0
    manifest = json.loads((wire.out / "run_manifest.json").read_text())
    assert manifest["method"]["policy"] == "visa"
