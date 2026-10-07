"""A tool turn's calls are answered in the model's order, once each, and
what they read is what the Reasoner has grounded.

``dispatch_tool_calls`` runs one turn of Find and Inspect calls against the
block and answers every ``tool_call_id`` in the order the model made the
calls. The read-only calls run together; a call repeated within the turn
runs once and each of its ids gets the result; a call already made earlier
in the stage is answered from the stage's cache, not run again, and one
``[Repair]`` turn quotes it with the answer it already had. A terminal is
never coalesced: each runs, in order, on the caller's thread. A tool that
raises answers with the error. Every id Find returned, the id Inspect read
and every id its answer surfaced is the grounded set Ask is shown and holds
a tour plan to.
"""

from __future__ import annotations

import json
import threading
import uuid

import pytest

from worlds.search.llm.tools import ToolContext
from worlds.search.reasoning.question_tree import clean_observations, validate_question_tree
from worlds.search.reasoning.tool_dispatch import DispatchHistory, dispatch_tool_calls
from worlds.sws.graph import build_object_graph, load_graph, save_graph

GRID = (40, 40)
FEATURES = {
    "buildings": [
        {"cells": [[r, c] for r in range(5, 9) for c in range(5, 9)], "building": "yes", "name": "Oak House"},
        {"cells": [[r, c] for r in range(20, 24) for c in range(5, 9)], "building": "yes", "name": "Elm House"},
        {"cells": [[r, c] for r in range(30, 34) for c in range(30, 34)], "building": "shed", "name": "Ash Shed"},
    ],
    "roads": [{"cells": [[12, c] for c in range(0, 40)], "highway": "residential", "name": "Birch Road"}],
}


@pytest.fixture
def ctx(tmp_path) -> ToolContext:
    stem = str(tmp_path / "block")
    save_graph(build_object_graph(FEATURES, cell_size_m=2.0, grid_shape=GRID), stem)
    return ToolContext(grid_shape=GRID, features=FEATURES, graph=load_graph(stem),
                       cell_size_m=2.0, tile_name=f"t::{uuid.uuid4().hex}")


class _Agent:
    """What the dispatcher writes to: the transcript's tool results and repairs."""

    def __init__(self) -> None:
        self.turns: list[tuple] = []

    def append_tool_result(self, tool_call_id: str, name: str, result) -> None:
        self.turns.append(("tool", tool_call_id, name, result))

    def append_repair(self, message: str) -> None:
        self.turns.append(("repair", message))

    def results(self) -> list[tuple[str, str, object]]:
        return [t[1:] for t in self.turns if t[0] == "tool"]

    def repairs(self) -> list[str]:
        return [t[1] for t in self.turns if t[0] == "repair"]


def _call(call_id: str, name: str, **args) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _named(ctx, name: str) -> str:
    (fid,) = [f for f, n in ctx.graph.nodes.items() if n.name == name]
    return fid


def _ids(payload) -> list[str]:
    rows = json.loads(payload) if isinstance(payload, str) else payload
    return [r["id"] for r in rows]


def test_a_turn_is_answered_in_the_models_order_and_grounds_what_it_read(ctx):
    agent, grounded = _Agent(), set()
    oak, ash = _named(ctx, "Oak House"), _named(ctx, "Ash Shed")
    turn = [
        _call("c1", "search_features", query="house"),
        _call("c2", "get_feature_context", feature_id=ash),
        _call("c3", "search_features", category="roads"),
    ]
    dispatch_tool_calls(agent, turn, ctx, grounded=grounded)

    assert [(cid, name) for cid, name, _ in agent.results()] == [
        ("c1", "search_features"), ("c2", "get_feature_context"), ("c3", "search_features")]
    houses = _ids(agent.results()[0][2])
    assert oak in houses and set(houses) <= {f for f in ctx.graph.nodes if f.startswith("buildings_")}
    assert json.loads(agent.results()[1][2])["id"] == ash
    assert _ids(agent.results()[2][2]) == ["roads_0"]
    assert agent.repairs() == []

    # Grounded: every id Find returned and the one Inspect read, nothing else.
    assert sorted(grounded) == sorted({*houses, ash, "roads_0"})


def test_an_inspect_of_an_id_nothing_returned_still_grounds_it(ctx):
    grounded: set[str] = set()
    elm = _named(ctx, "Elm House")
    dispatch_tool_calls(_Agent(), [_call("c1", "get_feature_context", feature_id=elm,
                                         include_relations=["adjacent"])], ctx, grounded=grounded)
    assert sorted(grounded) == [elm]
    dispatch_tool_calls(_Agent(), [_call("c2", "search_features", query="no such word anywhere")], ctx,
                        grounded=grounded)
    assert sorted(grounded) == [elm]


def test_every_id_an_inspect_answer_surfaces_is_grounded_and_ask_takes_it(ctx):
    """An Inspect answer surfaces ids beyond the one it read: the neighbours
    within a radius, those ``related_to`` names, those across a long axis,
    those placed in a frame and the object the frame faces. Each is grounded,
    so an Ask observation over one stands."""
    oak, elm, ash = _named(ctx, "Oak House"), _named(ctx, "Elm House"), _named(ctx, "Ash Shed")

    def inspect(**args) -> tuple[dict, set[str]]:
        grounded, agent = set(), _Agent()
        dispatch_tool_calls(agent, [_call("c1", "get_feature_context", **args)], ctx, grounded=grounded)
        return json.loads(agent.results()[0][2]), grounded

    answer, grounded = inspect(feature_id=oak, within_m=40, related_to=["Ash Shed"])
    assert {n["neighbor"] for n in answer["proximity"]} == {elm, "roads_0"}
    assert answer["related"]["Ash Shed"]["neighbor"] == ash
    assert grounded == {oak, elm, ash, "roads_0"}

    answer, grounded = inspect(feature_id="roads_0", include_across_neighbors=True)
    across = {n["neighbor"] for side in answer["across_neighbors"].values() for n in side}
    assert across == {oak, elm, ash} and grounded == {"roads_0", *across}

    answer, grounded = inspect(feature_id=elm, include_relations=["contains"], frame_facing="Ash Shed")
    assert answer["frame_meta"]["facing_ref"] == ash
    assert grounded == {elm, ash, *(n["neighbor"] for n in answer["frame_neighbors"])}

    # Ask holds its plan to the grounded set: a leaf and an observation over
    # an object only Inspect surfaced stand.
    _, grounded = inspect(feature_id=oak, within_m=40)
    leaves, drops, remap = validate_question_tree(
        [{"id": "q1", "kind": "leaf", "text": "a car beside it?", "referent_fid": elm}],
        grounded_fids=grounded, rid_tag="r0")
    assert drops == []
    observations, drops = clean_observations(
        [{"target_fid": elm, "question_ids": ["q1"]}], grounded_fids=grounded,
        valid_leaf_ids={n["id"] for n in leaves}, id_remap=remap, rid_tag="r0")
    assert ([o["target_fid"] for o in observations], drops) == ([elm], [])


def test_every_id_a_find_returns_is_grounded(ctx):
    """Find returns up to twenty rows; an id it surfaced is grounded whatever
    its rank, so a leaf citing the twentieth row stands."""
    rows = [{"id": f"buildings_{i}", "name": f"House {i}", "category": "buildings"} for i in range(20)]
    grounded: set[str] = set()
    dispatch_tool_calls(_Agent(), [_call("c1", "search_features", query="house")], ctx,
                        extra_dispatch={"search_features": lambda args: rows}, grounded=grounded)
    assert sorted(grounded) == sorted(r["id"] for r in rows)


def test_an_inspect_that_answers_with_an_error_grounds_nothing(ctx):
    """Inspect of an id the graph does not hold answers ``not found``; that
    id surfaced nowhere, so it stays ungrounded."""
    grounded, agent = set(), _Agent()
    dispatch_tool_calls(agent, [_call("c1", "get_feature_context", feature_id="way/999999999")], ctx,
                        grounded=grounded)
    assert "not found" in json.loads(agent.results()[0][2])["error"]
    assert sorted(grounded) == []


def test_a_call_repeated_within_the_turn_runs_once_and_answers_each_id(ctx):
    runs = []

    def find(args):
        runs.append(args)
        return [{"id": "buildings_0", "name": "Oak House", "category": "buildings"}]

    agent, grounded = _Agent(), set()
    turn = [_call("c1", "search_features", query="oak"), _call("c2", "search_features", query="oak"),
            _call("c3", "search_features", query="elm")]
    dispatch_tool_calls(agent, turn, ctx, extra_dispatch={"search_features": find},
                        grounded=grounded, dispatch_history=DispatchHistory())
    assert sorted(a["query"] for a in runs) == ["elm", "oak"]
    (_, _, first), (_, _, second), _ = agent.results()
    assert [cid for cid, _, _ in agent.results()] == ["c1", "c2", "c3"] and first == second
    # A repeat inside one turn is no cross-turn duplicate: no repair.
    assert agent.repairs() == []
    assert sorted(grounded) == ["buildings_0"]


def test_a_call_made_on_an_earlier_turn_is_answered_from_the_cache_with_one_repair(ctx):
    runs = []

    def find(args):
        runs.append(args["query"])
        return [{"id": f"buildings_{len(runs)}"}]

    dispatch = DispatchHistory()
    first = _Agent()
    dispatch_tool_calls(first, [_call("c1", "search_features", query="oak")], ctx,
                        extra_dispatch={"search_features": find}, dispatch_history=dispatch)
    (_, _, answered) = first.results()[0]

    again = _Agent()
    turn = [_call("c2", "search_features", query="oak"), _call("c3", "search_features", query="elm"),
            _call("c4", "search_features", query="oak")]
    dispatch_tool_calls(again, turn, ctx, extra_dispatch={"search_features": find},
                        dispatch_history=dispatch)
    assert runs == ["oak", "elm"], "the repeat ran again"
    results = again.results()
    assert [cid for cid, _, _ in results] == ["c2", "c3", "c4"]
    assert results[0][2] == results[2][2] == json.dumps(answered)
    # One repair for the turn, however many repeats it held, quoting the answer it had.
    (repair,) = again.repairs()
    assert "You re-issued tool call(s) you already executed this stage" in repair
    assert repair.count('search_features({"query": "oak"})') == 2
    assert f"cached result: {json.dumps(answered)}" in repair
    assert again.turns[-1][0] == "repair", "the repair follows the results"


def test_the_read_only_calls_of_a_turn_run_together(ctx):
    """Four Finds that each wait for the other three: they meet only if they
    run at once (a serial dispatch would break the barrier)."""
    meet = threading.Barrier(4, timeout=10)

    def find(args):
        meet.wait()
        return [{"id": args["query"]}]

    agent = _Agent()
    turn = [_call(f"c{i}", "search_features", query=f"buildings_{i}") for i in range(4)]
    dispatch_tool_calls(agent, turn, ctx, extra_dispatch={"search_features": find})
    assert [r for _, _, r in agent.results()] == [[{"id": f"buildings_{i}"}] for i in range(4)]


def test_terminals_are_never_coalesced_and_run_in_order_on_the_callers_thread(ctx):
    fired = []

    def record_evidence(args):
        fired.append((args["n"], threading.current_thread() is threading.main_thread()))
        return {"ok": True}

    agent, dispatch = _Agent(), DispatchHistory()
    turn = [_call("c1", "record_evidence", n=1), _call("c2", "search_features", category="roads"),
            _call("c3", "record_evidence", n=1), _call("c4", "record_evidence", n=2)]
    for _ in range(2):  # the same terminals on a later turn are no duplicates either
        dispatch_tool_calls(agent, turn, ctx, extra_dispatch={"record_evidence": record_evidence},
                            dispatch_history=dispatch,
                            terminal_tool_names=frozenset({"record_evidence"}))
    assert fired == [(1, True), (1, True), (2, True)] * 2
    # The stop round's terms: the repair for the repeated Find names its two answers.
    (repair,) = agent.repairs()
    assert "already executed at this stop" in repair and "record_evidence" in repair


def test_a_tool_that_raises_answers_with_its_error(ctx):
    def broken(args):
        raise ValueError("no such feature: buildings_99")

    agent = _Agent()
    dispatch_tool_calls(agent, [_call("c1", "get_feature_context", feature_id="buildings_99")], ctx,
                        extra_dispatch={"get_feature_context": broken})
    assert agent.results() == [("c1", "get_feature_context", {"error": "ValueError: no such feature: buildings_99"})]


def test_a_row_is_tagged_seen_only_when_an_earlier_call_returned_it(ctx):
    """``_seen_in_call: n``: the n-th call returned that row. An Inspect
    that only named an object as a neighbour returned no row of it."""
    oak, elm = _named(ctx, "Oak House"), _named(ctx, "Elm House")
    agent = _Agent()

    def ask(*calls) -> list:
        before = len(agent.results())
        dispatch_tool_calls(agent, list(calls), ctx, dispatch_history=DispatchHistory())
        return [json.loads(r) for _, _, r in agent.results()[before:]]

    (inspected,) = ask(_call("c1", "get_feature_context", feature_id=oak, within_m=40))
    assert {n["neighbor"] for n in inspected["proximity"]} == {elm, "roads_0"}
    (rows,) = ask(_call("c2", "search_features", category="buildings"))
    tags = {r["id"]: r.get("_seen_in_call") for r in rows}
    assert tags[oak] == 1 and tags[elm] is None
    (road,) = ask(_call("c3", "get_feature_context", feature_id="roads_0"))
    assert "_seen_in_call" not in road
    (again,) = ask(_call("c4", "get_feature_context", feature_id=elm))
    assert again["_seen_in_call"] == 2


def test_seen_in_call_counts_every_call_the_model_made(ctx):
    """A cached repeat, a repeat inside the turn and a terminal are each one
    of the model's calls, so the n in ``_seen_in_call: n`` is its own count."""
    ash = _named(ctx, "Ash Shed")
    agent, dispatch = _Agent(), DispatchHistory()
    terminals = frozenset({"record_evidence"})
    extra = {"record_evidence": lambda args: {"ok": True}}
    for turn in (
        [_call("c1", "search_features", category="roads")],
        [_call("c2", "record_evidence"), _call("c3", "search_features", category="roads"),
         _call("c4", "search_features", query="birch"), _call("c5", "search_features", query="birch"),
         _call("c6", "search_features", category="buildings")],
        [_call("c7", "get_feature_context", feature_id=ash)],
    ):
        dispatch_tool_calls(agent, turn, ctx, extra_dispatch=extra, dispatch_history=dispatch,
                            terminal_tool_names=terminals)
    assert json.loads(agent.results()[-1][2])["_seen_in_call"] == 6
