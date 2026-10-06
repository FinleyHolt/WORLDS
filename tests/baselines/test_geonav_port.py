"""The GeoNav port reproduces the released code's arithmetic, offline.

No LLM, no SAM: the direction table, the opposite-move guard, the merge rule,
the query ladder's relaxation, the validator's coercion and the cognitive-map
render are the pieces a wrong port would get wrong silently.
"""

from __future__ import annotations

import io
import math
from types import SimpleNamespace

import numpy as np
from PIL import Image

from baselines.geonav.cognitive_map import CognitiveMap
from baselines.geonav.policy import direction_map, next_position
from baselines.geonav.scene_graph import GeoNode, KnowledgeGraph, QueryEngine
from baselines.seam import Landmark


def _square(cx, cy, s):
    return [(cx - s, cy - s), (cx + s, cy - s), (cx + s, cy + s), (cx - s, cy + s)]


def _lm(name, cx, cy, s=20.0):
    return Landmark(name=name, contour=_square(cx, cy, s), centroid=(cx, cy), tags={"name": name})


def test_navigate_step_is_view_width_over_six_times_one_and_a_half():
    # 125 m over ground 20 -> view width 210 m -> base 35 -> Navigate 52.5 m.
    view_width = 2 * (125.0 - 20.0)
    dmap = direction_map(view_width / 6, 1.5)
    assert dmap["north"] == (0, 52.5)
    assert math.isclose(math.hypot(*dmap["northwest"]), 52.5 * math.sqrt(2))
    hist: list[str] = []
    nxt = next_position((0.0, 0.0), "Navigate", {"movement": "Move northwest"}, view_width, "", hist)
    assert nxt == (-52.5, 52.5) and hist == ["northwest"]
    # Search divides the unscaled base by three.
    assert next_position((0.0, 0.0), "Search", {"movement": "Move east"}, view_width, "", []) == (35.0 / 3, 0.0)


def test_opposite_move_guard_fires_only_on_a_bare_direction_word():
    hist: list[str] = []
    # released: the guard keys OPPOSITE_DIRS by the whole movement string.
    assert next_position((0.0, 0.0), "Navigate", {"movement": "south"}, 60.0, "north", hist) == (0.0, 0.0)
    assert hist == ["stop"]
    assert next_position((0.0, 0.0), "Navigate", {"movement": "Move south"}, 60.0, "north", []) == (0.0, -15.0)


def test_merge_rule_merges_under_a_metre_and_not_at_three():
    g = KnowledgeGraph()
    a = g.add_object_node_with_attrs((0.0, 0.0), {"obj_class": "vehicle", "confidence": 1.0})
    b = g.add_object_node_with_attrs((0.5, 0.0), {"obj_class": "vehicle", "confidence": 1.0})
    c = g.add_object_node_with_attrs((3.0, 0.0), {"obj_class": "vehicle", "confidence": 1.0})
    assert a == b == "vehicle_0" and c == "vehicle_1" and len(g.nodes) == 2


def test_query_ladder_keeps_the_previous_result_on_an_empty_filter():
    g = KnowledgeGraph()
    g.add_geo_node(_lm("Davey Road", 0.0, 0.0))
    g.add_object_node_with_attrs((5.0, 0.0), {"obj_class": "vehicle", "confidence": 1.0, "color": "white"})
    g.add_edge("landmark_Davey Road", "vehicle_0", "contains")
    e = QueryEngine(g)
    chain = [
        {"method": "get_geonode_by_name", "args": ["Davey Road"]},
        {"method": "get_child_nodes", "kwargs": {"relation_type": "contains"}},
        {"method": "filter_by_class", "args": ["vehicle"]},
        {"method": "filter_by_attribute", "args": ["color", "purple"]},
    ]
    out = e.robust_subgraph_query(chain)
    assert [n.id for n in out] == ["vehicle_0"]


def test_get_child_nodes_coerces_adjacent_to_into_contains():
    g = KnowledgeGraph()
    g.add_geo_node(_lm("Park", 0.0, 0.0))
    g.add_object_node_with_attrs((30.0, 0.0), {"obj_class": "vehicle", "confidence": 1.0})
    g.add_object_node_with_attrs((5.0, 0.0), {"obj_class": "building", "confidence": 1.0})
    g.add_edge("landmark_Park", "vehicle_0", "adjacent_to")
    g.add_edge("landmark_Park", "building_0", "contains")
    e = QueryEngine(g)
    parent = next(n for n in g.nodes.values() if isinstance(n, GeoNode))
    # released: adjacent_to is not in the validator's list, so it reads as contains.
    assert [n.id for n in e.get_child_nodes(parent, "adjacent_to")] == ["building_0"]


def test_cognitive_map_renders_the_released_canvas():
    lms = [_lm("A", 50.0, 50.0), _lm("B", 150.0, 60.0), _lm("C", 90.0, 160.0)]
    cmap = CognitiveMap((0.0, 0.0, 200.0, 200.0), 0.0, lms, "red car")
    assert len({tuple(c) for c in np.unique(cmap.landmark_color.reshape(-1, 4), axis=0) if c[3]}) >= 3
    cmap.add_pose((100.0, 100.0), 50.0)
    cmap.paint_detection("tree", _square(120.0, 120.0, 3.0))
    for kind in ("landmark", "semantic"):
        rgb = cmap.render(kind, [("tree_0", (120.0, 120.0), False)])
        assert rgb.shape == (1000, 1000, 3) and rgb.dtype == np.uint8
        assert rgb.std() > 1.0
    assert cmap.semantic_map_array().max() > 0


class _Stub:
    """A harness with canned model replies keyed by call name, no LLM, no SAM."""

    def __init__(self, canned: dict, calls: list[str]) -> None:
        from benchmarks.citynav.run.action_snap import Pose
        from baselines.seam import Budget

        self.canned, self.calls = canned, calls
        self.kwargs: dict[str, dict] = {}
        self.sent: list[tuple[str, list[dict]]] = []
        self.episode = SimpleNamespace(description="the red car parked on Davey Road", start_xy=(100.0, 100.0), map_name="m")
        self.assets = SimpleNamespace(bounds=SimpleNamespace(x_min=0.0, y_min=0.0, x_max=400.0, y_max=400.0))
        self.start_alt_m = 125.0
        self.ground_z_m = 20.0
        self.budget = Budget(200, Pose(100.0, 100.0, 125.0, 0.0))

    def observe(self, xy, alt):
        half = alt - self.ground_z_m
        corners = ((xy[0] - half, xy[1] + half), (xy[0] + half, xy[1] + half),
                   (xy[0] + half, xy[1] - half), (xy[0] - half, xy[1] - half))
        return SimpleNamespace(rgb=np.zeros((256, 256, 3), np.uint8), ortho_view_corners_xy=corners, pose_xy=xy)

    def view_half_m(self, alt=None):
        return (alt or self.start_alt_m) - self.ground_z_m

    def pixel_to_world(self, obs, row, col):
        hh, ww = obs.rgb.shape[:2]
        u, v = col / (ww - 1), row / (hh - 1)
        (flx, fly), (frx, fry), _b, (blx, bly) = obs.ortho_view_corners_xy
        return (flx + u * (frx - flx) + v * (blx - flx), fly + u * (fry - fly) + v * (bly - fly))

    def detect(self, obs, concepts):
        return []

    def landmarks(self):
        return [_lm("Davey Road", 140.0, 140.0, 60.0), _lm("Far", 380.0, 380.0)]

    def jpeg(self, rgb):
        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb, np.uint8)).save(buf, format="JPEG")
        return buf.getvalue()

    def user_message(self, text, images=None):
        return {"role": "user", "content": text}

    def llm_json(self, messages, schema, name, **kw):
        self.calls.append(name)
        self.kwargs.setdefault(name, kw)
        self.sent.append((name, messages))
        return dict(self.canned[name])

    def record(self, name, payload):
        return None

    def save_image(self, name, rgb):
        return None


_CANNED = {
    "geonav_extract": {"target": "red car", "landmarks": ["Davey Road"], "surroundings": ["tree"]},
    "geonav_plan": {"plan": "p", "sub_goals": [
        {"goal": "go", "desired_state": "s", "strategy": "Navigate"},
        {"goal": "look", "desired_state": "s", "strategy": "Search"},
        {"goal": "red car parked on Davey Road", "desired_state": "s", "strategy": "Locate"},
    ]},
    "geonav_action": {"reason": "r", "movement": "Move north"},
    "geonav_understand": {"nodes": [{"id": "Red01", "object_type": "vehicle", "bbox": [100, 100, 140, 120], "color": "red"}],
                          "edges": []},
    "geonav_chain": {"operations": [
        {"method": "get_geonode_by_name", "args": ["Davey Road"], "kwargs": {"relation_type": ""}},
        {"method": "get_child_nodes", "args": [], "kwargs": {"relation_type": "contains"}},
        {"method": "filter_by_class", "args": ["vehicle"], "kwargs": {"relation_type": ""}},
    ]},
    "geonav_locate": {"reason": "r", "selected_pos": [120.0, 130.0]},
}


def test_run_episode_over_a_stub_harness():
    """The loop end to end with canned model replies: it plans, navigates,
    searches, locates through the graph, and commits with a policy tier."""
    from baselines.geonav.policy import run_episode

    calls: list[str] = []
    res = run_episode(_Stub(_CANNED, calls))
    assert calls[:2] == ["geonav_extract", "geonav_plan"]
    assert "geonav_action" in calls and "geonav_chain" in calls
    # The chain resolves a scene-graph node: the graph tier, never the VLM's
    # own position.
    assert res.commit_tier == "geonav:graph" and res.stops
    assert res.lock_step is not None and res.commit_xy is not None


def test_a_locate_answer_without_two_finite_numbers_stops_where_it_is():
    """Upstream reads a Locate reply without ``selected_pos`` as "stop". A
    null, empty, string or malformed position is the same answer: the pose
    stays, never a crash and never an invented coordinate."""
    for sp in (None, [], "[1210.5, 1230.0]", {"x": 1.0, "y": 2.0}, [[1.0, 2.0]], ["1210", "1230"],
               [float("nan"), 1.0], [1.0, float("inf")], [True, 2.0], [1.0, 2.0, 3.0]):
        hist: list[str] = []
        assert next_position((5.0, 6.0), "Locate", {"reason": "r", "selected_pos": sp}, 240.0, "", hist) == (5.0, 6.0)
        assert hist == ["stop"]
    assert next_position((5.0, 6.0), "Locate", {"reason": "r"}, 240.0, "", []) == (5.0, 6.0)
    assert next_position((5.0, 6.0), "Locate", {"reason": "r", "selected_pos": [120, 130.5]}, 240.0, "", []) == (120.0, 130.5)


def test_the_locate_reshape_may_answer_no_position():
    """The reshape is held to ``LOCATE_SCHEMA``; with ``selected_pos``
    required and two numbers its only shape, a reply that names no position
    was restated as ``[0, 0]`` and committed at the block's corner."""
    from baselines.geonav.policy import LOCATE_SCHEMA
    from baselines.seam import EXTRACTION_PROMPT

    sp = LOCATE_SCHEMA["properties"]["selected_pos"]
    assert any(alt.get("type") == "null" for alt in sp.get("anyOf", [sp]))
    assert "null" in EXTRACTION_PROMPT


def test_a_locate_reply_with_no_position_commits_the_current_pose():
    """The scene graph finds nothing and the Locate prompt answers a null
    position: the episode commits where it stands, under its own tier."""
    from baselines.geonav.policy import run_episode

    canned = dict(_CANNED, geonav_chain={"operations": []}, geonav_locate={"reason": "not in view", "selected_pos": None})
    res = run_episode(_Stub(canned, []))
    assert res.commit_tier == "geonav:stop" and res.commit_label == "geonav:stop"
    assert res.stops and res.commit_xy == res.stops[-1][0]


def test_the_chain_call_sends_the_verbatim_prompt_and_reads_its_bare_array(scripted_llm):
    from baselines.geonav import prompts as P
    from baselines.geonav.policy import _operation_chain

    reply = ('```json\n[\n {"method": "get_geonode_by_name", "args": ["Davey Road"]},\n'
             ' {"method": "get_child_nodes", "kwargs": {"relation_type": "contains"}},\n'
             ' {"method": "filter_by_class", "args": ["vehicle"]}\n]\n```')
    h, sent = scripted_llm("geonav", [reply])
    chain = _operation_chain(h, "the red car on Davey Road")
    assert chain == [
        {"method": "get_geonode_by_name", "args": ["Davey Road"]},
        {"method": "get_child_nodes", "kwargs": {"relation_type": "contains"}},
        {"method": "filter_by_class", "args": ["vehicle"]},
    ]
    assert len(sent) == 1
    assert sent[0]["messages"] == [{"role": "user", "content": P.QUERY_OPERATION_CHAIN_PROMPT.format(instruction="the red car on Davey Road")}]


def test_the_extractor_schema_leaves_colour_optional_and_admits_other_attributes():
    """``LOCAL_GRAPH_PROMPT`` lists colour as optional, and upstream keeps
    every attribute a node carries."""
    from baselines.geonav.policy import GRAPH_SCHEMA

    node = GRAPH_SCHEMA["properties"]["nodes"]["items"]
    assert "color" in node["properties"] and "color" not in node["required"]
    assert node.get("additionalProperties", True) is not False


def test_each_call_is_tried_as_often_as_upstream_tries_it():
    """Upstream asks an action or Locate reply three times
    (``agent.py:1257``), the extractor twice (``llm_controller.py:64``) and
    the operation chain once; the port asked each twice."""
    from baselines.geonav.policy import run_episode

    canned = dict(_CANNED, geonav_chain={"operations": []})
    stub = _Stub(canned, [])
    run_episode(stub)
    tries = {name: kw.get("attempts", 2) for name, kw in stub.kwargs.items()}
    assert tries == {"geonav_extract": 2, "geonav_plan": 2, "geonav_action": 3, "geonav_understand": 2,
                     "geonav_chain": 1, "geonav_locate": 3}


def test_a_first_sub_goal_with_an_unknown_strategy_runs_upstreams_locate_fallback():
    """``initialize_subtask`` gives any strategy but Navigate and Search the
    Locate system prompt; ``execute_subtask`` sends it the Locate prompt on
    the raw frame without the scene-graph query; ``get_next_position``
    moves only on an exact "Locate", and ``check_subgoals`` never completes
    it. The port raised KeyError on the system prompt."""
    from baselines.geonav import prompts as P
    from baselines.geonav.policy import run_episode

    canned = dict(_CANNED, geonav_plan={"plan": "p", "sub_goals": [
        {"goal": "find the red car", "desired_state": "s", "strategy": "navigate"}]})
    stub = _Stub(canned, [])
    res = run_episode(stub)
    assert stub.calls == ["geonav_extract", "geonav_plan"] + ["geonav_locate"] * 20
    assert all(m[0]["content"] == P.GOAL_DESCRIPTION_LOC for n, m in stub.sent if n == "geonav_locate")
    assert res.stops == [] and res.commit_xy == (100.0, 100.0) and res.commit_tier == "geonav:timeout"


def test_a_later_sub_goal_with_an_unknown_strategy_never_completes_and_never_moves():
    """After Navigate, a "locate" sub-goal keeps the Navigate system prompt
    (``subtask_status`` never resets), runs the Locate prompt with no
    operation chain, stays put and holds the loop to the timeout. The port
    ran the scene-graph query, flew to its node and ended the plan."""
    from baselines.geonav import prompts as P
    from baselines.geonav.policy import run_episode

    canned = dict(_CANNED, geonav_plan={"plan": "p", "sub_goals": [
        {"goal": "go", "desired_state": "s", "strategy": "Navigate"},
        {"goal": "red car parked on Davey Road", "desired_state": "s", "strategy": "locate"}]})
    stub = _Stub(canned, [])
    res = run_episode(stub)
    assert stub.calls == ["geonav_extract", "geonav_plan", "geonav_action"] + ["geonav_locate"] * 19
    assert all(m[0]["content"] == P.GOAL_DESCRIPTION_NAV for n, m in stub.sent if n == "geonav_locate")
    assert len(res.stops) == 1 and res.commit_xy == res.stops[0][0] and res.commit_tier == "geonav:timeout"


class _Scripted(_Stub):
    """A stub whose action replies are a script; ``None`` is a call whose
    every try failed (``llm_json`` raises)."""

    def __init__(self, canned: dict, actions: list) -> None:
        super().__init__(canned, [])
        self.actions = list(actions)

    def llm_json(self, messages, schema, name, **kw):
        if name == "geonav_action":
            self.calls.append(name)
            reply = self.actions.pop(0) if self.actions else {"reason": "r", "movement": "stop"}
            if reply is None:
                raise RuntimeError("geonav:geonav_action: no JSON after 3 attempts")
            return dict(reply)
        return super().llm_json(messages, schema, name, **kw)


def test_an_action_whose_every_try_failed_leaves_the_move_history_alone():
    """Upstream's ``execute_subtask`` returns the pose before
    ``get_next_position`` when no try parses (``agent.py:1274``), so the
    history keeps the last real move and the opposite-move guard reads it:
    north, a failed call, then a bare "south" stays put."""
    from baselines.geonav.policy import run_episode

    canned = dict(_CANNED,
                  geonav_extract={"target": "red car", "landmarks": ["Far"], "surroundings": []},
                  geonav_plan={"plan": "p", "sub_goals": [{"goal": "go", "desired_state": "s", "strategy": "Navigate"}]})
    stub = _Scripted(canned, [{"reason": "r", "movement": "north"}, None, {"reason": "r", "movement": "south"}])
    res = run_episode(stub)
    assert res.stops == [((100.0, 152.5), 125.0)]


def test_a_chain_op_of_any_shape_is_absorbed_the_way_upstreams_query_absorbs_it():
    """Upstream hands the chain to ``recursive_query`` as parsed; a
    ``kwargs`` that is not an object or an ``args`` that is not a list
    raises inside its try blocks, which keep the ladder's fallback (every
    node, or the geo nodes) or answer no node. Never a crashed episode."""
    from baselines.geonav.policy import _operation_chain
    from baselines.geonav.scene_graph import recursive_query

    g = KnowledgeGraph()
    g.add_geo_node(_lm("Davey Road", 0.0, 0.0))
    g.add_object_node_with_attrs((5.0, 0.0), {"obj_class": "vehicle", "confidence": 1.0})
    every, geo = sorted(g.nodes), ["landmark_Davey Road"]
    cases = [
        ([{"method": "filter_by_class", "args": ["vehicle"], "kwargs": []}], every),
        ([{"method": "filter_by_class", "args": ["vehicle"], "kwargs": ["x"]}], every),
        ([{"method": "filter_by_class", "args": 5}], every),
        ([{"method": "get_geonode_by_name", "args": 5}], every),
        ([{"method": "get_child_nodes", "kwargs": "contains"}], geo),
        ([{"method": "get_child_nodes", "kwargs": "relation_type"}], []),
        ([{"method": "get_child_nodes", "kwargs": 7}], []),
    ]
    for ops, want in cases:
        h = SimpleNamespace(llm_json=lambda *a, _o=ops, **k: {"operations": _o})
        chain = _operation_chain(h, "goal")
        assert sorted(n.id for n in recursive_query(QueryEngine(g), chain)) == want, ops
    assert _operation_chain(SimpleNamespace(llm_json=lambda *a, **k: {"operations": 5}), "goal") == []
