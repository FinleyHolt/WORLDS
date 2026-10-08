"""A policy behind the seam lands the harness's own row.

The comparison between a baseline and the headline arm stands on the seam
being the only thing that differs: the replay, the commit stamp the readers
score, and the row keys are the harness's. A stub policy that returns two
stops and a commit must therefore come back as a scored row whose ``pred_xy``
is that commit, whose ``commit_path`` names the policy's tier, and whose
metrics carry the policy's own numbers under its name.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

import baselines.seam as seam
from baselines.seam import BaselineResult, Landmark, _extract_json, _landmarks_from_rows, endpoint_base_url, landmark_distance, match_landmarks, run_baseline_episode
from benchmarks.citynav.run import record
from worlds.perception.concepts import ReasonerUnionConceptProvider


def _install_stub_policy(monkeypatch, result: BaselineResult) -> None:
    pkg = types.ModuleType("baselines.stub")
    pkg.__path__ = []  # a package, so the dotted import resolves
    mod = types.ModuleType("baselines.stub.policy")
    mod.run_episode = lambda harness: result
    monkeypatch.setitem(sys.modules, "baselines.stub", pkg)
    monkeypatch.setitem(sys.modules, "baselines.stub.policy", mod)


def _no_segmenter(monkeypatch) -> None:
    """The segmenter the seam builds, with no server behind it."""
    monkeypatch.setattr(seam, "make_perception", lambda cfg: SimpleNamespace(
        concept_provider=ReasonerUnionConceptProvider(),
        detect=lambda obs: [],
    ))


_EPISODE = SimpleNamespace(
    episode_id="unit::1#0",
    map_name="unit_block_0",
    description="the car by the depot",
    start_xy=(0.0, 0.0),
    target_xy=(0.0, 100.0),
    start_heading_deg=0.0,
)
_ASSETS = SimpleNamespace(
    bounds=SimpleNamespace(x_min=-500.0, y_min=-500.0, x_max=500.0, y_max=500.0),
    cell_size_m=2.0,
    grid_shape=(500, 500),
    base_features={"prior": []},
)


def test_a_stub_policy_lands_a_scored_row_with_its_commit_stamped(tmp_path, monkeypatch, replay_cfg):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    _no_segmenter(monkeypatch)
    _install_stub_policy(
        monkeypatch,
        BaselineResult(
            stops=[((0.0, 60.0), 50.0), ((0.0, 120.0), 50.0)],
            commit_xy=(0.0, 100.0),
            commit_label="stub_object",
            commit_tier="stub:tier",
        )
    )
    replay_cfg.policy = "stub"
    snapshots = []
    finish = seam.finish_episode

    def finish_and_keep_the_snapshot(**kw):
        snapshots.append(kw["state"].belief_snapshot)
        return finish(**kw)

    monkeypatch.setattr(seam, "finish_episode", finish_and_keep_the_snapshot)
    rec = run_baseline_episode(
        cfg=replay_cfg,
        episode=_EPISODE,
        assets=_ASSETS,
        graph=SimpleNamespace(nodes={}),
        start_alt_m=50.0,
        ground_z_m=0.0,
    )

    # The ring scored the pose the replay actually reached, and the commit
    # (the predicted goal) is inside it too.
    assert rec["metrics"]["SR"] == 1 and rec["metrics"]["sr_pred"] == 1
    assert rec["metrics"]["steps_taken"] > 0
    # The start pose, then one visited pose per replayed action: the replay
    # owns the trajectory.
    assert rec["visited_xy"][0] == [0.0, 0.0]
    assert len(rec["visited_xy"]) == rec["metrics"]["steps_taken"] + 1
    # The readers stamp commit_path off the decision the seam wrote.
    assert record.read_commit(tmp_path) == ("stub_object", "stub:tier")
    assert (tmp_path / "stub").is_dir()
    # The snapshot carries the one field the replay and the epilogue read.
    assert [vars(s) for s in snapshots] == [{"confirmed_target_xy": (0.0, 100.0)}]


def test_an_episode_without_its_workdir_refuses_before_it_writes(tmp_path, monkeypatch, replay_cfg):
    """The runner sets ``SEARCH_COMPILE_WORKDIR`` before every episode; a
    seam called without one raises, and lands nothing in the cwd."""
    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)
    monkeypatch.chdir(tmp_path)
    _no_segmenter(monkeypatch)
    _install_stub_policy(monkeypatch, BaselineResult(stops=[], commit_xy=None, commit_label="x", commit_tier="stub:tier"))
    replay_cfg.policy = "stub"
    with pytest.raises(KeyError, match="SEARCH_COMPILE_WORKDIR"):
        run_baseline_episode(cfg=replay_cfg, episode=_EPISODE, assets=_ASSETS, graph=SimpleNamespace(nodes={}),
                             start_alt_m=50.0, ground_z_m=0.0)
    assert list(tmp_path.iterdir()) == []


def test_the_seam_posts_where_discovery_normalised_the_serve(monkeypatch, served):
    """The seam's URL is the installed spec's, the ``/v1`` root discovery
    probed (every worker the runner spawns installs it), not the raw
    ``SEARCH_REASONER_URL`` nor a stale env copy; with no spec installed it
    raises rather than post to a guess."""
    from worlds.llm import endpoint_spec

    monkeypatch.setenv("SEARCH_REASONER_URL", "http://serve.example:8001")
    monkeypatch.setenv("LLM_BASE_URL", "http://stale.example:9/v1")
    served("http://serve.example:8001")
    assert endpoint_base_url() == "http://serve.example:8001/v1"
    served(None)
    with pytest.raises(endpoint_spec.EndpointDiscoveryError):
        endpoint_base_url()


def _lm(name, contour):
    return Landmark(name=name, contour=contour, centroid=(sum(p[0] for p in contour) / len(contour), sum(p[1] for p in contour) / len(contour)), tags={})


def test_landmarks_match_on_their_distinctive_words():
    """Whole-name similarity sent "Helmore building" to Mumford Building on the
    first audit; the shared generic word carried the match."""
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    prior = [_lm("Mumford Building", sq), _lm("Helmore Building", sq), _lm("Willmore Road", sq), _lm("Science Centre", sq)]
    got = [lm.name for lm in match_landmarks(["Helmore building", "Willmore road", "Music Therapy Centre", "OCR building"], prior)]
    assert got == ["Helmore Building", "Willmore Road"]


def test_a_tie_on_the_distinctive_word_is_broken_by_the_whole_name():
    """The second audit: "Grafton Street" went to Grafton Centre and
    "Staffordshire Street" to Staffordshire Gardens, both alphabetically first
    on a tied token; a one-letter shared token matched F.Hinds; an all-generic
    landmark name ("Hall") matched "small building"."""
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    prior = [_lm(n, sq) for n in ["Grafton Centre", "Grafton Street", "Staffordshire Gardens", "Staffordshire Street",
                                  "F.Hinds", "Cambridge Magistrates Courts", "Hall", "Petty Cury"]]
    got = [lm.name for lm in match_landmarks(
        ["Grafton Street", "Staffordshire Street", "Great Court F", "tennis courts", "small building", "Petty Cury street"], prior)]
    assert got == ["Grafton Street", "Staffordshire Street", "Petty Cury"]


def test_landmark_distance_reads_the_area_not_the_centroid():
    street = _lm("Long Street", [(0, 0), (1000, 0), (1000, 6), (0, 6)])
    assert landmark_distance(street, (900.0, 3.0)) == 0.0
    assert abs(landmark_distance(street, (900.0, 20.0)) - 14.0) < 1e-6


def test_the_json_object_is_read_out_of_prose_or_a_fence():
    assert _extract_json('thinking... ```json\n{"verdict": "move", "n": 2}\n``` trailing') == {"verdict": "move", "n": 2}
    assert _extract_json('Here is my answer: {"a": [1, 2], "b": {"c": "x"}} and a tail {') == {"a": [1, 2], "b": {"c": "x"}}
    assert _extract_json("no json here") is None


def test_the_last_object_with_every_required_key_is_the_answer():
    """A format template echoed ahead of the answer carries the same keys;
    reading the first object moved the drone by the template's
    "Move [northwest|...]"."""
    req = ("reason", "movement")
    echo = ('Format: {"reason": "Explain your reasoning here", "movement": "Move [northwest|northeast|north]"}\n'
            'Answer: {"reason": "landmark NE", "movement": "Move northeast"}')
    assert _extract_json(echo, req) == {"reason": "landmark NE", "movement": "Move northeast"}
    # An object without the keys is prose, wherever it sits.
    assert _extract_json('```json\n{"reason": "r", "movement": "Move east"}\n``` aside {"note": 1}', req)["movement"] == "Move east"
    assert _extract_json('{"note": 1}', req) is None


def test_upstreams_comment_and_trailing_comma_cleanups_run_before_the_reshape():
    """Upstream's parsers strip ``//`` comments (the chain prompt's own
    examples carry them) and trailing commas; a reply with either went to
    the reasoning-off reshape here."""
    assert _extract_json('```json\n{"reason": "go", "movement": "Move north",}\n```', ("reason", "movement")) == {
        "reason": "go", "movement": "Move north"}
    assert _extract_json('```json\n{"reason": "go", // why\n "movement": "Move east"}\n```', ("reason", "movement")) == {
        "reason": "go", "movement": "Move east"}
    chain = '[\n {"method": "get_geonode_by_name", "args": [""]},  // all\n {"method": "filter_by_class", "args": ["building"]},\n]'
    assert _extract_json(chain, ("operations",), array_key="operations") == {"operations": [
        {"method": "get_geonode_by_name", "args": [""]}, {"method": "filter_by_class", "args": ["building"]}]}
    # Valid JSON is read as written: a URL's "//" is no comment.
    assert _extract_json('{"src": "http://x.org/a", "n": 1}', ("src",)) == {"src": "http://x.org/a", "n": 1}


def test_the_reshape_reads_the_tail_of_a_long_answer(scripted_llm):
    """The answer comes last; the reshape read the first 12,000 characters."""
    h, sent = scripted_llm("visa", ["draft " * 3000 + "FINAL: pick mark three.", '{"pick": 3}'])
    schema = {"type": "object", "properties": {"pick": {"type": "integer"}}, "required": ["pick"]}

    assert h.llm_json([{"role": "user", "content": "which?"}], schema, "pick") == {"pick": 3}
    assert "FINAL: pick mark three." in sent[1]["messages"][0]["content"]


@pytest.mark.parametrize("free", ["The answer is the left building.", ""])
def test_a_reshape_cut_off_after_a_draft_is_retried_never_read_as_the_draft(scripted_llm, free):
    """The grammar call's reply is read as the method's structured roles
    read theirs (``parse_structured_json``): a draft ahead of the held
    answer is cut, and a held answer cut off after a draft that decodes
    raises into the retry. Both reshape calls: after prose, and after a
    reasoning span that left no answer."""
    schema = {"type": "object", "properties": {"pick": {"type": "integer"}}, "required": ["pick"]}
    ask = [{"role": "user", "content": "which?"}]
    h, _ = scripted_llm("visa", [free, '{"pick": 1}{"pick": 3}'])
    assert h.llm_json(ask, schema, "pick") == {"pick": 3}
    h, sent = scripted_llm("visa", [free, '{"pick": 1}{"pi', free, '{"pick": 1}{"pick": 3'])
    with pytest.raises(RuntimeError, match="no JSON after 2 attempts"):
        h.llm_json(ask, schema, "pick")
    assert len(sent) == 4


def test_a_street_is_widened_to_its_carriageway_from_its_tags():
    """A 6 m ribbon never contained a parked car; CityRefer's road landmarks
    were the paved surface. Width tag first, lanes next, then the class."""
    line = [[0.0, 0.0], [100.0, 0.0]]
    rows = [
        {"name": "Tagged Road", "world_contour": line, "highway": "residential", "width": "12", "category": "roads"},
        {"name": "Lanes Road", "world_contour": line, "highway": "residential", "lanes": "4", "category": "roads"},
        {"name": "Plain Road", "world_contour": line, "highway": "residential", "category": "roads"},
        {"name": "Foot Path", "world_contour": line, "highway": "footway", "category": "roads"},
    ]
    by = {lm.name: lm for lm in _landmarks_from_rows(rows)}
    assert landmark_distance(by["Tagged Road"], (50.0, 5.9)) == 0.0
    assert landmark_distance(by["Lanes Road"], (50.0, 6.4)) == 0.0
    assert landmark_distance(by["Plain Road"], (50.0, 4.9)) == 0.0
    assert landmark_distance(by["Plain Road"], (50.0, 8.0)) > 2.0
    assert landmark_distance(by["Foot Path"], (50.0, 3.0)) > 0.5


def test_an_answer_that_is_not_json_is_reshaped_with_the_dial_off(scripted_llm):
    """The reshape call turns reasoning off the way every call sets its
    effort: the top-level ``reasoning_effort`` the sampling layer builds,
    which Inkling reads, over the arm's own rung. A dial nested under
    ``chat_template_kwargs`` rode beside the arm's top-level rung, and the
    reshape reasoned at the arm's effort."""
    h, sent = scripted_llm("visa", ["The answer is the left building.", '{"pick": 3}'])
    schema = {"type": "object", "properties": {"pick": {"type": "integer"}}, "required": ["pick"]}

    assert h.llm_json([{"role": "user", "content": "which?"}], schema, "pick") == {"pick": 3}
    assert sent[0]["reasoning_effort"] == "0.9"
    assert sent[1]["reasoning_effort"] == "none"
    assert all("reasoning_effort" not in kw["chat_template_kwargs"] for kw in sent)


def test_a_call_whose_prompt_asks_for_an_array_reads_the_array_under_its_key(scripted_llm):
    """GeoNav's chain prompt says "MUST return a JSON array directly, do not
    wrap"; an appended "answer with ONE JSON object" contradicted it, and a
    reply that obeyed the prompt went to the reasoning-off reshape."""
    h, sent = scripted_llm("geonav", ['```json\n[{"method": "a"}, {"method": "b"}]\n```'])
    schema = {"type": "object", "properties": {"operations": {"type": "array"}}, "required": ["operations"]}
    msgs = [{"role": "user", "content": "Return a JSON array."}]

    assert h.llm_json(msgs, schema, "chain", array_key="operations") == {"operations": [{"method": "a"}, {"method": "b"}]}
    assert len(sent) == 1 and sent[0]["messages"] == msgs


def test_the_baselines_encode_frames_at_the_examiners_jpeg_quality():
    """One JPEG quality for every frame a model reads: the Examiner's
    ``examiner_view.JPEG_QUALITY``."""
    import inspect
    import io

    import numpy as np
    from PIL import Image

    from baselines.seam import BaselineHarness
    from worlds.perception import examiner_view

    h = BaselineHarness.__new__(BaselineHarness)
    h.cfg = SimpleNamespace()
    rgb = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    want = io.BytesIO()
    Image.fromarray(rgb).save(want, format="JPEG", quality=examiner_view.JPEG_QUALITY)
    assert h.jpeg(rgb) == want.getvalue()
    assert "jpeg_quality=JPEG_QUALITY" in inspect.getsource(examiner_view.render_marked_view)


def test_a_reply_whose_reasoning_ate_the_cap_is_asked_again_with_the_dial_off(scripted_llm):
    """No answer after the reasoning span: the original messages go out
    again under the schema's grammar with reasoning off. At the arm's
    effort the re-ask, capped at the reshape's 4,096 tokens, spent that cap
    reasoning on a serve whose grammar engages after the reasoning."""
    from baselines.seam import RESHAPE_MAX_TOKENS

    h, sent = scripted_llm("visa", ["", '{"pick": 3}'])
    schema = {"type": "object", "properties": {"pick": {"type": "integer"}}, "required": ["pick"]}
    msgs = [{"role": "user", "content": "which?"}]

    assert h.llm_json(msgs, schema, "pick") == {"pick": 3}
    assert sent[1]["reasoning_effort"] == "none" and sent[1]["max_tokens"] == RESHAPE_MAX_TOKENS
    assert sent[1]["messages"] == msgs and sent[1]["response_format"]["type"] == "json_schema"
    assert h.calls[-1]["mode"] == "truncated+constrained"
