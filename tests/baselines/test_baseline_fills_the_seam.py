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


def test_a_stub_policy_lands_a_scored_row_with_its_commit_stamped(tmp_path, monkeypatch, replay_cfg):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    # The segmenter the seam builds, with no server behind it.
    monkeypatch.setattr(seam, "make_perception", lambda cfg: SimpleNamespace(
        concept_provider=ReasonerUnionConceptProvider(),
        detect=lambda obs, pose_xy, instruction_hint=None: [],
    ))
    _install_stub_policy(
        monkeypatch,
        BaselineResult(
            stops=[((0.0, 60.0), 50.0), ((0.0, 120.0), 50.0)],
            commit_xy=(0.0, 100.0),
            commit_label="stub_object",
            commit_tier="stub:tier",
            lock_step=1,
            extra_metrics={"marks": 3},
        )
    )
    episode = SimpleNamespace(
        episode_id="unit::1#0",
        map_name="unit_block_0",
        description="the car by the depot",
        start_xy=(0.0, 0.0),
        target_xy=(0.0, 100.0),
        start_heading_deg=0.0,
    )
    assets = SimpleNamespace(
        bounds=SimpleNamespace(x_min=-500.0, y_min=-500.0, x_max=500.0, y_max=500.0),
        cell_size_m=2.0,
        grid_shape=(500, 500),
        base_features={"prior": []},
    )
    replay_cfg.policy = "stub"
    rec = run_baseline_episode(
        cfg=replay_cfg,
        episode=episode,
        assets=assets,
        graph=SimpleNamespace(nodes={}),
        start_alt_m=50.0,
        ground_z_m=0.0,
    )

    # The commit is the row's predicted goal, and the ring scored the pose
    # the replay actually reached.
    assert rec["pred_xy"] == [0.0, 100.0]
    assert rec["metrics"]["SR"] == 1
    assert rec["metrics"]["steps_taken"] > 0
    # The start pose, then one visited pose per replayed action: the replay
    # owns the trajectory.
    assert rec["visited_xy"][0] == [0.0, 0.0]
    assert len(rec["visited_xy"]) == rec["metrics"]["steps_taken"] + 1
    # The policy's own numbers ride under its name.
    assert rec["metrics"]["stub_stops"] == 2
    assert rec["metrics"]["stub_marks"] == 3
    assert rec["metrics"]["commit_step"] == 1
    # The readers stamp commit_path off the decision the seam wrote.
    assert record.read_commit(tmp_path) == ("stub_object", "stub:tier")
    assert (tmp_path / "stub").is_dir()


def test_the_seam_posts_where_discovery_normalised_the_serve(monkeypatch):
    """The seam's URL is the installed spec's, the ``/v1`` root discovery
    probed (every worker the runner spawns installs it), not the raw
    ``SEARCH_REASONER_URL`` nor a stale env copy; with no spec installed it
    raises rather than post to a guess."""
    from worlds.llm import endpoint_spec

    monkeypatch.setenv("SEARCH_REASONER_URL", "http://serve.example:8001")
    monkeypatch.setenv("LLM_BASE_URL", "http://stale.example:9/v1")
    monkeypatch.setattr(endpoint_spec, "_SPEC", endpoint_spec.EndpointSpec(
        base_url="http://serve.example:8001/v1", model_id="inkling-small",
        max_model_len=262_144, tokenizer_name="t", output_reserve=40_000,
    ))
    assert endpoint_base_url() == "http://serve.example:8001/v1"
    monkeypatch.setattr(endpoint_spec, "_SPEC", None)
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


def test_the_first_json_object_is_read_out_of_prose_or_a_fence():
    assert _extract_json('thinking... ```json\n{"verdict": "move", "n": 2}\n``` trailing') == {"verdict": "move", "n": 2}
    assert _extract_json('Here is my answer: {"a": [1, 2], "b": {"c": "x"}} and a tail {') == {"a": [1, 2], "b": {"c": "x"}}
    assert _extract_json("no json here") is None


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


def test_an_answer_that_is_not_json_is_reshaped_with_the_dial_off(monkeypatch):
    """The reshape call turns reasoning off the way every call sets its
    effort: the top-level ``reasoning_effort`` the sampling layer builds,
    which Inkling reads, over the arm's own rung. A dial nested under
    ``chat_template_kwargs`` rode beside the arm's top-level rung, and the
    reshape reasoned at the arm's effort."""
    from baselines.seam import BaselineHarness
    import worlds.llm.http as http
    from worlds.llm import endpoint_spec

    sent: list[dict] = []
    replies = iter(["The answer is the left building.", '{"pick": 3}'])

    def fake(base_url, api_key, **kw):
        sent.append(kw)
        msg = SimpleNamespace(content=next(replies))
        usage = SimpleNamespace(reasoning_tokens=0, completion_tokens=1)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)

    monkeypatch.setattr(http, "chat_completions_raw", fake)
    monkeypatch.setattr(endpoint_spec, "_SPEC", endpoint_spec.EndpointSpec(
        base_url="http://serve.example:8001/v1", model_id="inkling-small",
        max_model_len=262_144, tokenizer_name="t", output_reserve=40_000,
    ))
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.9")
    h = BaselineHarness.__new__(BaselineHarness)
    h.policy, h.cfg = "visa", SimpleNamespace(llm_model="inkling-small")
    h.llm_calls = h.reasoning_tokens = h.extraction_calls = h.reasoning_truncated = 0
    h.calls, h.phase_s = [], {"examine": 0.0}
    schema = {"type": "object", "properties": {"pick": {"type": "integer"}}, "required": ["pick"]}

    assert h.llm_json([{"role": "user", "content": "which?"}], schema, "pick") == {"pick": 3}
    assert sent[0]["reasoning_effort"] == "0.9"
    assert sent[1]["reasoning_effort"] == "none"
    assert all("reasoning_effort" not in kw["chat_template_kwargs"] for kw in sent)
