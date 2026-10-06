"""A serve that refuses every connection makes the attempt infra, not a score.

When a call outlasts the transport's retries the serve is down, and the
episode never got a fair run: its row is ``status: infra`` (re-queued, out
of the denominator), never an Examiner verdict of all UNKNOWN, a Judge that
falls to its consensus, or a pre-flight abort. A compile that reports the
infrastructure (``CompileInfraError``) is infra the same way. The serve here
is a local port nothing listens on, reached through the batch loop's own
``_run_one``. Vacuity floor: the refused call is the one that made the row,
and a resume flies the episode again.
"""

from __future__ import annotations

import json
import socket
from types import SimpleNamespace

import pytest

import worlds.llm.endpoint_spec as endpoint_spec
import worlds.llm.http as http
from benchmarks.citynav import episodes as _episodes
from worlds.bench import cli
from worlds.bench import run_citynav as rc
from worlds.bench.eval import WorldBounds
from worlds.bench.flight_model import FlightModelConfig
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.search import SearchLoop
from worlds.search.llm import compactor
from worlds.search.reasoning.errors import CompileInfraError
from worlds.sws.graph.model import MapObject, ObjectGraph

_ROW = {
    "area": "birmingham", "block": "1", "descriptions": ["the red car"],
    "ann_ids": [7], "target_positions": [[0.0, 10.0, 0.0]], "trajectory": [[0.0, 0.0, 120.0]],
}
LEAF = {"id": "r0::q1", "kind": "leaf", "text": "is the roof red?"}


def _refusing_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}/v1"


def _compiled(self, **_kw):
    self.state.last_intel_text = "the red car"
    self.state.reasoner_alive_rids = {0}
    self.state.reasoner_questions = {0: [LEAF]}
    self.state.reasoner_candidates = {0: [SimpleNamespace(
        target_fid="buildings_1", rank=0, prose_belief="a red roof", question_verdicts=[],
    )]}


def _raise_infra(self, **_kw):
    raise CompileInfraError("every reasoner failed on transport", cause_tag="serve_unreachable")


def _run(tmp_path, monkeypatch, *, compile_fn, examiner: bool, judge_stub: bool):
    root = tmp_path / "run"
    root.mkdir()
    url = _refusing_url()
    # What a run resolves before its first episode: the served window, and
    # the reasoning effort every call sends. The prompt sizes need no
    # tokenizer here; every call is refused before it is read.
    monkeypatch.setattr(endpoint_spec, "_SPEC", endpoint_spec.EndpointSpec(
        base_url=url, model_id="m", max_model_len=262_144, tokenizer_name="t",
        output_reserve=40_000,
    ))
    monkeypatch.setattr(compactor, "_estimate_input_tokens", lambda messages, model, **_k: 1_000)
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    monkeypatch.setattr(http, "_back_off", lambda _delay_s, _cancel_event: None)
    monkeypatch.setenv("SEARCH_EXAMINER", "1" if examiner else "0")
    monkeypatch.setattr(rc, "_load_block_assets", lambda map_name, cell_size_m: rc.BlockAssets(
        map_name=map_name, bounds=WorldBounds(x_min=-100.0, y_min=-100.0, x_max=100.0, y_max=100.0),
        cell_size_m=2.0, scene=[], grid_shape=(100, 100), base_features={},
    ))
    node = MapObject(id="buildings_1", class_name="buildings", name=None, tags={},
                     centroid=(50, 50), bbox=(49, 49, 51, 51), cell_count=9, orientation=None)
    monkeypatch.setattr(rc, "load_graph", lambda stem: ObjectGraph(
        nodes={"buildings_1": node}, edges={}, cell_size_m=2.0))
    monkeypatch.setattr(rc, "attach_mask_cache", lambda *a, **k: None)
    monkeypatch.setattr(rc, "crop_observation", lambda *a, **k: None)
    monkeypatch.setattr(rc, "_make_perception", lambda cfg: SimpleNamespace(
        concept_provider=ReasonerUnionConceptProvider(),
        detect=lambda obs, pose_xy, instruction_hint=None: [],
    ))
    monkeypatch.setattr(SearchLoop, "update_compile", compile_fn)
    if judge_stub:
        monkeypatch.setattr(SearchLoop, "judge_tour_end", lambda self, **kw: None)
    # Every attempt flies this tour: the tour.json lands in whichever attempt
    # directory the loop mints.
    real_mint = cli.record.mint_workdir

    def _mint(out_root, episode_id):
        workdir = real_mint(out_root, episode_id)
        turn = workdir / "compile" / "turn_0000"
        turn.mkdir(parents=True)
        (turn / "tour.json").write_text(json.dumps({"stops": [
            {"stop_id": "stop_000", "pose": {"x": 0.0, "y": 0.0, "alt_m": 120.0, "heading_deg": 0.0},
             "observations": [{"target_fid": "buildings_1", "question_ids": ["r0::q1"]}]},
        ]}))
        return workdir

    monkeypatch.setattr(cli.record, "mint_workdir", _mint)
    cfg = rc.RunConfig(sensor="nadir_1008_90", flight_model=FlightModelConfig())
    cfg.perception_resume_mask_cache = False
    compiler = SimpleNamespace(workdir=None, vllm_url=url, api_key="", model="m")
    rec = cli._run_one(compiler, {"birmingham_block_1": [{}]}, cfg, root, 0, _ROW, 0, 1)
    rows = [json.loads(line) for line in
            (root / _episodes.EPISODES_JSONL).read_text().splitlines() if line.strip()]
    return rec, rows, root


@pytest.mark.parametrize("compile_fn, examiner, judge_stub, error", [
    (_compiled, True, True, "ConnectError"),
    (_compiled, False, False, "ConnectError"),
    (_raise_infra, True, True, "CompileInfraError"),
], ids=["examiner", "judge", "compile"])
def test_a_refused_serve_lands_an_infra_row_a_resume_flies_again(
    tmp_path, monkeypatch, compile_fn, examiner, judge_stub, error,
):
    rec, rows, root = _run(tmp_path, monkeypatch, compile_fn=compile_fn,
                           examiner=examiner, judge_stub=judge_stub)
    assert rec is None
    (row,) = rows
    assert row["status"] == _episodes.STATUS_INFRA and row["error"] == error
    assert cli._done_ids(root) == set()
