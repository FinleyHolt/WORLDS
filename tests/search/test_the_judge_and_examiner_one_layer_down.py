"""The Judge and the Examiner, called directly, with only the transport scripted.

One layer below their call sites (``SearchLoop.judge_tour_end`` and
``advance_at_stop_prep``): ``judge.run_judge`` and
``examiner_agent.score_one_candidate_vlm`` run their own repair turns, schema
choice, parsing and fallbacks over a scripted ``chat_completions_raw``, so
what is pinned is what each does with what the serve answers.

The Judge: a parseable commit is returned as the Judge's; a non-JSON answer
gets repair turns and is answered when one parses; eight that never parse
are no answer (``None``), which ``judge_tour_end`` routes to the constrained
re-judge and, when that fails too, to the rank-0 consensus; a request the
serve refuses is no answer; a serve that is down raises, so the episode is
infrastructure's. The Examiner: its confidence is clamped to [0, 1], a
verdict step that does not parse or is refused is the defensive verdict
(every predicate unknown, zero confidence), and a transport fault raises.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

import worlds.search.reasoning.examiner_agent as ex
import worlds.search.reasoning.chat_agent as chat_agent
import worlds.search.reasoning.reasoner_agent as reasoner_agent
from worlds.llm.http import _RawResponse, reasoner_timeout_s
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.llm import compactor
from worlds.search.llm.tools import ToolContext
from worlds.search.reasoning import judge
from worlds.search.reasoning.judge import JudgeBlocks
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph

QUESTION = "is the roof red?"


def _reply(content: str = "", tool_calls: list | None = None) -> _RawResponse:
    return _RawResponse({
        "choices": [{"message": {"content": content, "tool_calls": tool_calls or []},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    })


def _status(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://serve.invalid/v1/chat/completions")
    return httpx.HTTPStatusError(str(code), request=request, response=httpx.Response(code, request=request))


class _Transport:
    """A scripted ``chat_completions_raw``: each call takes the next answer
    (a reply, or an exception to raise); every request body is kept."""

    def __init__(self, answers) -> None:
        self.answers = list(answers)
        self.bodies: list[dict] = []

    def __call__(self, _url, _key, **body):
        self.bodies.append(body)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, BaseException):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def _prompts_fit(monkeypatch, served_spec):
    """The spec a run installs at startup is installed, every prompt here
    fits its window (the sizing is the compactor's own test's subject, not
    this file's), and every call sends the control's reasoning effort, as a
    loaded run config exports it."""
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    monkeypatch.setattr(compactor, "estimate_input_tokens", lambda messages, model, **_k: 1_000)


# ---------------------------------------------------------------------------
# The Judge
# ---------------------------------------------------------------------------


def _blocks() -> JudgeBlocks:
    c = lambda fid, rank: {"target_fid": fid, "rank": rank, "question_verdicts": []}  # noqa: E731
    return JudgeBlocks(operator_intel="the red roof", reasoners_reading={}, neighbours_block="",
                       alive_reasoner_candidates={0: [c("buildings_1", 0)], 1: [c("buildings_1", 0)],
                                                  2: [c("buildings_2", 0)]}, examiner_enabled=True)


def _run_judge(monkeypatch, answers, **kw):
    transport = _Transport(answers)
    monkeypatch.setattr(reasoner_agent, "chat_completions_raw", transport)
    args = dict(allow_extension=True, extensions_so_far=0, max_extensions=2)
    args.update(kw)
    decision = judge.run_judge(blocks=_blocks(), vllm_url="u", api_key="k", model="m", **args)
    return decision, transport


COMMIT = json.dumps({"terminal": "submit_final_target", "target_fid": "buildings_2",
                     "rationale": "red roof, north lot"})


def test_a_commit_is_the_judges(monkeypatch):
    decision, transport = _run_judge(monkeypatch, [_reply(COMMIT)])
    assert decision == {"terminal": "submit_final_target", "target_fid": "buildings_2",
                        "rationale": "red roof, north lot"}
    (body,) = transport.bodies
    schema = body["response_format"]["json_schema"]
    assert schema["name"] == "judge_decision"
    assert schema["schema"]["properties"]["terminal"]["enum"] == ["submit_final_target", "request_second_pass"]
    assert body["messages"][0]["role"] == "system" and "the red roof" in body["messages"][1]["content"]
    assert body["timeout"] == reasoner_timeout_s()  # the Judge waits as long as a Reasoner


def test_a_commit_after_a_leaked_think_block_is_the_judges_at_once(monkeypatch):
    """The serve leaks its think block into the content on a share of
    structured calls; the Judge reads the object after it, as every other
    structured step does, without a repair turn."""
    decision, transport = _run_judge(monkeypatch, [_reply(f"<think>red roof, north</think>\n{COMMIT}")])
    assert decision["target_fid"] == "buildings_2" and len(transport.bodies) == 1


def test_an_answer_that_does_not_parse_gets_repair_turns(monkeypatch):
    decision, transport = _run_judge(monkeypatch, [_reply("the north lot, I think"), _reply(COMMIT)])
    assert decision["target_fid"] == "buildings_2"
    assert len(transport.bodies) == 2
    assert transport.bodies[1]["messages"][-1]["role"] == "user"  # the repair turn


def test_eight_unparseable_answers_are_no_answer(monkeypatch):
    decision, transport = _run_judge(monkeypatch, [_reply("no json here")])
    assert decision is None and len(transport.bodies) == 8


@pytest.mark.parametrize("reply, allow", [
    ({"terminal": "request_second_pass", "target_fid": "buildings_2", "rationale": "r",
      "viewpoints_to_revisit": []}, False),
    ({"terminal": "ask_the_operator", "target_fid": "buildings_2", "rationale": "r"}, True),
])
def test_a_terminal_the_schema_did_not_offer_is_no_answer(monkeypatch, reply, allow):
    decision, _ = _run_judge(monkeypatch, [_reply(json.dumps(reply))], allow_extension=allow)
    assert decision is None


def test_a_request_for_another_pass_carries_its_objects(monkeypatch):
    reply = {"terminal": "request_second_pass", "target_fid": "buildings_1", "rationale": "unseen",
             "viewpoints_to_revisit": [{"target_fid": "buildings_2"}], "reason": "look again"}
    decision, _ = _run_judge(monkeypatch, [_reply(json.dumps(reply))])
    assert decision == {"terminal": "request_second_pass", "target_fid": "buildings_1",
                        "rationale": "unseen", "viewpoints_to_revisit": [{"target_fid": "buildings_2"}],
                        "reason": "look again"}


def test_a_constrained_rejudge_with_nothing_groundable_is_the_plain_forced_schema():
    assert judge.build_forced_commit_schema([]) is judge._DECISION_SCHEMA_FORCED
    assert judge.build_forced_commit_schema(["", None]) is judge._DECISION_SCHEMA_FORCED


def test_the_constrained_rejudge_closes_target_fid_to_the_groundable(monkeypatch):
    _, transport = _run_judge(monkeypatch, [_reply(COMMIT)],
                              forced_target_enum=["buildings_2", "buildings_1", ""])
    schema = transport.bodies[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["terminal"]["enum"] == ["submit_final_target"]
    assert schema["properties"]["target_fid"]["enum"] == ["buildings_1", "buildings_2"]


def test_a_request_the_serve_refuses_is_no_answer(monkeypatch):
    decision, transport = _run_judge(monkeypatch, [_status(400)])
    assert decision is None and len(transport.bodies) == 1


@pytest.mark.parametrize("fault", [
    httpx.ConnectError("Connection refused"), _status(500), _status(503), _status(429),
], ids=["refused", "500", "503", "rate_limited"])
def test_a_serve_that_is_down_raises(monkeypatch, fault):
    with pytest.raises(type(fault)):
        _run_judge(monkeypatch, [fault])


def _building(fid: str, col: int) -> MapObject:
    return MapObject(id=fid, class_name="buildings", name=None, tags={}, centroid=(10, col),
                     bbox=(9, col - 1, 11, col + 1), cell_count=9, orientation=None)


def _loop() -> SearchLoop:
    graph = ObjectGraph(nodes={"buildings_1": _building("buildings_1", 10),
                               "buildings_2": _building("buildings_2", 20)}, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=50, width=50, cell_size_m=2.0))
    loop = SearchLoop(SearchLoopConfig(), world, ortho_ground_z_m=0.0, tile_origin_xy=(0.0, 0.0), tile_name="t",
                      base_features={}, compiler=SimpleNamespace(vllm_url="u", api_key="", model="m"))
    loop.start(graph=graph)
    belief = lambda fid, rank: SimpleNamespace(target_fid=fid, rank=rank, prose_belief="p",  # noqa: E731
                                               question_verdicts=[])
    loop.state.reasoner_alive_rids = {0, 1}
    loop.state.reasoner_candidates = {0: [belief("buildings_1", 0), belief("buildings_2", 1)],
                                      1: [belief("buildings_1", 0)]}
    return loop


def _constrained(body: dict) -> bool:
    return "enum" in body["response_format"]["json_schema"]["schema"]["properties"]["target_fid"]


@pytest.mark.parametrize("rejudge, fid, path, calls", [
    ("buildings_2", "buildings_2", "judge_unanswered:reasoned_constrained", (8, 1)),
    (None, "buildings_1", "judge_unanswered:rank0_consensus", (8, 8)),
], ids=["the_rejudge_answers", "both_fail"])
def test_no_judge_answer_routes_to_the_constrained_rejudge_then_the_consensus(
    tmp_path, monkeypatch, rejudge, fid, path, calls,
):
    """Through ``judge_tour_end``: the unconstrained Judge never parses; the
    re-judge, its target closed to the groundable fids, answers (it names
    rank 1, which no consensus would) or does not, and then the consensus of
    the Reasoners' rank 0 commits."""
    bodies: list[dict] = []

    def transport(_url, _key, **body):
        bodies.append(body)
        if _constrained(body) and rejudge is not None:
            return _reply(json.dumps({"terminal": "submit_final_target", "target_fid": rejudge,
                                      "rationale": "the re-judge's pick"}))
        return _reply("the one with the red roof")

    monkeypatch.setattr(reasoner_agent, "chat_completions_raw", transport)
    loop = _loop()
    decision = loop.judge_tour_end(operator_intel="the red roof", workdir=tmp_path)
    assert (decision["target_fid"], decision["commit_path"]) == (fid, path)
    assert (sum(not _constrained(b) for b in bodies), sum(_constrained(b) for b in bodies)) == calls
    assert loop.snapshot().locked_detection_id == fid


# ---------------------------------------------------------------------------
# The Examiner
# ---------------------------------------------------------------------------


def _bundle() -> ex.ExaminerBundle:
    return ex.ExaminerBundle(operator_intel="the red roof", candidate_fid="buildings_1",
                             required_predicates=[QUESTION],
                             crops=[("candidate=buildings_1", b"\xff\xd8\xff\xe0jpeg")])


def _ctx() -> ToolContext:
    return ToolContext(grid_shape=(10, 10), cell_size_m=2.0, tile_name="t::one-layer-down",
                       graph=ObjectGraph(nodes={}, edges={}, cell_size_m=2.0))


def _done() -> _RawResponse:
    return _reply(tool_calls=[{"id": "1", "type": "function",
                               "function": {"name": "done_grading", "arguments": "{}"}}])


def _verdict(**over) -> _RawResponse:
    v = {"reasoning": "red", "predicates_passed": [QUESTION], "predicates_failed": [],
         "predicates_unknown": [], "confidence": 0.8, "satisfying_fid": None}
    v.update(over)
    return _reply(json.dumps(v))


def _examine(monkeypatch, answers):
    transport = _Transport(answers)
    monkeypatch.setattr(chat_agent, "chat_completions_raw", transport)
    verdict = ex.score_one_candidate_vlm(bundle=_bundle(), ctx=_ctx(), model="m", vllm_url="u", api_key="EMPTY", timeout=60.0)
    return verdict, transport


@pytest.mark.parametrize("confidence, want", [
    (1.7, 1.0), (-0.3, 0.0), (0.42, 0.42), ("high", 0.0), (None, 0.0),
])
def test_the_examiners_confidence_is_clamped_to_the_unit_interval(monkeypatch, confidence, want):
    verdict, transport = _examine(monkeypatch, [_done(), _verdict(confidence=confidence)])
    assert verdict.confidence == want
    assert verdict.predicates_passed == [QUESTION] and verdict.n_tool_turns == 1
    tools_body, verdict_body = transport.bodies
    assert {t["function"]["name"] for t in tools_body["tools"]} >= {"done_grading", "search_features"}
    assert any(p.get("type") == "image_url" for p in tools_body["messages"][1]["content"])
    assert verdict_body["response_format"]["json_schema"]["name"] == "examiner_verdict"


@pytest.mark.parametrize("answer", [_reply("not a verdict"), _reply(""), _status(400)],
                         ids=["unparseable", "empty", "refused"])
def test_a_verdict_step_that_fails_is_the_defensive_verdict(monkeypatch, answer):
    verdict, _ = _examine(monkeypatch, [_done(), answer])
    assert (verdict.predicates_passed, verdict.predicates_unknown, verdict.confidence) == ([], [QUESTION], 0.0)
    assert verdict.reasoning == "(defensive fallback: verdict missing or unparseable)" and verdict.n_tool_turns == 1


@pytest.mark.parametrize("fault", [httpx.ConnectError("Connection refused"), _status(502)],
                         ids=["refused", "5xx"])
@pytest.mark.parametrize("at", ["tool_turn", "verdict"])
def test_a_transport_fault_raises_out_of_the_examiner(monkeypatch, fault, at):
    answers = [fault] if at == "tool_turn" else [_done(), fault]
    with pytest.raises(type(fault)):
        _examine(monkeypatch, answers)
