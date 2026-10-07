"""An Examiner's verdict reaches the Reasoners and the Judge whole.

What the Examiner commits at a stop (its passed, failed and unknown
predicates, its confidence, its reasoning and the mark it names) is served
to the Reasoners in the stop's packet, under the observation it answers, and
to the Judge at tour end in RUNTIME EXAMINER VERDICTS, with the stop, the
question ids, the required predicates and how many tool turns and views the
Examiner had. A refuted predicate is served as refuted, never dropped. Read
off the requests to the loopback serve, the stop's frame folded through the
loop's own perception step.
"""

from __future__ import annotations

from tests.wire import answer, grade_stop, map_object, perceive_stop, reasoner_record
from worlds.search.feature_tour import TourViewpoint

RED = "Is the roof red?"
TALL = "Is it taller than its neighbours?"
LEAVES = [{"id": "r0::q1", "kind": "leaf", "text": RED, "referent_fid": "buildings_0"},
          {"id": "r0::q2", "kind": "leaf", "text": TALL, "referent_fid": "buildings_0"}]
ASKED = {"target_fid": "buildings_0", "question_ids": ["r0::q1", "r0::q2"]}


def test_a_verdict_reaches_the_stop_packet_and_the_judge_whole(engine):
    loop = engine([map_object("buildings_0", (50, 50), half=4)],
                  reasoners=[reasoner_record(0, target_noun="building", questions=LEAVES,
                                             observations=[ASKED])],
                  instruction="the tall building with the red roof")
    serve = engine.serve
    serve.commit_fid = "buildings_0"
    serve.script["verdict"] = lambda body: answer({
        "reasoning": "the roof reads grey; its height cannot be told from above",
        "predicates_passed": [], "predicates_failed": [RED], "predicates_unknown": [TALL],
        "confidence": 0.35, "satisfying_fid": "buildings_0"})

    perceive_stop(loop, 0, [], center_xy=(100.0, 100.0), half_m=50.0, tile=engine.tile)
    grade_stop(loop, TourViewpoint(fid="stop_000", xy=(101.0, 101.0), observations=(ASKED,)), workdir=engine.workdir, step_idx=0)

    (packet,) = serve.user_texts("stop_round")
    served = packet.split("target=buildings_0", 1)[1]
    assert "  verdict_confidence=0.35\n  satisfying_fid=buildings_0 (the examiner names" in served
    assert f"  predicates_passed: []\n  predicates_failed:\n    - {RED}\n  predicates_unknown:\n    - {TALL}\n" in served
    assert "  examiner_reasoning: the roof reads grey; its height cannot be told from above" in served

    loop.judge_tour_end(workdir=engine.workdir, operator_intel="the tall building with the red roof")
    judged = serve.user_texts("judge")[0]
    block = judged.split("RUNTIME EXAMINER VERDICTS (tour-stop candidate checks):\n", 1)[1].split("\n\n", 1)[0]
    assert len(serve.bodies("examine")) == 1  # one tool turn: it finished grading at once
    assert block.splitlines() == [
        "  candidate buildings_0 @ stop_000: confidence=0.35 tool_turns=1 crops=1",
        "    question_ids: ['r0::q1', 'r0::q2']",
        "    required predicates:",
        f"      - {RED}",
        f"      - {TALL}",
        "    passed: []",
        f"    failed: ['{RED}']",
        f"    unknown: ['{TALL}']",
        "    satisfying_fid: buildings_0 (the examiner names this object as the operator's target)",
        "    reasoning: the roof reads grey; its height cannot be told from above",
    ]
