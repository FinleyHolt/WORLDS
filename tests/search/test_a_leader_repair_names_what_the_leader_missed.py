"""A record_evidence leader the stop round rejects is told what it missed.

A leader is rejected for an empty ``target_fid``, a fid outside the grounded
set, or an empty ``prose_belief``. Only the second is a fid the world does not
carry; the other two are a missing field, and the [Repair] turn names that
field rather than calling a grounded fid offending.
"""

from __future__ import annotations

from worlds.search.reasoning.stop_round import _read_record_evidence

GROUNDED = {"buildings_1", "roads_0"}


class _Reasoner:
    def __init__(self) -> None:
        self.repairs: list[str] = []

    def append_repair(self, message: str) -> None:
        self.repairs.append(message)

    def revoke_last_tool_call(self, tool_call_id: str) -> bool:
        return True


def _repair(leader: dict) -> str:
    reasoner = _Reasoner()
    reply = _read_record_evidence(
        reasoner, {"leader": {"question_verdicts": [], **leader}, "rationale": "it passed"},
        call_id="c1", grounded_fids=GROUNDED, listed_fids=sorted(GROUNDED), valid_leaf_ids={"r0::q1"}, rid_tag="r0")
    assert reply is None
    (message,) = reasoner.repairs
    return message


def test_an_empty_prose_belief_is_a_missing_field():
    message = _repair({"target_fid": "buildings_1", "prose_belief": " "})
    assert "missing a required field" in message and "``prose_belief``" in message
    assert "does not carry" not in message and "Offending fids" not in message


def test_an_empty_target_fid_is_a_missing_field():
    message = _repair({"target_fid": "", "prose_belief": "the red roof"})
    assert "missing a required field" in message and "``target_fid``" in message
    assert "does not carry" not in message


def test_an_ungrounded_fid_is_one_the_world_does_not_carry():
    message = _repair({"target_fid": "buildings_9", "prose_belief": "the red roof"})
    assert "feature ids the world does not carry" in message
    assert "Offending fids: buildings_9" in message


def test_a_missing_leader_or_rationale_is_named_as_the_field():
    from worlds.search.reasoning.repair import render_repair_message
    from worlds.search.reasoning.repair_turns import (
        STOP_RECORD_EVIDENCE_POLICY,
        missing_leader_or_rationale_findings,
    )

    def render(has_rationale: bool, has_leader: bool) -> str:
        findings = missing_leader_or_rationale_findings(
            has_rationale=has_rationale, has_leader=has_leader, grounded=sorted(GROUNDED))
        return render_repair_message(policy=STOP_RECORD_EVIDENCE_POLICY, findings=findings)

    assert "record_evidence has no ``leader`` object" in render(True, False)
    assert "record_evidence has no ``rationale``" in render(False, True)
    both = render(False, False)
    assert "``leader``" in both and "``rationale``" in both and "has_leader" not in both
