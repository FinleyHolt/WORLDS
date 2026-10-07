"""A Reasoner's persistent conversation (§III-C, Algorithm 1 lines 2–3 and 10).

One :class:`Reasoner` per launched Reasoner: one message history under the
Reasoner system prompt (plus the run's sensor rig), carried from Interpret
through Ground and Ask and on through every stop round of the episode.
Stage transitions are driven entirely by the orchestrator
(``reasoner_loop``): it appends a stage packet at each transition (see
``packets.py``) and, when a reply misses the wire protocol, a deterministic
``[Repair]`` turn (see ``repair_turns.py``). The Reasoner replies through the
two step modes it shares with the Examiner (``chat_agent.ChatAgent``):

  - ``step_structured(schema)``: one structured-output reply, Interpret's
    plan and Ask's tour plan.
  - ``step_tools(tools)``: one tool-using turn, Ground's Find/Inspect loop
    and the stop round's ``record_evidence``.

The Reasoner only knows its own context; stage advancement and validation
live in the orchestrator, not in this class.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from worlds.llm.http import reasoner_timeout_s
from worlds.search.reasoning.chat_agent import ChatAgent
from worlds.search.reasoning.packets import for_arm


_REASONER_SYSTEM_PROMPT = """\
You are one of several reasoners interpreting a drone search
instruction. Each reasoner is a different reading of the same
instruction, run on its own context. Three stages: INTERPRET, GROUND
(graph lookups), then ASK (a structured tour-plan commit).
The orchestrator advances you from stage to stage: the next packet
arrives as a user turn, and a reply that misses the format a packet
asks for gets a [Repair] turn naming what to fix.

Reply in the format the current packet asks for:

  - Stage 1 (INTERPRET): one JSON object matching the requested schema.
  - Stage 2 (GROUND): tool calls in waves. Reasoning lives inside
    <think>. On the visible channel emit a parallel ``tool_calls``
    array — wave 1: every plan-determined search at once; wave 2:
    every context lookup on the returned ids at once — or, when
    ready, the terminal ``done_querying`` call. A turn that issues a
    lone call whose arguments were already knowable from your Stage-1
    plan is a wasted round-trip. Prose between tool calls is not
    required.
  - Stage 3 (ASK): one JSON object matching the requested schema,
    carrying the resolved/unresolved bindings, the question forest,
    and the observations.
  - At each stop a STOP DECISION packet is answered with
    record_evidence or a one-line text reply (carry on).

When reasoning inside <think> ... </think>, keep each thinking step to
a minimum draft of about 5 words. Reach a decision quickly. Do not
restate the plan, do not enumerate alternatives you already rejected,
do not loop. Long internal monologues hurt: every Stage-2 tool call is
on a tight latency budget, so trade off depth for speed.

Feature binding:

  - The world-state surface is one node set; each node is tagged
    ``prior`` (from the map), ``runtime`` (detected in flight), or
    ``prior_confirmed`` (a map feature the drone has looked at, its
    colour read off its footprint). At preflight every node is ``prior``. Named OSM nodes
    (a ``roads_*`` street, a ``pois_*`` shop) carry a ``name``; unnamed
    ``buildings_*`` carry the generic ``Building [<fid>]`` plus footprint
    geometry — ground them by spatial query and relation to named
    anchors, not by lexical name match.
  - Prefer binding the target to a single catalogue node found via
    spatial queries against grounded anchors (e.g. a building adjacent
    to two named roads) over binding to the pair of intersecting roads
    themselves. Roads are good anchor evidence; they are not the target
    when a building catalogue entry exists at the operator's described
    location.
  - Bind the target to a ``prior`` or ``prior_confirmed`` node when
    one exists at the described location — those carry stable footprint
    geometry the tour ⟦and examiner act|acts⟧ on. A ``runtime`` detection is
    its own row beside the map feature it sits on: when the operator's
    target is a discrete object (a car, a person, a piece of equipment)
    bind to the detection, and when it is a place or structure bind to
    the map feature. A standalone ``runtime``
    node is a valid binding when no map feature covers the referent.

At Stage 3 (ASK), every stop sees its objects straight down,
north-up: ask questions a top-down view can answer (the sensor rig
says which).
"""


def _format_sensor_system_message(description: str) -> str:
    """Return the per-run sensor-rig block appended to the constant reasoner
    system prompt. A chat template may reject requests with more than
    one ``role=system`` message ("System message must be at the
    beginning"), so this block is fused into the single system
    message at ``Reasoner`` construction time rather than appended as
    a second turn."""
    return (
        "Sensor rig (active for this run):\n"
        f"{description.strip()}\n\n"
        "When you choose `sam_concepts` in Stage 1, restrict yourself to "
        "concepts this rig can actually observe. Concepts the rig cannot "
        "see produce empty SAM responses and waste a round trip."
    )


@dataclass
class Reasoner(ChatAgent):
    """One Reasoner's persistent message history."""

    role = "reasoner"

    vllm_url: str
    model: str
    api_key: str = "EMPTY"
    timeout: float = field(default_factory=reasoner_timeout_s)
    seed: int | None = None
    reasoner_index: int | None = None
    messages: list[dict] = field(default_factory=list)
    sensor_description: str = ""
    cancel_event: threading.Event | None = None
    #: Whether the arm runs an Examiner; the system prompt promises one only then.
    examiner_enabled: bool = field(kw_only=True)

    def __post_init__(self) -> None:
        if not self.messages:
            content = for_arm(_REASONER_SYSTEM_PROMPT, self.examiner_enabled)
            if self.sensor_description.strip():
                content = (
                    content
                    + "\n\n"
                    + _format_sensor_system_message(self.sensor_description)
                )
            self.messages.append({"role": "system", "content": content})

    def step_structured(
        self, schema: dict, *, schema_name: str = "stage_output"
    ) -> dict:
        """One-shot structured-output reply against ``schema``
        (:meth:`ChatAgent.step_structured`)."""
        return super().step_structured(schema, schema_name=schema_name)

    def revoke_last_tool_call(self, tool_call_id: str) -> bool:
        """Drop the tool-result for ``tool_call_id`` and the assistant turn
        that emitted it.

        Used when the orchestrator demotes a dispatched terminal (e.g. a
        ``record_evidence`` with no rationale or no leader). Leaving the
        demoted assistant + tool pair in history keeps re-tokenising a
        call the framework already rejected and offers the model no
        error signal (the dispatch ack reads ``acknowledged: true``); a
        clean revoke is what the next ``step_tools`` should see.

        If the assistant turn carried sibling tool_calls whose results
        are still in history, rewrite it to keep those siblings instead
        of dropping the whole turn. A ``[Repair]`` turn the revoked call
        answered, left ending the history, goes with it: the caller's next
        repair replaces it rather than piling up behind it. Returns True
        when a pair was revoked, False when nothing matched.
        """
        if not tool_call_id:
            return False
        tool_idx = -1
        for i in range(len(self.messages) - 1, -1, -1):
            m = self.messages[i]
            if m.get("role") == "tool" and m.get("tool_call_id") == tool_call_id:
                tool_idx = i
                break
        if tool_idx < 0:
            return False
        asst_idx = -1
        for i in range(tool_idx - 1, -1, -1):
            m = self.messages[i]
            if m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                if tc.get("id") == tool_call_id:
                    asst_idx = i
                    break
            if asst_idx >= 0:
                break
        if asst_idx < 0:
            return False
        self.messages.pop(tool_idx)
        asst = self.messages[asst_idx]
        remaining = [
            tc for tc in (asst.get("tool_calls") or []) if tc.get("id") != tool_call_id
        ]
        if remaining:
            asst["tool_calls"] = remaining
        else:
            self.messages.pop(asst_idx)
            last = self.messages[-1]
            if (asst_idx == len(self.messages) and last.get("role") == "user"
                    and str(last.get("content")).startswith("[Repair] ")):
                self.messages.pop()
        return True
