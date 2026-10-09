"""Resuming a flight from a recorded compile, instead of paying for one.

The paper's field missions (§IV, Field case study) fly a tour compiled
before takeoff, and the flight harness
(``benchmarks/flight/harness.py::FlightHarness.resume``) reaches for this
when the field has the least time and the worst link to spend on the
compile. Every compile turn already lands
``compile/turn_<NNNN>/finalized/r*.json`` beside ``tour.json``;
:func:`restore_from_workdir` reads one turn back into the loop's state as
lines 1-5 would have left it: the concept union rebuilt by the same builder
a fresh compile uses (and pushed to the segmenter), every Reasoner a fresh
compile keeps (a plan that reaches a grounded question) re-armed with its
Interpret plan, observations and question forest, the target noun, and the
instruction marked compiled.

A rebuilt Reasoner has no round-0 transcript, and the per-stop packet never
repeats the instruction, so each is seeded with one user turn naming the
instruction and the union it committed to. The turn restored is the latest
one compiled for the asked instruction, so a mission revised in flight
resumes under its original words at the turn compiled for them, and its
revision lands as a tasking again; a workdir with no turn for the asked
words is refused. The in-flight commit is never restored: a resumed flight
starts before its first stop.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from worlds.search.reasoning.compiler import _is_alive_finalized
from worlds.search.reasoning.concept_union import concept_union

log = logging.getLogger(__name__)


def restore_from_workdir(
    state: Any,
    lock: Any,
    src_workdir: Path | str,
    *,
    instruction: str,
    endpoint: Any,
    examiner_enabled: bool,
    sam_concept_setter: Callable[[list[str]], None] | None,
) -> dict:
    """Read the highest restorable compile turn of ``src_workdir`` back
    into ``state``, its Reasoners serving the ``examiner_enabled`` arm's
    text; see ``SearchLoop.restore_from_workdir``. Returns the restore's
    summary."""
    src = Path(src_workdir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"resume workdir not found: {src}")
    compile_root = src / "compile"

    turn, records, sam_concepts = _latest_restorable_turn(compile_root, instruction)

    # The Reasoners a fresh compile keeps; the Judge's floor reads their bindings.
    restored: dict[int, dict] = {
        int(rec["reasoner_id"]): dict(rec)
        for rec in records
        if isinstance(rec.get("reasoner_id"), int) and _is_alive_finalized(rec)
    }

    with lock:
        _arm_restored(
            state,
            restored,
            instruction=instruction,
            turn=turn,
            sam_concepts=sam_concepts,
            endpoint=endpoint,
            examiner_enabled=examiner_enabled,
        )

    if sam_concept_setter is not None:
        sam_concept_setter(sam_concepts)

    summary = {
        "src_workdir": str(src),
        "turn": int(turn),
        "sam_concepts": sam_concepts,
        "reasoners_armed": sorted(restored),
        "target_noun": state.last_target_noun,
        "compile_seq": int(state.compile_seq),
    }
    log.info(
        "SearchLoop.restore_from_workdir: src=%s turn=%d sam_concepts=%d "
        "reasoners_armed=%d target=%r",
        src, turn, len(sam_concepts), len(restored), summary["target_noun"],
    )
    return summary


def _turn_records(compile_root: Path, idx: int) -> list[dict]:
    """Turn ``idx``'s finalized records, one per Reasoner; an unreadable
    one is skipped."""
    recs = []
    for hp in sorted((compile_root / f"turn_{idx:04d}" / "finalized").glob("r*.json")):
        try:
            recs.append(json.loads(hp.read_text()))
        except (OSError, ValueError):
            continue
    return [r for r in recs if isinstance(r, dict)]


def _concept_union(records: list[dict]) -> list[str]:
    """The turn's concept union, as a fresh compile builds it: every
    Reasoner's parsed Interpret, armed or not."""
    return concept_union([
        rec["parse_tree"] for rec in records
        if rec.get("reasoner_id") is not None and isinstance(rec.get("parse_tree"), dict)
    ])


def _latest_restorable_turn(compile_root: Path, instruction: str) -> tuple[int, list[dict], list[str]]:
    """The highest turn compiled for ``instruction`` that kept a Reasoner
    and whose concept union, rebuilt as a fresh compile builds it, names at
    least one SAM concept: the turn, its records and that union. A turn
    compiled for other words is skipped, and when only such turns are
    restorable the resume is refused: restoring one would fly its plan
    under ``instruction``, with ``should_compile`` declining to recompile."""
    turns = sorted(
        int(m.group(1))
        for p in (compile_root.iterdir() if compile_root.is_dir() else [])
        if (m := re.match(r"turn_(\d+)$", p.name))
    )
    other: tuple[int, str] | None = None
    for turn in reversed(turns):
        records = _turn_records(compile_root, turn)
        union = _concept_union(records)
        if not (union and any(_is_alive_finalized(r) for r in records)):
            continue
        words = _turn_words(compile_root, turn)
        if words and words != instruction.strip():
            other = other or (turn, words)
            continue
        return turn, records, union
    if other is not None:
        raise ValueError(
            "resume refused: the latest compile under "
            f"{compile_root / f'turn_{other[0]:04d}'} was made for a different instruction, "
            "and no turn for the asked one.\n"
            f"  on disk: {other[1][:160]!r}\n"
            f"  asked  : {instruction.strip()[:160]!r}\n"
            "Recompile, or resume with the instruction a turn was compiled for."
        )
    raise FileNotFoundError(
        f"no turn under {compile_root} kept a reasoner and names "
        "restorable sam_concepts"
    )


def _turn_words(compile_root: Path, turn: int) -> str:
    """The instruction turn ``turn``'s ``tour.json`` records; empty when it
    records none."""
    try:
        doc = json.loads((compile_root / f"turn_{turn:04d}" / "tour.json").read_text())
    except (OSError, ValueError):
        return ""
    return str(doc.get("operator_text") or "").strip()


def _arm_restored(
    state: Any,
    restored: dict[int, dict],
    *,
    instruction: str,
    turn: int,
    sam_concepts: list[str],
    endpoint: Any,
    examiner_enabled: bool,
) -> None:
    """Arm the restored Reasoners on the state, as a compile would have.
    Caller holds the lock."""
    from worlds.search.compile_turn import arm, record_target
    from worlds.search.reasoning.reasoner_agent import Reasoner

    s = state
    s.last_intel_text = instruction
    s.sam_concepts = list(sam_concepts)
    s.compile_seq = max(int(s.compile_seq), int(turn) + 1)

    # The round-0 transcript is not on disk and stop packets never repeat
    # the instruction, so each Reasoner is seeded with it (module docstring).
    lineup: dict[int, tuple[Any, dict]] = {}
    for rid, d in restored.items():
        seed = d.get("seed")
        reasoner = Reasoner(
            vllm_url=endpoint.vllm_url,
            model=endpoint.model,
            api_key=endpoint.api_key,
            seed=int(seed) if isinstance(seed, int) else None,
            reasoner_index=int(rid),
            sensor_description=endpoint.sensor_description,
            examiner_enabled=examiner_enabled,
        )
        reasoner.append_user(
            "RESUMED MISSION CONTEXT -- you already completed the "
            "pre-takeoff planning round of this search. Continue from "
            "here: the drone is now flying the tour you planned, and each "
            "following packet is one stop.\n\n"
            "--- Operator instruction ---\n"
            f"{instruction.strip()}\n\n"
            "--- The concept union the segmenter is prompted with ---\n"
            f"sam_concepts: {', '.join(sam_concepts)}"
        )
        lineup[rid] = (reasoner, d)
    arm(s, lineup, alive_rids=set(restored))

    # The target noun from the lowest id's receipt (``compiler._best_record``).
    if restored:
        record_target(s, restored[min(restored)].get("receipt"))
