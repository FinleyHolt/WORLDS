"""Resuming a flight from a recorded compile, instead of paying for one.

Not a step of Algorithm 1: the paper's field missions (§IV, Field case
study) fly a tour compiled before takeoff, and the flight harness
(``benchmarks/flight/harness.py::FlightHarness.resume``) reaches for this
when the field has the least time and the worst link to spend on the
compile. Every compile turn already lands
``compile/turn_<NNNN>/finalized/r*.json`` beside ``tour.json``;
:func:`restore_from_workdir` reads one turn back into the loop's state as
lines 1-5 would have left it: the concept union rebuilt by the same builder
a fresh compile uses (and pushed to the segmenter), every Reasoner a fresh
compile keeps (a plan that reaches a grounded question) re-armed with its
observations and question forest, the target noun, and the instruction
marked compiled.

A rebuilt Reasoner has no round-0 transcript, and the per-stop packet never
repeats the instruction, so each is seeded with one user turn naming the
instruction and the union it committed to. A turn compiled for other words
is refused, and the in-flight commit is never restored: a resumed flight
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

    turn = _latest_restorable_turn(compile_root)
    _refuse_other_words(compile_root, turn, instruction)

    records = _turn_records(compile_root, turn)
    sam_concepts = _concept_union(records, compile_root, turn)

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

    if sam_concept_setter is not None and sam_concepts:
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


def _record_concepts(rec: dict) -> list[str]:
    """The SAM concepts a finalized record's parse tree carries, read as a
    fresh compile reads them."""
    tree = rec.get("parse_tree")
    return concept_union([tree]) if isinstance(tree, dict) else []


def _turn_records(compile_root: Path, idx: int) -> list[dict]:
    """Turn ``idx``'s finalized records, one per Reasoner; an unreadable
    one is skipped."""
    fdir = compile_root / f"turn_{idx:04d}" / "finalized"
    recs = []
    if fdir.is_dir():
        for hp in sorted(fdir.glob("r*.json")):
            try:
                recs.append(json.loads(hp.read_text()))
            except (OSError, ValueError):
                continue
    return [r for r in recs if isinstance(r, dict)]


def _restorable(records: list[dict]) -> bool:
    """A turn a fresh compile kept: a Reasoner kept, and a concept named."""
    return any(_is_alive_finalized(r) for r in records) and any(_record_concepts(r) for r in records)


def _latest_restorable_turn(compile_root: Path) -> int:
    """The highest turn that kept a Reasoner and names at least one SAM
    concept; any other turn is skipped rather than selected and then
    failing."""
    turns = sorted(
        int(m.group(1))
        for p in (compile_root.iterdir() if compile_root.is_dir() else [])
        if (m := re.match(r"turn_(\d+)$", p.name))
    )
    usable = [t for t in turns if _restorable(_turn_records(compile_root, t))]
    if not usable:
        raise FileNotFoundError(
            f"no turn under {compile_root} kept a reasoner and names "
            "restorable sam_concepts"
        )
    return usable[-1]


def _refuse_other_words(compile_root: Path, turn: int, instruction: str) -> None:
    """Raise when turn ``turn``'s ``tour.json`` records a different
    instruction: restoring it would fly the old plan under the new words,
    with ``should_compile`` declining to recompile."""
    tour_path = compile_root / f"turn_{turn:04d}" / "tour.json"
    if tour_path.is_file():
        try:
            stored = str(json.loads(tour_path.read_text()).get("operator_text") or "")
        except (OSError, ValueError):
            stored = ""
        if stored and stored.strip() != instruction.strip():
            raise ValueError(
                "resume refused: the compile under "
                f"{tour_path.parent} was made for a different instruction.\n"
                f"  on disk: {stored.strip()[:160]!r}\n"
                f"  asked  : {instruction.strip()[:160]!r}\n"
                "Recompile, or resume a workdir whose words match."
            )


def _concept_union(records: list[dict], compile_root: Path, turn: int) -> list[str]:
    """The turn's concept union, rebuilt as a fresh compile builds it: the
    segmenter's concepts."""
    union = concept_union([
        rec["parse_tree"]
        for rec in records
        if rec.get("reasoner_id") is not None and isinstance(rec.get("parse_tree"), dict)
    ])
    if not union:
        raise FileNotFoundError(
            f"turn {turn} under {compile_root} names no restorable sam_concepts"
        )
    return union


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
