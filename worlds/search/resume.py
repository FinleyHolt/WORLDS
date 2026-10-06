"""Resuming a flight from a recorded compile, instead of paying for one.

Not a step of Algorithm 1: the paper's field missions (§IV, Field case
study) fly a tour compiled before takeoff, and the flight harness
(``benchmarks/flight/harness.py::FlightHarness.resume``) reaches for this
when the field has the least time and the worst link to spend on the
compile. Every compile turn already lands
``compile/turn_<NNNN>/finalized/r*.json`` beside ``tour.json``;
:func:`restore_from_workdir` reads one turn back into the loop's state as
lines 1-5 would have left it: the concept union rebuilt by the same builder
a fresh compile uses (and pushed to the segmenter), every Reasoner that
proposed a concept re-armed with its observations and question forest, the
target noun, and the instruction marked compiled.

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

log = logging.getLogger(__name__)


def restore_from_workdir(
    state: Any,
    lock: Any,
    src_workdir: Path | str,
    *,
    instruction: str,
    turn: int | None,
    endpoint: Any,
    sam_concept_setter: Callable[[list[str]], None] | None,
) -> dict:
    """Read compile turn ``turn`` (default: the highest restorable one) of
    ``src_workdir`` back into ``state``; see
    ``SearchLoop.restore_from_workdir``. Returns the restore's summary."""
    src = Path(src_workdir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"resume workdir not found: {src}")
    compile_root = src / "compile"

    if turn is None:
        turn = _latest_restorable_turn(compile_root)
    _refuse_other_words(compile_root, turn, instruction)

    records = _turn_records(compile_root, turn)
    sam_concepts, union_specs = _concept_union(records, compile_root, turn)

    # Restore the reasoners, not only their concepts. The Judge grounds a
    # commit on an ALIVE reasoner's binding candidates; a restore that
    # rehydrated the union alone left none armed, and the flight reached
    # the stop, segmented correctly and then ended with no commit.
    restored: dict[int, dict] = {}
    for rec in records:
        rid = rec.get("reasoner_id")
        if not isinstance(rid, int) or rec.get("canceled") or rec.get("error"):
            continue
        if _record_concepts(rec):
            restored[int(rid)] = dict(rec)

    with lock:
        _arm_restored(
            state,
            restored,
            instruction=instruction,
            turn=turn,
            sam_concepts=sam_concepts,
            union_specs=union_specs,
            endpoint=endpoint,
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


def _record_concepts(rec: dict) -> list:
    """The role-tagged SAM concepts a finalized record carries."""
    if not isinstance(rec, dict):
        return []
    tree = rec.get("parse_tree")
    raw = (tree or {}).get("sam_concepts") if isinstance(tree, dict) else None
    out = []
    for c in raw or []:
        if isinstance(c, dict) and str(c.get("class") or "").strip():
            out.append((str(c["class"]).strip(), str(c.get("role") or "target")))
    return out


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


def _latest_restorable_turn(compile_root: Path) -> int:
    """The highest turn with a record that names at least one SAM concept; a
    turn whose records name none is skipped rather than selected and then
    failing."""
    turns = sorted(
        int(m.group(1))
        for p in (compile_root.iterdir() if compile_root.is_dir() else [])
        if (m := re.match(r"turn_(\d+)$", p.name))
    )
    usable = [t for t in turns if any(_record_concepts(r) for r in _turn_records(compile_root, t))]
    if not usable:
        raise FileNotFoundError(
            f"no turn under {compile_root} carries a finalized reasoner "
            "with restorable sam_concepts"
        )
    return usable[-1]


def _refuse_other_words(compile_root: Path, turn: int, instruction: str) -> None:
    """Raise when turn ``turn`` was compiled for a different instruction.

    The compile on disk was made FOR an instruction, and tour.json
    records it. Restoring a compile that belongs to DIFFERENT words is
    the one failure this must not have: the union, the target spec and
    the reasoners would all be the old intent, and last_intel_text is
    then set to the NEW words, so should_compile declines to recompile
    and the mission flies the old plan under the new instruction with
    nothing raising. A wording changed between preflight and flight is
    exactly when a resume is reached for, so it is checked here.
    """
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


def _concept_union(
    records: list[dict], compile_root: Path, turn: int
) -> tuple[list[str], list[dict]]:
    """The turn's concept union, rebuilt by the builder a fresh compile
    uses: the segmenter's concepts and the role-tagged specs."""
    from worlds.search.reasoning.concept_union import ConceptUnionBuilder

    proposals: dict = {}
    for rec in records:
        rid = rec.get("reasoner_id")
        specs = _record_concepts(rec)
        if rid is not None and specs:
            proposals[str(rid)] = specs
    if not proposals:
        raise FileNotFoundError(
            f"turn {turn} under {compile_root} names no restorable sam_concepts"
        )

    result = ConceptUnionBuilder().build(proposals)
    sam_concepts = [str(c) for c in result.union if str(c).strip()]
    union_specs = [
        {"class": str(spec.get("class") or ""),
         "roles": [str(r) for r in (spec.get("roles") or [])]}
        for spec in (result.union_specs or [])
        if isinstance(spec, dict) and spec.get("class")
    ]
    return sam_concepts, union_specs


def _arm_restored(
    state: Any,
    restored: dict[int, dict],
    *,
    instruction: str,
    turn: int,
    sam_concepts: list[str],
    union_specs: list[dict],
    endpoint: Any,
) -> None:
    """Arm the restored Reasoners on the state, as a compile would have.
    Caller holds the lock."""
    from worlds.perception.target_spec import TargetSpec
    from worlds.search.reasoning.reasoner_agent import Reasoner

    s = state
    s.last_intel_text = instruction
    s.compile_seq = max(int(s.compile_seq), int(turn) + 1)
    s.reasoner_finalized = restored
    s.reasoner_alive_rids = set(restored)
    s.reasoner_observations = {
        rid: [dict(o) for o in (d.get("tour_plan_observations") or [])
              if isinstance(o, dict)]
        for rid, d in restored.items()
    }
    s.reasoner_questions = {
        rid: [dict(q) for q in (d.get("questions") or []) if isinstance(q, dict)]
        for rid, d in restored.items()
    }

    # The per-stop packet is thin and never re-pushes the operator
    # instruction: it lives on the round-0 transcript, which is not on
    # disk. A bare rebuilt reasoner would be cue-blind, so each is
    # seeded with the instruction and its own committed intel.
    s.reasoners = {}
    s.reasoner_status = {}
    s.reasoner_stop_history = {}
    for rid, d in restored.items():
        seed = d.get("seed")
        reasoner = Reasoner(
            vllm_url=endpoint.vllm_url,
            model=endpoint.model,
            api_key=endpoint.api_key,
            seed=int(seed) if isinstance(seed, int) else None,
            reasoner_index=int(rid),
            sensor_description=getattr(endpoint, "sensor_description", ""),
        )
        reasoner.append_user(
            "RESUMED MISSION CONTEXT -- you already completed the "
            "pre-takeoff planning round of this search; that transcript "
            "is summarized below. Continue from here: the drone is now "
            "flying the tour you planned, and each following packet is "
            "one stop.\n\n"
            "--- Operator instruction ---\n"
            f"{instruction.strip()}\n\n"
            "--- Your committed mission intel ---\n"
            f"sam_concepts: {', '.join(sam_concepts)}"
        )
        s.reasoners[rid] = reasoner
        s.reasoner_status[rid] = "alive"
        s.reasoner_stop_history[rid] = []

    # The target noun the compile's receipt would have named, read the
    # way the target spec reads it: the Judge's parser decomposition
    # and the pre-flight candidates key on it.
    parsed = next((d.get("parse_tree") for d in restored.values()
                   if isinstance(d.get("parse_tree"), dict)), {})
    s.last_target_noun = TargetSpec.from_parser_output(
        parsed, raw_instruction=instruction,
        union_concepts=union_specs or None,
    ).target_noun or None
