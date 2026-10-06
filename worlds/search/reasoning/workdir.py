"""Per-turn artefacts of the pre-flight compile.

Every ``WorldsCompiler.compile()`` call writes its on-disk state under
``<workdir>/compile/turn_<step_idx:04d>/``; the per-turn artefact tree
the runtime tour build reads. These are the live compile-workdir IPC
writers: ``tour.json`` plus ``finalized/*.json``. Writes are atomic and
write-only at runtime.

The on-disk layout the runtime reads:

  finalize compile/turn_NNNN/finalized/r{i}.json
              per-reasoner finalized dict (program, receipt, summary,
              error, timing_ms, elapsed_s, parse_tree,
              tour_plan_observations, questions, tour_plan_receipt)

  race     compile/turn_NNNN/race.json
              the Interpret and Ground-and-Ask race summaries

  tour     compile/turn_NNNN/tour.json
              the per-turn synthesized waypoint plan (schema owned by
              ``tour_synth.write_tour_json``)

``tour.json`` is read back by ``worlds.search.feature_tour`` and both by
``SearchLoop.restore_from_workdir``. Live agents
(``Reasoner``, ``ConceptUnionBuilder``, the Examiner bundle) are never
serialized.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


def _atomic_write_json_sorted(path: Path, payload: Any) -> None:
    """Write ``payload`` as sorted, indented JSON via tmp + ``os.replace``.

    Uses ``sort_keys=True`` so artefact diffs are stable across runs.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, default=_json_default, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


# ---------------------------------------------------------------------------
# CompileWorkdir
# ---------------------------------------------------------------------------


class CompileWorkdir:
    """Read / write the per-turn compile-workdir artefact tree.

    A single instance is constructed per ``WorldsCompiler.compile()`` call
    with the workdir and the current ``step_idx`` of that compile turn.
    All writes are atomic (tmp + ``os.replace``); the artefacts are read
    back later by ``worlds.search.feature_tour``.
    """

    def __init__(self, workdir: Path | None, turn_id: int) -> None:
        self._workdir = workdir
        self._turn_id = int(turn_id)

    @property
    def is_active(self) -> bool:
        """False when no workdir is configured. Writes silently no-op
        in that mode."""
        return self._workdir is not None

    @property
    def turn_id(self) -> int:
        return self._turn_id

    def turn_root(self) -> Path:
        if self._workdir is None:
            raise RuntimeError(
                "CompileWorkdir has no workdir; cannot resolve turn_root"
            )
        return self._workdir / "compile" / f"turn_{self._turn_id:04d}"

    # ---- finalized (per-reasoner dict after Ground and Ask) ----

    def _finalized_path(self, reasoner_id: int) -> Path:
        return self.turn_root() / "finalized" / f"r{reasoner_id}.json"

    def write_one_finalized(self, h: dict) -> None:
        """Write a single reasoner's finalized dict, once the Ground-and-Ask
        race has ended."""
        if not self.is_active:
            return
        rid = int(h["reasoner_id"])
        # Drop any underscore-prefixed profile-only fields like
        # ``_ground_and_ask_ms`` that the compiler drains for its timing detail,
        # plus ``transcript``; no disk reader consumes it (feature_tour
        # reads only ``program``), so it is pure serialization weight.
        payload = {
            k: v
            for k, v in h.items()
            if not k.startswith("_") and k != "transcript"
        }
        json_path = self._finalized_path(rid)
        _atomic_write_json_sorted(json_path, payload)
        log.info(
            "[checkpoint] turn=%04d phase=finalize wrote=%s",
            self._turn_id,
            json_path,
        )

    def write_races(self, races: dict) -> None:
        """Write the turn's races (``race.py`` summaries by stage): the
        Reasoners each kept and cancelled, the order they finished in, and
        why it ended."""
        if not self.is_active:
            return
        _atomic_write_json_sorted(self.turn_root() / "race.json", races)

    # ---- tour ----

    def _tour_path(self) -> Path:
        return self.turn_root() / "tour.json"

    def write_tour(self, stops: list[Any], header: dict) -> None:
        """Write the per-turn synthesized tour.

        Delegates to ``tour_synth.write_tour_json`` so the schema lives in
        one place. Safe to call with an empty ``stops`` list while the
        synthesizer is a stub; the artefact still records the turn
        metadata.
        """
        if not self.is_active:
            return
        from worlds.search.reasoning.tour_synth import write_tour_json

        path = self._tour_path()
        write_tour_json(stops, path, header)
        log.info(
            "[checkpoint] turn=%04d phase=tour wrote=%s stops=%d",
            self._turn_id,
            path,
            len(stops),
        )
