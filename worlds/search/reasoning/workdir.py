"""Per-turn artefacts of the pre-flight compile, written atomically under
``<workdir>/compile/turn_<step_idx:04d>/``:

  finalized/r{i}.json   one Reasoner's dict after Ground and Ask
  race.json             the Interpret and Ground-and-Ask race summaries
  tour.json             the synthesized tour (``tour_synth.write_tour_json``)

``worlds.search.feature_tour`` reads ``tour.json``; ``SearchLoop.restore_from_workdir``
reads it and ``finalized/*.json``. Live agents are never serialized.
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


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write ``payload`` at ``path`` whole or not at all (temp file, fsync,
    rename) as sorted, indented JSON. A non-finite number raises
    ``ValueError``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, default=_json_default, indent=2, sort_keys=True, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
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


class CompileWorkdir:
    """Writer of one compile turn's artefact tree."""

    def __init__(self, workdir: Path, turn_id: int) -> None:
        self._workdir = Path(workdir)
        self._turn_id = int(turn_id)

    def turn_root(self) -> Path:
        return self._workdir / "compile" / f"turn_{self._turn_id:04d}"

    # ---- finalized (per-reasoner dict after Ground and Ask) ----

    def _finalized_path(self, reasoner_id: int) -> Path:
        return self.turn_root() / "finalized" / f"r{reasoner_id}.json"

    def write_one_finalized(self, h: dict) -> None:
        """Write one Reasoner's finalized dict; underscore-prefixed keys
        (the live Reasoner, its plan) stay in memory."""
        rid = int(h["reasoner_id"])
        payload = {k: v for k, v in h.items() if not k.startswith("_")}
        json_path = self._finalized_path(rid)
        write_json_atomic(json_path, payload)
        log.info(
            "[checkpoint] turn=%04d phase=finalize wrote=%s",
            self._turn_id,
            json_path,
        )

    def write_races(self, races: dict) -> None:
        """Write the turn's ``race.py`` summaries by stage."""
        write_json_atomic(self.turn_root() / "race.json", races)

    # ---- tour ----

    def _tour_path(self) -> Path:
        return self.turn_root() / "tour.json"

    def write_tour(self, stops: list[Any], header: dict) -> None:
        """Write the turn's tour; empty ``stops`` writes the header alone."""
        from worlds.search.reasoning.tour_synth import write_tour_json

        path = self._tour_path()
        write_tour_json(stops, path, header)
        log.info(
            "[checkpoint] turn=%04d phase=tour wrote=%s stops=%d",
            self._turn_id,
            path,
            len(stops),
        )
