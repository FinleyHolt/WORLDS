"""Per-turn compile artefacts for the parse-first reasoning engine.

Every ``WorldsCompiler.compile()`` call writes its on-disk state under
``<workdir>/compile/turn_<step_idx:04d>/`` — the per-turn artefact tree
the runtime (tour build), the dashboard, and post-mortems read. Writes
are atomic; this release ships no resume-from-checkpoint mode, so the
store is write-only at runtime.

Phase boundaries (in execution order) and the on-disk layout each one
produces:

  stage1   compile/turn_NNNN/stage1/r{i}.json
              {plan, instruction, transcript, reasoner_id, seed, parse_ms,
               error}

  segment  compile/turn_NNNN/union/result.json
              ConceptUnionResult.to_dict() (the deterministic
              class-string dedup; this is all pre-flight produces)
           compile/turn_NNNN/union/pre_segmented.npz
              packed SamDetection arrays + per-concept index. Only
              written when a pre-flight SAM pass ran (non-CityNav
              benchmarks); the CityNav default disables pre-flight
              SAM, so this file is absent and pre_segmented is None.

  ingest   (no checkpoint files of its own — when pre_segmented
            exists it is replayed deterministically against a fresh
            runtime_graph, so we avoid serializing ObjectGraph. Under
            the CityNav default pre_segmented is None and the
            ingest phase is a no-op: SAM segmentation and ObjectGraph
            ingest are flight-time only, per tour stop)

  finalize compile/turn_NNNN/finalized/r{i}.json
              per-reasoner finalized dict (program, receipt, summary,
              transcript, error, timing_ms, elapsed_s, parse_tree,
              tour_plan_observations, questions, stage2_receipt)

Live agents (``Reasoner``, ``ConceptUnionBuilder``, ``ScoutSession``)
are never serialized.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from worlds.search.parse_compile.concept_union import ConceptUnionResult
from worlds.search.parse_compile.reasoner_loop import Stage1Output

log = logging.getLogger(__name__)


def _atomic_write_json_sorted(path: Path, payload: Any) -> None:
    """Write ``payload`` as sorted, indented JSON via tmp + ``os.replace``.

    Uses ``sort_keys=True`` so checkpoint diffs are stable across runs.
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
# CheckpointStore
# ---------------------------------------------------------------------------


class CheckpointStore:
    """Read / write the per-turn checkpoint tree.

    A single instance is constructed per ``WorldsCompiler.compile()`` call
    with the workdir and the current ``step_idx`` of that compile turn.
    All writes are atomic (tmp + ``os.replace``); all reads raise
    ``FileNotFoundError`` with the producing phase named, so resume
    failures are loud.
    """

    def __init__(self, workdir: Path | None, turn_id: int) -> None:
        self._workdir = workdir
        self._turn_id = int(turn_id)

    @property
    def is_active(self) -> bool:
        """False when no workdir is configured. Writes silently no-op
        in that mode, reads raise."""
        return self._workdir is not None

    @property
    def turn_id(self) -> int:
        return self._turn_id

    def turn_root(self) -> Path:
        if self._workdir is None:
            raise RuntimeError(
                "CheckpointStore has no workdir; cannot resolve turn_root"
            )
        return self._workdir / "compile" / f"turn_{self._turn_id:04d}"

    # ---- stage1 ----

    def _stage1_path(self, reasoner_id: int) -> Path:
        return self.turn_root() / "stage1" / f"r{reasoner_id}.json"

    def write_stage1(
        self,
        stage1_outputs: dict[int, Stage1Output],
        reasoners: list[dict],
    ) -> None:
        """Snapshot every reasoner's stage1 result.

        ``reasoners`` carries the meta dict the compiler builds even for
        reasoners that failed to parse (no ``Stage1Output``); the
        per-file payload combines both so a resume can rebuild the
        ``parseable`` filter without consulting any other artefact.
        """
        if not self.is_active:
            return
        meta_by_id = {int(h["reasoner_id"]): h for h in reasoners}
        for rid, h in meta_by_id.items():
            stage1 = stage1_outputs.get(rid)
            payload: dict[str, Any] = {
                "reasoner_id": rid,
                "seed": h.get("seed"),
                "parse_ms": float(h.get("parse_ms") or 0.0),
                "error": h.get("error"),
                "parse_tree": h.get("parse_tree"),
            }
            if stage1 is not None:
                payload.update(stage1.to_checkpoint_dict())
            else:
                payload.update({"plan": None, "instruction": "", "transcript": []})
            path = self._stage1_path(rid)
            _atomic_write_json_sorted(path, payload)
            log.info(
                "[checkpoint] turn=%04d phase=stage1 wrote=%s",
                self._turn_id,
                path,
            )

    # ---- segment (union + pre_segmented) ----

    def _union_dir(self) -> Path:
        return self.turn_root() / "union"

    def write_segment(
        self,
        union_result: ConceptUnionResult,
        pre_segmented: dict[str, list] | None,
    ) -> None:
        if not self.is_active:
            return
        result_path = self._union_dir() / "result.json"
        _atomic_write_json_sorted(result_path, union_result.to_dict())
        log.info(
            "[checkpoint] turn=%04d phase=segment wrote=%s",
            self._turn_id,
            result_path,
        )
        # ``pre_segmented`` is accepted for signature stability but is
        # always ``None`` on this release (no pre-flight SAM pass).
        del pre_segmented

    # ---- specs (post-stage3) ----

    # ---- finalized (per-reasoner post-Stage-2 dict) ----

    def _finalized_path(self, reasoner_id: int) -> Path:
        return self.turn_root() / "finalized" / f"r{reasoner_id}.json"

    def write_one_finalized(self, h: dict) -> None:
        """Write a single reasoner's finalized dict.

        Greedy companion called from each Stage 2 worker so the
        dashboard can pick up per-reasoner outlines + observations
        before the broken filter + briefer run.
        """
        if not self.is_active:
            return
        rid = int(h["reasoner_id"])
        # Drop any underscore-prefixed profile-only fields like
        # ``_stage23_ms`` that the compiler drains for its timing detail.
        payload = {k: v for k, v in h.items() if not k.startswith("_")}
        json_path = self._finalized_path(rid)
        _atomic_write_json_sorted(json_path, payload)
        log.info(
            "[checkpoint] turn=%04d phase=finalize wrote=%s",
            self._turn_id,
            json_path,
        )

    # ---- dashboard reports (greedy per-reasoner projection) ----

    def _dashboard_report_path(self, reasoner_id: int) -> Path:
        return self.turn_root() / "dashboard_reports" / f"r{reasoner_id}.json"

    def write_one_dashboard_report(self, reasoner_id: int, report: dict) -> None:
        """Write the per-reasoner dashboard projection the moment the
        reasoner finalises, so the SPA can render outlines as soon
        as Stage 2 commits.

        The same projection is recomputed at briefer time and persisted
        as a one-shot ``reasoner_reports.json``; the SPA prefers that
        when present and falls back to aggregating these per-reasoner
        fragments.
        """
        if not self.is_active:
            return
        path = self._dashboard_report_path(int(reasoner_id))
        _atomic_write_json_sorted(path, report)
        log.info(
            "[checkpoint] turn=%04d phase=finalize wrote=%s",
            self._turn_id,
            path,
        )


    # ---- tour (per-turn synthesized waypoint plan, replaces b_n as the
    #          canonical compile output once the painter is sunset) ----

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
        from worlds.search.parse_compile.tour_synth import write_tour_json

        path = self._tour_path()
        write_tour_json(stops, path, header)
        log.info(
            "[checkpoint] turn=%04d phase=tour wrote=%s stops=%d",
            self._turn_id,
            path,
            len(stops),
        )


    # ---- tour previews (greedy per-reasoner tour tile) ----

    def _tour_previews_dir(self) -> Path:
        return self.turn_root() / "tour_previews"

    def write_tour_preview_header(self, header: dict) -> None:
        """Header metadata shared by every per-reasoner tour preview.

        Written once before the Stage 2/3 race starts so the SPA's
        preview-aggregator endpoint has tile_bounds + altitude +
        operator_text without needing to peek at finalized.
        """
        if not self.is_active:
            return
        path = self._tour_previews_dir() / "_header.json"
        _atomic_write_json_sorted(path, header)

    def write_one_tour_preview(self, reasoner_id: int, plan_dict: dict) -> None:
        """Per-reasoner tour tile, written as soon as the worker exits.

        ``plan_dict`` is the same shape ``per_reasoner_plans[i]``
        carries inside the final ``tour.json`` (produced by
        ``reasoner_plan_to_dict``). The SPA aggregates these into a
        partial tour payload until the tour synth writes the final
        ``tour.json``.
        """
        if not self.is_active:
            return
        path = self._tour_previews_dir() / f"r{int(reasoner_id)}.json"
        _atomic_write_json_sorted(path, plan_dict)

    # ---- profile (greedy per-phase telemetry, mirrors timing_detail) ----

    def _profile_path(self) -> Path:
        return self.turn_root() / "profile.json"

    def write_profile(self, timing_detail: dict) -> None:
        """Greedy write of the in-progress per-turn profile snapshot.

        ``timing_detail`` is the same dict that ``compile()`` returns under
        ``result["timing_detail"]``. Called after each phase finishes so a
        crash mid-compile leaves the completed phases on disk. Atomic write
        via the same helper used by every other checkpoint phase.
        """
        if not self.is_active:
            return
        _atomic_write_json_sorted(self._profile_path(), dict(timing_detail))
