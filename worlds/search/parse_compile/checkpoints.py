"""Per-turn run-checkpointing for the parse-first reasoning engine.

Every ``WorldsCompiler.compile()`` call partitions its on-disk state under
``<workdir>/compile/turn_<step_idx:04d>/`` so a re-run with
``--resume-from=<phase>`` can skip the expensive early phases and pick
up at the named boundary, reading prior outputs from disk instead of
re-running them.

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

Resume rules implemented by ``CheckpointStore``:

  --resume-from=stage1   no skip; full run; write all checkpoints
  --resume-from=segment  read post-stage1, run segment+ingest+...
  --resume-from=ingest   read post-stage1 + post-segment, run ingest+...

Stage 2's reasoner LLM loop is non-deterministic across vLLM calls, so
resume modes that re-run stage2 will not bit-match a prior run unless
the LLM cache (record/replay) is in the loop.

Live agents (``Reasoner``, ``ConceptUnionBuilder``, ``ScoutSession``)
are never serialized. Resume paths skip the stages that own them; if a
future phase needs a live agent, rebuild a fresh one from the saved
plan + instruction.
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

from worlds.search.io.atomic import atomic_write_npz
from worlds.search.parse_compile.concept_union import ConceptUnionResult
from worlds.search.parse_compile.reasoner_loop import Stage1Output, Stage1Stub

log = logging.getLogger(__name__)


# Phase tokens accepted by ``--resume-from``. The compiler's resume
# orchestrator branches on PHASE_ORDER.index() so the order here matters:
# every phase strictly before the requested one is skipped (its output is
# read from disk), and every phase from the requested one onward runs
# normally.
PHASE_ORDER: tuple[str, ...] = (
    "stage1",
    "segment",
    "ingest",
)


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


def _read_json(path: Path, *, phase: str) -> Any:
    if not path.is_file():
        raise FileNotFoundError(
            f"checkpoint missing: {path}; produced by phase {phase!r}"
        )
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_npz(path: Path, *, phase: str) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(
            f"checkpoint missing: {path}; produced by phase {phase!r}"
        )
    # ``allow_pickle=True`` is required because we store concept / label
    # strings as ``dtype=object`` arrays. The checkpoint files are
    # produced by this same module and consumed only by it; the trust
    # boundary is the workdir, not the file format.
    with np.load(path, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}


# ---------------------------------------------------------------------------
# SamDetection pack / unpack
# ---------------------------------------------------------------------------

# Each detection contributes one row to the flat arrays; ``concepts``
# and ``concept_offsets`` index back into
# ``dict[concept, list[SamDetection]]``.


def _pack_pre_segmented(
    pre_segmented: dict[str, list],
) -> dict[str, np.ndarray]:
    """Flatten a ``{concept: [SamDetection, ...]}`` dict into NPZ-ready arrays.

    Returned keys:
      concepts          (object) per-concept canonical names, in order
      concept_offsets   (int64) length = len(concepts) + 1; the slice
                        ``[offsets[i]:offsets[i+1]]`` of every per-row
                        array holds the detections for ``concepts[i]``
      labels            (object) per-detection label string
      scores            (float32)
      object_ids        (int64)
      bboxes            (int32) Nx4 of (r0, c0, r1, c1)
      mask_lengths      (int64) length of each detection's packed mask
      masks_packed      (uint8) concatenation of np.packbits of each
                        detection's flattened pixel_mask
      mask_shapes       (int32) Nx2 of (rows, cols) so we can reshape
                        each unpacked mask back to its crop size
    """
    concepts: list[str] = list(pre_segmented.keys())
    offsets: list[int] = [0]
    labels: list[str] = []
    scores: list[float] = []
    object_ids: list[int] = []
    bboxes: list[tuple[int, int, int, int]] = []
    mask_blobs: list[np.ndarray] = []
    mask_shapes: list[tuple[int, int]] = []

    running = 0
    for concept in concepts:
        dets = pre_segmented.get(concept) or []
        for det in dets:
            label = str(getattr(det, "label", concept))
            score = float(getattr(det, "score", 0.0))
            object_id = int(getattr(det, "object_id", 0))
            bbox = tuple(int(v) for v in getattr(det, "pixel_bbox_rcrc"))
            mask = np.asarray(getattr(det, "pixel_mask"), dtype=bool)

            labels.append(label)
            scores.append(score)
            object_ids.append(object_id)
            bboxes.append(bbox)  # type: ignore[arg-type]
            mask_shapes.append(tuple(mask.shape))  # type: ignore[arg-type]
            mask_blobs.append(np.packbits(mask.ravel()))
        running += len(dets)
        offsets.append(running)

    packed_masks = (
        np.concatenate(mask_blobs) if mask_blobs else np.zeros((0,), dtype=np.uint8)
    )
    mask_lengths = np.array([len(b) for b in mask_blobs], dtype=np.int64)

    return {
        "concepts": np.array(concepts, dtype=object),
        "concept_offsets": np.array(offsets, dtype=np.int64),
        "labels": np.array(labels, dtype=object),
        "scores": np.array(scores, dtype=np.float32),
        "object_ids": np.array(object_ids, dtype=np.int64),
        "bboxes": np.array(bboxes, dtype=np.int32).reshape(-1, 4),
        "mask_lengths": mask_lengths,
        "masks_packed": packed_masks,
        "mask_shapes": np.array(mask_shapes, dtype=np.int32).reshape(-1, 2),
    }


def _unpack_pre_segmented(arrs: dict[str, np.ndarray]) -> dict[str, list]:
    """Inverse of ``_pack_pre_segmented``. Imports SamDetection lazily so
    the checkpoints module stays importable in environments where
    ``perception`` is unavailable (e.g. unit tests for the JSON path).
    """
    from worlds.perception.sam3_1_client import SamDetection

    concepts = [str(c) for c in arrs["concepts"].tolist()]
    offsets = arrs["concept_offsets"].astype(int).tolist()
    labels = [str(label) for label in arrs["labels"].tolist()]
    scores = arrs["scores"].astype(float).tolist()
    object_ids = arrs["object_ids"].astype(int).tolist()
    bboxes = arrs["bboxes"].astype(int)
    mask_lengths = arrs["mask_lengths"].astype(int).tolist()
    mask_shapes = arrs["mask_shapes"].astype(int)
    packed = arrs["masks_packed"].astype(np.uint8)

    out: dict[str, list] = {}
    cursor = 0
    for ci, concept in enumerate(concepts):
        start = offsets[ci]
        end = offsets[ci + 1]
        dets: list = []
        for di in range(start, end):
            mlen = mask_lengths[di]
            blob = packed[cursor : cursor + mlen]
            cursor += mlen
            rows, cols = int(mask_shapes[di, 0]), int(mask_shapes[di, 1])
            unpacked = np.unpackbits(blob)[: rows * cols].reshape(rows, cols)
            mask = unpacked.astype(bool)
            r0, c0, r1, c1 = (int(v) for v in bboxes[di])
            dets.append(
                SamDetection(
                    label=labels[di],
                    score=scores[di],
                    pixel_mask=mask,
                    pixel_bbox_rcrc=(r0, c0, r1, c1),
                    object_id=object_ids[di],
                )
            )
        out[concept] = dets
    return out


# ---------------------------------------------------------------------------
# CheckpointStore
# ---------------------------------------------------------------------------


@dataclass
class Stage1Record:
    """One on-disk stage1 entry. Consumed by ``CheckpointStore.read_stage1``."""

    reasoner_id: int
    plan: dict
    instruction: str
    transcript: list[dict]
    seed: int | None
    parse_ms: float
    error: str | None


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

    def read_stage1(
        self,
    ) -> tuple[dict[int, Stage1Stub], list[dict], dict[int, Stage1Record]]:
        """Reconstruct ``(stage1_stubs_by_rid, reasoners_meta, raw_records)``.

        ``stage1_stubs_by_rid`` carries per-rid plan/instruction/transcript
        for reasoners that parsed cleanly; ``reasoners_meta`` mirrors
        the in-memory ``reasoners: list[dict]`` shape that
        ``_run_stage1_parallel`` would have returned (parseable + failed).
        """
        root = self.turn_root() / "stage1"
        if not root.is_dir():
            raise FileNotFoundError(
                f"checkpoint missing: {root}; produced by phase 'stage1'"
            )
        files = sorted(root.glob("r*.json"))
        if not files:
            raise FileNotFoundError(
                f"checkpoint missing: {root}/h*.json; produced by phase 'stage1'"
            )
        stubs: dict[int, Stage1Stub] = {}
        meta: list[dict] = []
        records: dict[int, Stage1Record] = {}
        for f in files:
            payload = _read_json(f, phase="stage1")
            rid = int(payload["reasoner_id"])
            seed = payload.get("seed")
            parse_ms = float(payload.get("parse_ms") or 0.0)
            error = payload.get("error")
            plan = payload.get("plan")
            instruction = str(payload.get("instruction") or "")
            transcript = list(payload.get("transcript") or [])
            parse_tree = payload.get("parse_tree")
            meta.append(
                {
                    "reasoner_id": rid,
                    "seed": seed,
                    "parse_tree": parse_tree,
                    "error": error,
                    "parse_ms": parse_ms,
                }
            )
            records[rid] = Stage1Record(
                reasoner_id=rid,
                plan=dict(plan or {}),
                instruction=instruction,
                transcript=transcript,
                seed=seed if isinstance(seed, int) else None,
                parse_ms=parse_ms,
                error=error,
            )
            if plan and not error:
                stubs[rid] = Stage1Stub.from_dict(
                    {
                        "plan": plan,
                        "instruction": instruction,
                        "transcript": transcript,
                    }
                )
            log.info(
                "[checkpoint] turn=%04d phase=stage1 read=%s",
                self._turn_id,
                f,
            )
        meta.sort(key=lambda h: int(h["reasoner_id"]))
        return stubs, meta, records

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
        if pre_segmented is None:
            return
        npz_path = self._union_dir() / "pre_segmented.npz"
        atomic_write_npz(npz_path, **_pack_pre_segmented(pre_segmented))
        log.info(
            "[checkpoint] turn=%04d phase=segment wrote=%s",
            self._turn_id,
            npz_path,
        )

    def read_segment(self) -> tuple[ConceptUnionResult, dict[str, list]]:
        result_path = self._union_dir() / "result.json"
        npz_path = self._union_dir() / "pre_segmented.npz"
        union_result = ConceptUnionResult.from_dict(
            _read_json(result_path, phase="segment")
        )
        pre_segmented = _unpack_pre_segmented(_read_npz(npz_path, phase="segment"))
        log.info(
            "[checkpoint] turn=%04d phase=segment read=%s",
            self._turn_id,
            result_path,
        )
        log.info(
            "[checkpoint] turn=%04d phase=segment read=%s",
            self._turn_id,
            npz_path,
        )
        return union_result, pre_segmented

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


def normalize_resume_from(value: str | None) -> str | None:
    """Validate the ``--resume-from`` CLI value against ``PHASE_ORDER``.

    Returns ``None`` (no resume) when the input is ``None`` or
    ``"stage1"`` since both produce a full run. Raises ``ValueError``
    on unknown phases.
    """
    if value is None:
        return None
    v = value.strip().lower()
    if v in ("", "stage1", "none"):
        return None
    if v not in PHASE_ORDER:
        raise ValueError(
            f"invalid --resume-from {value!r}; allowed: {list(PHASE_ORDER)}"
        )
    return v


def should_skip(phase: str, resume_from: str | None) -> bool:
    """True when ``phase`` should be skipped under ``resume_from``.

    A phase is skipped iff the resume target is strictly later in
    ``PHASE_ORDER``. ``resume_from is None`` always returns False.
    """
    if resume_from is None:
        return False
    try:
        return PHASE_ORDER.index(phase) < PHASE_ORDER.index(resume_from)
    except ValueError as e:
        raise ValueError(f"unknown phase {phase!r}") from e
