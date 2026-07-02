"""Per-episode belief state machine.

Wraps ``WorldsCompiler`` with the surrounding orchestration that the
benchmark previously did inline: graph upsert, scout subagent + target
lock, per-frame lock refresh, paint-layer TTL + orchestrator subagent,
target-evidence assembly, perception_update wiring, parse-compile call,
and the per-turn artefact build (target spec, resolved features,
reasoner threads, committed detected ids).

Two-phase ``update`` so the recorder can write its early-step snapshot
between perception and compile:

  1. ``update_perception(detections, ...)`` runs phases that do not need
     a fresh compile output: graph upsert, scout, lock refresh, paint
     TTL, target-evidence assembly, ``perception_update``.
  2. ``update_compile(...)`` runs the parse-compile pass and the per-turn
     artefacts that depend on its receipt.

Both phases mutate internal state. ``snapshot()`` returns the current
view at any point.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from worlds.search.compile_info import CompileTurnResult, build_compile_info
from worlds.search.evidence import EvidenceItem
from worlds.search.parse_compile.compiler import WorldsCompiler
from worlds.search.parse_compile.errors import CompileInfraError
from worlds.search.world_state_ingest_client import IngestServerError
from worlds.search.pose import RobotPose
from worlds.search.protocol import CompilerInput
from worlds.search.unresolved import UnresolvedAnchor, UnresolvedAnchorQueue



_ADJUDICATOR_DISCRIMINATOR_TERMS: tuple[str, ...] = (
    "red",
    "black",
    "white",
    "gray",
    "grey",
    "bright",
    "brighter",
    "dark",
    "front",
    "behind",
    "between",
    "second",
    "third",
    "first",
    "right side",
    "left side",
    "right of",
    "left of",
    "sequence",
    "ordinal",
)


def _text_has_judge_discriminator(text: object) -> bool:
    haystack = str(text or "").lower()
    if not haystack:
        return False
    for term in _ADJUDICATOR_DISCRIMINATOR_TERMS:
        if " " in term:
            if term in haystack:
                return True
            continue
        if re.search(rf"\b{re.escape(term)}\b", haystack):
            return True
    return False


def _judge_text_is_vacuous(text: object) -> bool:
    raw = str(text or "").strip().lower()
    if not raw:
        return True
    compact = re.sub(r"[\s.。…_\\/-]+", "", raw)
    return not compact or compact in {"na", "n/a", "none", "null", "tbd", "todo"}


def _parse_bool(raw: str) -> bool:
    """Truthy parsing matching the legacy ``=="1"`` checks but a bit
    more forgiving so ``SEARCH_FOO=true`` works the way humans expect."""
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_override(envvar: str, default, parser):
    """Return ``parser(os.environ[envvar])`` if the env var is set,
    else ``default``.

    This is the single override primitive for ``SearchLoopConfig``:
    dataclass defaults are the source of truth, env vars are pure
    overrides. Use the right ``parser`` for the field type
    (``int`` / ``float`` / ``_parse_bool`` / ``str``).
    """
    raw = os.environ.get(envvar)
    if raw is None:
        return default
    return parser(raw)




log = logging.getLogger(__name__)






@dataclass
class SearchLoopConfig:
    """Knobs that previously lived as ``BELIEF_*`` env vars in the runner."""

    # Per-leaf multimodal-LLM SUBAGENT. Fires ONE MLLM call per
    # (leaf, pose) pair: each leaf in the stop's ``stop.leaves`` list
    # gets its own image (camera crop + per-leaf catalogue overlay) and
    # its own question, returning a 1-3 sentence prose answer. Per-leaf
    # observations accumulate on
    # ``_State.mllm_leaf_observations_archive`` and feed the end-of-tour
    # judge as the dominant evidence surface.
    examiner_enabled: bool = True
    examiner_overlay_style: str = "outline_number"
    examiner_jpeg_quality: int = 85
    examiner_detail: str = "high"
    examiner_timeout_s: float = 120.0
    # End-of-tour judge: cap on the number of
    # ``request_second_pass`` returns tolerated before the next call
    # uses the forced-commit tool surface (``submit_final_target``
    # only). Each ``request_second_pass`` extends the tour with the
    # judge's free-form viewpoints; once this cap is reached
    # the next judge_tour_end call must commit a target.
    judge_max_extensions: int = 2
    # Tool-turn ceiling per reasoner-agent stop round. Each call to
    # ``advance_reasoner_one_round`` iterates ``step_tools`` at most this
    # many times before short-circuiting to ``CarryOnReply``. Sized for
    # 2-3 graph lookups + one terminal commit.
    agent_max_tool_turns_per_stop: int = 6
    # Runtime examiner fan-out per tour stop. Each observation has an
    # independent examiner transcript; run them concurrently and fold
    # results back into memory in observation order.
    runtime_examiner_max_concurrent: int = 3
    # Sensor footprint radius (m) used by belief geometry and reach
    # queries. Replaces the legacy ``scout_radius_m`` knob.
    perception_radius_m: float = 150.0
    # Camera mount angles for per-frame detection poses.
    # Defaults match the canonical fixed-nadir DJI O4 Air Pro mount used
    # in v1 (90 deg pitch = straight down, 0 deg roll). Override via
    # ``SEARCH_DETECTION_CAMERA_PITCH_DEG`` /
    # ``SEARCH_DETECTION_CAMERA_ROLL_DEG`` if a configurable mount lands.
    detection_camera_pitch_deg: float = 90.0
    detection_camera_roll_deg: float = 0.0
    # planner commit predicate (PR2): drone fires a planner-side
    # descend_and_land when the belief peak has been observed enough
    # and the drone has dwelt near it without a scout lock. Mirrors the
    # ViSA-style commit pathway from the lit review.
    commit_observed_mass_fraction_threshold: float = 0.60
    commit_dwell_ticks_threshold: int = 20
    commit_scout_evidence_threshold: int = 2
    commit_dwell_radius_m: float = 50.0
    commit_examiner_confidence_threshold: float = 0.7
    # paint + orchestrator
    paint_decay: float = 0.97
    paint_min_alpha: float = 0.2
    # graph upsert
    belief_shrink_on_miss: bool = False
    # reasoner-thread cap (keeps history bounded on long episodes)
    thread_history_cap: int = 64
    # SAM 3.1 video occasionally reuses an integer ``sam3_1_object_id``
    # after the original physical object exits the frame. SAM 3.1 in
    # streaming mode (per-frame ``/detect`` calls) disables the
    # hotstart heuristics that suppress duplicate / unmatched tracks
    # offline, so its integer ids churn aggressively. ``_check_track_reuse``
    # ignores SAM's ids as authority and re-associates per frame by
    # world-bbox IoU against the active canonical set: a detection
    # with world-IoU >= ``canonical_id_reid_iou_threshold`` against an
    # existing canonical's last-known footprint (and a
    # class-compatible hint) inherits that canonical's UUID
    # (transparent re-id; votes preserved). Canonicals are kept until
    # an incompatible-class detection at the same world position
    # retires them (``class_conflict``) or the engine is torn down;
    # flying away from a building does not retire it.
    canonical_id_reid_iou_threshold: float = 0.3

    @classmethod
    def from_env(cls) -> "SearchLoopConfig":
        """Build a config from ``BELIEF_*`` env overrides.

        The dataclass field defaults above are the single source of
        truth for tuning knobs. ``from_env`` applies the matching env
        var only when it is set; unset env vars leave the dataclass
        default in place. This prevents the "double-default" failure
        mode where a stale literal in this method silently overrides
        a bumped field default (e.g. raising a deadline at the field
        site but forgetting to update a duplicate string here).

        Every knob goes through ``_env_override``; unset env vars
        leave the dataclass default in place.
        """
        base = cls()
        return dataclasses.replace(
            base,
            perception_radius_m=_env_override(
                "SEARCH_PERCEPTION_RADIUS_M", base.perception_radius_m, float
            ),
            detection_camera_pitch_deg=_env_override(
                "SEARCH_DETECTION_CAMERA_PITCH_DEG",
                base.detection_camera_pitch_deg,
                float,
            ),
            detection_camera_roll_deg=_env_override(
                "SEARCH_DETECTION_CAMERA_ROLL_DEG",
                base.detection_camera_roll_deg,
                float,
            ),
            paint_decay=_env_override("SEARCH_PAINT_DECAY", base.paint_decay, float),
            paint_min_alpha=_env_override(
                "SEARCH_PAINT_MIN_ALPHA", base.paint_min_alpha, float
            ),
            canonical_id_reid_iou_threshold=_env_override(
                "SEARCH_CANONICAL_ID_REID_IOU_THRESHOLD",
                base.canonical_id_reid_iou_threshold,
                float,
            ),
            judge_max_extensions=_env_override(
                "SEARCH_ADJUDICATOR_MAX_EXTENSIONS",
                base.judge_max_extensions,
                int,
            ),
            agent_max_tool_turns_per_stop=_env_override(
                "SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP",
                base.agent_max_tool_turns_per_stop,
                int,
            ),
            runtime_examiner_max_concurrent=_env_override(
                "SEARCH_VERIFIER_MAX_CONCURRENT",
                base.runtime_examiner_max_concurrent,
                int,
            ),
            examiner_enabled=_env_override(
                "SEARCH_EXAMINER",
                base.examiner_enabled,
                _parse_bool,
            ),
            examiner_overlay_style=_env_override(
                "SEARCH_MLLM_OVERLAY_STYLE",
                base.examiner_overlay_style,
                str,
            ),
            examiner_jpeg_quality=_env_override(
                "SEARCH_MLLM_JPEG_QUALITY",
                base.examiner_jpeg_quality,
                int,
            ),
            examiner_detail=_env_override(
                "SEARCH_MLLM_DETAIL",
                base.examiner_detail,
                str,
            ),
            examiner_timeout_s=_env_override(
                "SEARCH_EXAMINER_TIMEOUT_S",
                base.examiner_timeout_s,
                float,
            ),
        )


@dataclass(frozen=True)
class StopPrep:
    """Immutable per-stop prep output produced once by
    :meth:`SearchLoop.advance_at_stop_prep` and consumed by every
    per-reasoner :meth:`SearchLoop.advance_at_stop_reasoner_for_rid`
    round plus the one :meth:`SearchLoop.advance_at_stop_finalize`.

    Frozen so the producer/consumer split cannot accidentally mutate a
    stop's shared inputs. ``observations_with_verdicts`` is a list whose
    elements are only ever read downstream (never appended/mutated), so
    the list identity is safe to share across the concurrent per-rid
    consumer threads. ``ctx`` is the examiner ``ToolContext`` snapshot.
    """

    stop_id: str
    step_idx: int
    pose_xy: tuple[float, float]
    alt_m: float
    heading_deg: float
    observations_with_verdicts: list[dict]
    ctx: object


@dataclass(frozen=True)
class SearchSnapshot:
    """Read-only view consumed by the recorder, the planner, and tests.

    Fields that were once mutable lists / sets / dicts on ``EpisodeState``
    are returned as immutable tuples / frozensets to keep the snapshot
    safe to share across callers.
    """

    runtime_graph: object  # ObjectGraph
    evidence_log: tuple[EvidenceItem, ...]
    thread_history: tuple[dict, ...]
    committed_detected_ids: frozenset[str]
    last_target_noun: str | None
    last_target_habitat: str | None
    last_target_spec: object | None
    last_resolved_features: tuple[dict, ...]
    locked_detection_id: str | None
    confirmed_target_xy: tuple[float, float] | None
    lock_step: int | None
    terminate_step: int | None
    lock_lost_step: int | None
    lock_decision: dict | None
    lock_phase: str | None
    committed_descent_xy: tuple[float, float] | None
    adaptive_paint_layers: tuple[dict, ...]
    retracted_paint_ids: frozenset[str]
    last_scout_step: int
    last_orchestrator_step: int
    last_termination_step: int
    termination_decisions: tuple[dict, ...]
    lock_fired_this_step: bool
    planned_rollout_xy: tuple[tuple[float, float], ...]
    unresolved_outstanding: tuple[UnresolvedAnchor, ...]
    commit_diagnostics: dict | None
    # Monotonic counter incremented once per successful compile drain.
    # Lets event-driven consumers (e.g. the planner replan gate) tell
    # "no-op turn" from "fresh intel applied" without diffing engine
    # state.
    compile_seq: int = 0


# Lifecycle parameters for the per-track prebake attribution state machine.
# δ is the margin a competitor's per-frame score must exceed the held
# attribution's EMA-smoothed score by before counting against the streak;
# K is the consecutive-frame streak length that triggers a switch; α is
# the EMA weight on the held attribution's accumulated score
# (accumulated_score <- α * accumulated_score + (1 - α) * frame_score).
# Starting values picked from intuition; the JSONL audit
# (attribution_changes.jsonl + match_scores.jsonl) carries every
# decision so a follow-up calibration pass can fit defensible values
# from labelled ground truth without re-instrumenting.
_ATTRIBUTION_DELTA: float = 0.2  # TODO(calibrate)
_ATTRIBUTION_K: int = 3  # TODO(calibrate)
_ATTRIBUTION_ALPHA: float = 0.7  # TODO(calibrate)


@dataclass
class AttributionState:
    """One track's prebake-attribution lifecycle, owned by ``_State``.

    The matcher in ``world_state.graph.runtime`` decides per-frame which
    prebake (or prebakes, under the covers rule) a SAM mask attributes
    to and folds geometric truth onto each. This dataclass records the
    soft commitment: which prebake the track is currently "stamped as"
    and how strongly the recent frames have supported that commitment.
    The strengthen / hold / switch / detach decisions in
    :meth:`SearchLoop._apply_attribution_lifecycle` consult and update
    this state.
    """

    matched_fid: str | None = None
    last_frame_score: float = 0.0
    accumulated_score: float = 0.0
    frames_held: int = 0
    competitor_fid: str | None = None
    competitor_streak: int = 0
    competitor_accumulated: float = 0.0


@dataclass
class _State:
    """Mutable internal state. Mirrors the autonomy fields that used to
    live on ``EpisodeState``."""

    runtime_graph: object  # ObjectGraph
    evidence_log: list[EvidenceItem] = field(default_factory=list)
    unresolved_queue: UnresolvedAnchorQueue = field(
        default_factory=UnresolvedAnchorQueue
    )
    last_target_noun: str | None = None
    last_target_habitat: str | None = None
    # Last instruction string seen by ``update_compile``. Compares against
    # the next call's instruction so a recompile of the same intel can
    # cold-start (uniform prior, zeta=1) instead of fusing against its
    # own previous output, which would leak the prior turn's painter
    # shape back in as a "donut" residual.
    last_intel_text: str | None = None
    thread_history: list[dict] = field(default_factory=list)
    committed_detected_ids: set[str] = field(default_factory=set)
    planned_rollout_xy: list[tuple[float, float]] = field(default_factory=list)
    locked_detection_id: str | None = None
    confirmed_target_xy: tuple[float, float] | None = None
    lock_step: int | None = None
    terminate_step: int | None = None
    lock_lost_step: int | None = None
    lock_decision: dict | None = None
    # Post-lock state. ``lock_phase`` is None until a lock fires;
    # ``"transit_to_mask"`` while the drone flies toward the locked
    # SAM mask's projected world centroid, with a per-frame visibility
    # guard; ``"committed_descent"`` once drone XY is inside
    # ``commit_dwell_radius_m`` of the centroid, after which Z descends
    # blind. ``committed_descent_xy`` is frozen at lock-fire to the
    # mask centroid and read-only thereafter.
    lock_phase: str | None = None
    committed_descent_xy: tuple[float, float] | None = None
    termination_decisions: list[dict] = field(default_factory=list)
    last_termination_step: int = -10000
    adaptive_paint_layers: list[dict] = field(default_factory=list)
    last_scout_step: int = -10000
    last_orchestrator_step: int = -10000
    retracted_paint_ids: set[str] = field(default_factory=set)
    last_target_spec: object | None = None
    last_resolved_features: list[dict] = field(default_factory=list)
    # Reset at the start of every ``update_perception`` call.
    lock_fired_this_step: bool = False
    # Per-frame commit-predicate bookkeeping. dwell_ticks_top_cell counts
    # consecutive frames the drone has spent within commit_dwell_radius_m
    # of the current belief peak. observed_mass_observed_fraction is the
    # cumulative belief mass that has passed under at least one P_d
    # footprint. Both are used by evaluate_commit_predicate.
    dwell_ticks_top_cell: int = 0
    last_top_cell_rc: tuple[int, int] | None = None
    cumulative_observed_mask: np.ndarray | None = None
    last_commit_diagnostics: dict | None = None
    commit_step: int | None = None
    commit_decision: dict | None = None
    # Monotonic counter; bumped in ``update_compile`` after a compile
    # call returns at least one alive reasoner. Collapsed turns (no
    # alive rids, or compile raised) do not bump it.
    compile_seq: int = 0
    # Back-pressure flags. ``_active_compile`` is defense-in-depth
    # against an overlapping compile worker; the primary gate is
    # ``should_compile`` (operator-NL change), but a re-entrant call
    # that survives the runtime gate still drops here without
    # overlapping the running pass. ``_scout_in_flight`` protects scout
    # subagent calls from re-entry inside ``update_perception``.
    _active_compile: bool = False
    _last_known_detection_ids: set[str] = field(default_factory=set)
    # Per-track 3D voxel accumulator for the SAM 3.1 video adapter. Each
    # entry: ``{"voxels": (N, 3) int32, "z_min_m": float, "z_max_m": float,
    # "last_frame": int}``. Grows by frame-union (np.unique) for as long as
    # the track is alive; entries not seen for ACCUMULATOR_MAX_AGE_FRAMES
    # frames are evicted. The runtime matcher (`_find_track_3d` /
    # `_find_prebake_match_3d`) consumes the accumulated voxel set, not the
    # single-frame voxel set, so asymmetric coverage improves with time
    # as the drone observes from multiple angles.
    _track_voxel_sets: dict[str, dict] = field(default_factory=dict)
    # Per-track prebake-attribution lifecycle. Populated by
    # ``_apply_attribution_lifecycle`` after each ``upsert_tracked_detected_batch``.
    # Keyed by raw SAM track id (the same id world_state passes through
    # the upsert path); the state carries the held attribution, the EMA
    # score, the leading competitor's streak, and the prior frame's
    # folded-onto fids so revokes can be exact.
    _track_attribution: dict[str, AttributionState] = field(default_factory=dict)
    # Per-frame raw_sam_id -> detected_<N> map populated by the upsert in
    # ``_upsert_detections``. World-state's world-bbox IoU match collapses
    # cross-frame re-identifications inside ``upsert_tracked_detected`` /
    # ``upsert_detected_batch``, so this map carries only the current
    # frame's churned raw SAM ids back to the stable ``detected_<N>`` they
    # resolved to. Every downstream scout cache (votes, verdicts,
    # snapshots, dispatch count, in-flight pool keys) keys off
    # ``detected_<N>`` directly.
    _raw_to_detected: dict[str, str] = field(default_factory=dict)
    # Legacy alias kept so the broad scattering of ``_sam_to_detected``
    # reads through the engine continues to resolve cleanly. The canonical
    # UUID layer is gone, so this map is now ``detected_<N>`` -> identity.
    # Populated in ``_upsert_detections`` alongside ``_raw_to_detected``.
    _sam_to_detected: dict[str, str] = field(default_factory=dict)
    # Latest world-XY of each SAM-track id, captured during
    # ``_build_sam_delta``. ``_apply_classify_verdicts`` reads this
    # to stamp ``MaskVerdict.detection_pose.mask_world_xy`` so a
    # follow-on go-back-and-land phase has the geotag.
    _sam_to_world_xy: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Track-stability counter: how many consecutive frames each
    # ``sam3_1_<N>`` id has been visible. Bumped per visible detection
    # in ``_build_sam_delta``; entry dropped when the track disappears.
    _track_seen_count: dict[str, int] = field(default_factory=dict)
    # Per-frame SAM-track dedup mapping: raw sam_track_id -> canonical
    # sam_track_id. Multiple SAM concepts (a class plus a sub-part
    # attribute of the same class) segment the same physical object as
    # distinct tracks; the per-frame dedup pass in ``_build_sam_delta``
    # collapses near-IoU siblings of compatible class to the largest
    # mask's id. Canonicals map to themselves. Persists across frames
    # so a sibling track that briefly disappears and reappears resolves
    # straight back to the same canonical id.
    _canonical_mask_id: dict[str, str] = field(default_factory=dict)
    # Sibling SAM-track labels absorbed into each canonical id during
    # dedup. Rendered into the canonical detection's attributes as
    # ``merged_concepts`` so the scout still sees every concept the
    # mask represents.
    _canonical_merged_labels: dict[str, set[str]] = field(default_factory=dict)
    # Latest parser-resolution receipt (target_noun + clauses dict). The
    # legacy ``TargetSpec`` carries the digested view but drops fields
    # the scout reads directly (per-clause anchor strings, the
    # painter source token used). Stash the receipt verbatim so
    # ``_init_scout_session`` can populate the bundle's PARSER
    # DECOMPOSITION block from the same source ``finalized/h*.json``
    # captured.
    _last_receipt: dict | None = None
    # SAM 3.1 video reuses integer track ids when the original physical
    # object exits the frame. ``_sam_track_alias`` maps a raw
    # ``sam3_1_<N>`` id to its currently-active canonical UUID. Every
    # downstream cache (verdicts, votes, snapshots, dispatch counts,
    # in-flight pool keys) uses the canonical UUID; downstream lookups
    # go through ``_effective_track_id`` which applies the alias
    # (and mints a fresh UUID on first sighting). When SAM reuses a
    # raw id for a brand-new physical object, ``_check_track_reuse``
    # mints a fresh UUID, retires the old one, and rewrites this map.
    _sam_track_alias: dict[str, str] = field(default_factory=dict)
    # Debug-only audit map: canonical UUID -> ordered list of raw SAM
    # track ids that have ever aliased onto it. Each canonical UUID
    # represents exactly one physical object's lifetime, so in steady
    # state the list is ``[raw_id]``. Useful for human log/SPA
    # correlation; NOT consumed by any control-flow path. Bounded at
    # 20 entries per UUID (oldest evicted) so long-running tracks
    # cannot grow it unboundedly.
    _canonical_provenance: dict[str, list[str]] = field(default_factory=dict)
    # Per-active-canonical identity fingerprint captured at the previous
    # frame: ``(world_xy, class_hint_lower)``. Drives the drift /
    # class-change detection in ``_check_track_reuse``. Keyed by the
    # EFFECTIVE id (post-alias), so retiring ``sam3_1_30`` and minting
    # ``sam3_1_30_v2`` cleanly seeds a fresh entry under the new id.
    _sam_track_identity: dict[str, tuple[tuple[float, float], str]] = field(
        default_factory=dict
    )
    # Audit trail for retired canonical ids. Keyed by retired id;
    # value carries the reuse-event metadata. Bounded to the most
    # recent 64 entries so long episodes don't grow it unbounded.
    _retired_canonical_ids: dict[str, dict] = field(default_factory=dict)
    # Per-active-canonical world-frame bbox cached from the most
    # recent frame's matched detection. Tuple ``(x_min, y_min, x_max,
    # y_max)`` in metres, populated from ``det.metadata["world_bbox"]``
    # (the sam3_1 video adapter projects the four pixel-bbox corners
    # through the same nadir projection as the centroid). The
    # world-IoU re-association in ``_check_track_reuse`` matches each
    # new detection against this set; a successful match preserves
    # the canonical's accumulated state regardless of which SAM
    # integer id carries the detection.
    _sam_track_bbox_world: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict
    )
    # Per-episode examiner memory. Carries predicate confirmations,
    # refutations, and consecutive-pass counters across tour stops so
    # the examiner at stop N+k can credit predicates already confirmed
    # at stop N. Populated by ``SearchLoop.verify_arrival``;
    # reset on ``SearchLoop.start``.
    _examiner_memory: Any = None
    # Append-only serializable view of runtime examiner verdicts.
    # ``advance_at_stop`` already hands these records to the reasoners;
    # tour-end judgment reads the same evidence from here.
    _examiner_verdict_archive: list[dict] = field(default_factory=list)
    _examiner_cancel: threading.Event = field(default_factory=threading.Event)
    # ----------------------------------------------------------------
    # Persistent reasoner state (per-stop conversations).
    # ----------------------------------------------------------------
    # The Stage 2 ``Reasoner`` instance for each reasoner. Captured
    # at the end of ``update_compile`` from the compiler's finalized
    # dict (``_persistent_reasoner`` key) so per-stop rounds resume the
    # SAME conversation that ran Stage 2 (APC discount on the shared
    # prefix). Keyed by reasoner_id.
    reasoners: dict[int, Any] = field(default_factory=dict)
    # Per-reasoner status. Set to "alive" at compile-commit time
    # and stays "alive" for the whole episode: reasoners are
    # immortal across stops. ``reasoner_alive_rids`` is the
    # canonical alive-set; this dict is retained as a tombstone
    # surface for the SPA's compile-tab "status" column.
    reasoner_status: dict[int, str] = field(default_factory=dict)
    # Per-reasoner stop history. One entry per stop the reasoner has
    # already seen. Used as a defensive idempotency check so the same
    # reasoner never sees the same stop_id twice in one episode.
    reasoner_stop_history: dict[int, list[str]] = field(default_factory=dict)
    # The finalized reasoner dicts the compiler produced this turn.
    # Keyed by reasoner_id; the value is the raw finalized dict so
    # the tour-end judge's degenerate fallback can read pre-flight
    # bindings via :meth:`SearchLoop._forced_preflight_choice`.
    reasoner_finalized: dict[int, dict] = field(default_factory=dict)
    # Pre-flight broken filter: alive reasoner ids carried forward
    # into the runtime. Read by the tour-end judge and the
    # degenerate ``_forced_preflight_choice`` fallback. Broken
    # reasoners are not entered here.
    reasoner_alive_rids: set[int] = field(default_factory=set)
    # Per-reasoner observation list authored at Stage 2. Initialised
    # from each finalized's ``tour_plan_observations`` at compile
    # commit; read-only thereafter. The tour is immutable mid-flight:
    # the tour-end judge may request second-pass viewpoints via
    # :func:`tour_synth.synthesize_extension`, which appends new stops
    # without mutating this dict.
    reasoner_observations: dict[int, list[dict]] = field(default_factory=dict)
    # Per-reasoner CURRENT ranked candidate list. Overwritten per stop
    # by every ``record_evidence`` reply; carry-on leaves the prior list
    # in place. Read by the tour-end judge. Each value is a list
    # of :class:`parse_compile.reasoner_loop.CandidateBelief`.
    reasoner_candidates: dict[int, list[Any]] = field(default_factory=dict)
    # Number of ``request_second_pass`` returns the tour-end judge
    # has emitted this episode. Bumped by
    # :meth:`SearchLoop.judge_tour_end`. Once this reaches
    # ``cfg.judge_max_extensions`` the next judge call uses
    # the forced-commit tool surface (``submit_final_target`` only).
    judge_extension_count: int = 0
    # Most recent ``request_second_pass`` payload (``viewpoints_to_revisit``,
    # ``reason``, ``round``). Set inside :meth:`SearchLoop.judge_tour_end`
    # when the judge requests an extension; consumed by the next round's
    # per-stop reasoner packets so reasoners see the judge's feedback
    # alongside the new stops. Cleared back to ``None`` on
    # ``submit_final_target`` / ``already_committed``.
    judge_last_extension: dict | None = None
    # Monotonic counter for stop-round artefacts under
    # ``compile/turn_<NNNN>/stop_<NNN>/verdict.json``. Bumped once per
    # ``advance_at_stop`` call. Reset at compile-commit so each new
    # compile turn restarts the numbering.
    stop_round_seq: int = 0
    # Last step_idx an advance_at_stop call observed. Used by the
    # new-detection collector to scope ``new_detections`` to the
    # interval since the previous stop.
    last_stop_round_step_idx: int = -1
    # Per-wedge RGB sensor frames captured during the most recent
    # ``update_perception`` call. Referenced (not copied) so the next
    # tick's call overwrites cheaply. Entries may be ``None`` for wedges
    # whose adapter did not render an RGB frame (e.g. synthetic
    # perception backends). The VL examiner reads these to build
    # per-observation crops; text-mode examiner ignores them.
    last_sensor_frames_rgb: list[np.ndarray | None] | None = None
    # Per-detection pixel masks keyed by the runtime-graph ``detected_<N>``
    # id, with the wedge index that produced the mask. ``mask`` is a
    # boolean H x W array in the same image space as
    # ``last_sensor_frames_rgb[wedge_idx]``.
    last_detection_pixel_masks: dict[str, dict[str, Any]] = field(default_factory=dict)
    # ``step_idx`` of the most recent ``update_perception`` call that
    # populated the frame / mask cache. ``verify_arrival`` compares
    # against the examiner's ``frame_idx`` to drop stale crops.
    last_perception_step_idx: int | None = None
    # Per-leaf MLLM SUBAGENT observations captured during the gimbal
    # sweep at each tour stop. Keyed by ``(stop_id, leaf_id)`` and
    # appended-to by ``record_mllm_leaf_observation``; drained as
    # memory evidence in ``verify_arrival`` and cleared per-stop when
    # ``advance_at_stop`` finishes. Each entry is the serialisable dict
    # form produced by
    # :func:`worlds.search.parse_compile.examiner.observation_to_dict`.
    mllm_leaf_observations: dict[tuple[str, str], list[dict]] = field(
        default_factory=dict
    )
    # Persistent archive of every per-leaf MLLM observation the
    # episode has produced. ``mllm_leaf_observations`` above is
    # drained per stop by ``verify_arrival``. This archive grows
    # monotonically and is the source the tour-end judge reads.
    # Each entry is the serialisable dict from
    # ``worlds.search.parse_compile.examiner.observation_to_dict``.
    mllm_leaf_observations_archive: list[dict] = field(default_factory=list)
    # Per-reasoner Question forest authored at Stage 2 and frozen
    # for the runtime. Keyed by ``reasoner_index -> list[Question]``.
    # Ids are reasoner-prefixed (``r{i}::``) so the runtime addresses
    # every node globally. The sweep and the per-stop decision packet
    # resolve leaves through this index.
    reasoner_questions: dict[int, list[dict]] = field(default_factory=dict)
    # Per-reasoner leaf verdicts keyed by leaf question_id. Inner
    # structure: ``reasoner_index -> candidate_fid -> list[judgment]``
    # where each judgment is one ``submit_high_level_scores`` entry
    # (question_id, candidate_fid, verdict, evidence,
    # contributing_atomic_ids, contributing_sweep_ids) plus a
    # ``stop_id`` and ``source="agent"`` the orchestrator stamps at
    # record time. Pairs the agent had no evidence for are absent
    # (no neutral filler). The end-of-tour judge reads the
    # reasoner's ranked candidate lists for this surface.
    reasoner_question_scores: dict[int, dict[str, list[dict]]] = field(
        default_factory=dict
    )
    # Cross-pollination sweep records produced after each MLLM examiner
    # call by ``cross_pollinate.cross_pollinate_evidence``. Each record
    # carries (stop_id, frame_idx, candidate_fid, question_id,
    # question_text, parent_id, attribute_axis, referent_fid,
    # match_score, visibility, evidence_summary, evidence_mask_fids,
    # source="sweep"). Grows monotonically; the next stop's
    # reasoner-agent decision packet renders sweep rows alongside
    # MLLM rows when both reference the same leaf question.
    cross_pollinate_records: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Per-stop reply serialisation for the SPA + post-mortem audit trail.
# ---------------------------------------------------------------------------


def _stop_reply_to_dict(reply: Any) -> dict:
    """Serialise one :class:`AgentReply` for persistence + the SPA."""
    from worlds.search.parse_compile.reasoner_loop import (
        CarryOnReply,
        RecordEvidenceReply,
    )

    if isinstance(reply, RecordEvidenceReply):
        return {
            "kind": "record_evidence",
            "rationale": reply.rationale,
            "candidates": [_candidate_belief_to_dict(c) for c in reply.candidates],
        }
    if isinstance(reply, CarryOnReply):
        return {"kind": "carry_on", "note": reply.note}
    return {"kind": "unknown", "repr": repr(reply)}


def _preflight_candidates_to_dicts(finalized: Any, target_noun: str) -> list[dict]:
    """Project a reasoner's preflight receipt target binding into the
    judge candidate-dict shape.

    Used as the fallback for an alive reasoner that committed no
    runtime ``record_evidence`` (carry_on only). The reasoner agent
    still produced a justified ranking at resolution time; surfacing it
    lets the judge reason over that agent ranking instead of
    seeing nothing for the reasoner. ``rank`` mirrors the receipt
    list order (index 0 = the agent's best); ``prose_belief`` carries
    the per-candidate resolution ``reason``; ``source`` marks the
    block as preflight so the judge prompt labels it.
    """
    if not isinstance(finalized, dict):
        return []
    receipt = finalized.get("stage2_receipt") or finalized.get("receipt") or {}
    if not isinstance(receipt, dict):
        return []
    bindings = receipt.get("bindings") or receipt.get("resolved_bindings") or []
    if not isinstance(bindings, list):
        return []
    want = (target_noun or "").strip().casefold()
    chosen: dict | None = None
    fallback_any: dict | None = None
    for b in bindings:
        if not isinstance(b, dict):
            continue
        cands = b.get("candidates")
        if not isinstance(cands, list) or not cands:
            continue
        # Remember the first binding that carries candidates regardless of
        # status, so a reasoner whose bindings never got marked
        # "resolved" still surfaces its pre-flight potential targets to
        # the judge and the commit floor.
        if fallback_any is None:
            fallback_any = b
        if b.get("status") != "resolved":
            continue
        name = str(b.get("name") or "").strip().casefold()
        if want and name == want:
            chosen = b
            break
        if chosen is None:
            chosen = b
    if chosen is None:
        chosen = fallback_any
    if chosen is None:
        return []
    binding_reason = str(chosen.get("reason") or "").strip()
    out: list[dict] = []
    for rank, c in enumerate(chosen.get("candidates") or []):
        if not isinstance(c, dict):
            continue
        fid = c.get("feature_id")
        if not isinstance(fid, str) or not fid.strip():
            continue
        cand_reason = str(c.get("reason") or "").strip()
        out.append(
            {
                "target_fid": fid.strip(),
                "rank": rank,
                "prose_belief": cand_reason or binding_reason,
                "question_verdicts": [],
                "co_equal_with_prev": bool(c.get("co_equal_with_prev", False)),
                "source": "preflight_resolution",
            }
        )
    return out


def _candidate_belief_to_dict(c: Any) -> dict:
    """Serialise a CandidateBelief for persistence + the SPA + the
    judge's prompt block. Single source of truth so the shape
    matches every consumer.
    """
    return {
        "target_fid": c.target_fid,
        "rank": int(c.rank),
        "prose_belief": c.prose_belief,
        "question_verdicts": [
            {
                "question_id": v.question_id,
                "verdict": v.verdict,
                "evidence": v.evidence,
                "contributing_atomic_ids": list(v.contributing_atomic_ids),
                "contributing_sweep_ids": list(v.contributing_sweep_ids),
            }
            for v in c.question_verdicts
        ],
    }


class SearchLoop:
    """Per-episode belief pipeline orchestrator."""

    def __init__(
        self,
        cfg: SearchLoopConfig,
        world_state,  # WorldState
        *,
        tile_origin_xy: tuple[float, float],
        tile_name: str,
        base_features: dict,
        compiler: WorldsCompiler,
        scout_callable: Callable | None = None,
        orchestrator_callable: Callable | None = None,
        perception_update_callable: Callable
        | None = None,  # accepted for backwards-compat; ignored
        sam_concept_setter: Callable[[list[str]], None] | None = None,
        satellite_view: object | None = None,
        resume_from: str | None = None,
        observation_backend: str = "flightsim",
        ortho_ground_z_m: float | None = None,
    ):
        self._cfg = cfg
        self._world_state = world_state
        # Run-checkpoint resume target. ``None`` runs the full pipeline
        # every turn; otherwise the compiler reads the named phase's
        # prior outputs from ``<workdir>/compile/turn_<step_idx>/`` and
        # skips every earlier phase. See parse_compile/checkpoints.py.
        self._resume_from = resume_from
        self._tile_origin_xy = (
            float(tile_origin_xy[0]),
            float(tile_origin_xy[1]),
        )
        self._tile_name = tile_name
        self._base_features = base_features
        self._compiler = compiler
        self._scout = scout_callable
        self._orchestrator = orchestrator_callable
        del perception_update_callable
        self._sam_concept_setter = sam_concept_setter
        self._satellite_view = satellite_view
        # Observation backend the runtime crops frames through. Drives
        # viewpoint-picker dispatch (perception.viewpoint).
        self._observation_backend = str(observation_backend)
        # Per-block upstream ground datum for the orthographic picker's
        # view-square sizing (citynav_native). ``None`` for backends that
        # don't need it (the perspective picker ignores it).
        self._ortho_ground_z_m = ortho_ground_z_m
        # World-space tracker (UCMCTrack-core, constant-position). Assigns
        # a stable cross-frame ``track_id`` to per-frame detections so
        # ``_find_track``'s primary exact-id match collapses duplicates,
        # replacing the fragile per-frame world-IoU re-id fallback. One
        # instance per episode (SearchLoop is per-episode). ``None``
        # (``SEARCH_WORLD_TRACKER=0``) restores the legacy IoU-collapse.
        self._world_tracker: object | None = None
        if os.environ.get("SEARCH_WORLD_TRACKER", "1") != "0":
            from worlds.perception.world_tracker import (
                WorldTracker,
                WorldTrackerConfig,
            )

            self._world_tracker = WorldTracker(WorldTrackerConfig.from_env())
        self._graph: object | None = None  # frozen prebake graph
        self._state: _State | None = None
        # Re-entrant lock so the runner can submit ``update_compile`` to a
        # worker thread while the main thread keeps calling
        # ``update_perception`` / ``snapshot`` / commit-predicate methods.
        # Every public mutator + reader of ``_State`` acquires this lock so
        # the worker and main thread serialise on shared state without
        # data races. ``RLock`` because some methods call others (e.g. the
        # commit-predicate path snapshots inside ``inject_planner_commit``).
        self._lock = threading.RLock()
        # Per-reasoner gate for the parallel compliant-parallel reasoner
        # rounds. Each
        # ``Reasoner`` carries its own conversation history; the lock
        # serialises rounds against the SAME reasoner (two concurrent
        # ``advance_at_stop`` calls cannot interleave through the same
        # reasoner) while letting DIFFERENT reasoners interleave freely
        # because their transcripts are independent. The dict is lazily
        # populated by ``_get_per_reasoner_lock``; the meta-lock guards
        # the dict mutation only. Non-reentrant per-rid locks so
        # accidental nested entry on the same thread surfaces as a
        # deadlock at the call site rather than silently corrupting
        # state.
        self._stop_round_per_reasoner_locks: dict[int, threading.Lock] = {}
        self._stop_round_locks_meta = threading.Lock()
        # Small thread pool kept for the engine's async compile helpers.
        self._scout_executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=8,
            thread_name_prefix="belief-scout",
        )
        # Turn-window bookkeeping. A turn is one compile call. The boundary
        # snapshot of detected ids + wall-clock t lets the compiler diff
        # this turn's additions against the prior graph.
        self._turn_start_detected_ids: set[str] | None = None
        self._turn_start_t: float | None = None

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def start(
        self,
        *,
        prebake_graph,
        runtime_graph,
    ) -> None:
        from worlds.search.parse_compile.examiner_agent import ExaminerMemory

        self._graph = prebake_graph
        self._state = _State(runtime_graph=runtime_graph)
        self._state._examiner_memory = ExaminerMemory()

    def shutdown(self) -> None:
        """Tear down background executors. Idempotent."""
        try:
            self._scout_executor.shutdown(wait=False, cancel_futures=True)
        except Exception as e:
            log.warning("scout_executor shutdown raised: %s", e)

    # ------------------------------------------------------------------ #
    # Grid frame conversions
    # ------------------------------------------------------------------ #

    @property
    def _cell_size_m(self) -> float:
        """Tile-grid cell size in metres, sourced from ``world_state.grid_domain``.

        This is the single source of truth for the
        ``centroid_grid → world_xy`` conversion used by lock fire,
        tour synthesis, and tool-context construction. The WorldState
        the engine is constructed with always carries a populated
        ``grid_domain`` (see ``benchmark.citynav.run_citynav``), so a
        missing ``grid_domain`` indicates a programming error rather
        than a runtime state to silently absorb. The legacy
        ``getattr(self._world_state, "cell_size_m", 5.0)`` form had
        the silent fallback that produced 2.5× off ``confirmed_target_xy``
        on the 2 m CityNav tiles.
        """
        gd = getattr(self._world_state, "grid_domain", None)
        if gd is None:
            raise AttributeError(
                "SearchLoop._world_state.grid_domain is None; cannot "
                "resolve cell_size_m. Construct WorldState with a "
                "populated GridDomain."
            )
        return float(gd.cell_size_m)

    def _grid_centroid_to_world_xy(
        self, centroid: object
    ) -> tuple[float, float] | None:
        """Convert a ``(row, col)`` grid centroid to world XY in metres.

        Returns ``None`` when ``centroid`` is not a 2-tuple of numbers.
        Reads ``cell_size_m`` from :attr:`_cell_size_m` (canonical) and
        the per-block frame origin from :attr:`_tile_origin_xy`.
        """
        if not isinstance(centroid, (list, tuple)) or len(centroid) != 2:
            return None
        try:
            row = int(centroid[0])
            col = int(centroid[1])
        except (TypeError, ValueError):
            return None
        cell = self._cell_size_m
        tx, ty = self._tile_origin_xy
        return (
            float(tx) + (col + 0.5) * cell,
            float(ty) + (row + 0.5) * cell,
        )

    def _world_xy_for_node_locked(self, target_fid: str) -> tuple[float, float] | None:
        """Resolve a fid to a world XY via its centroid.

        Caller MUST hold ``self._lock``. Tries the live runtime graph
        first, then the frozen prebake (prior) graph, so a pre-flight
        ``cityref_<id>`` candidate still grounds when it has not been
        folded into the runtime graph (e.g. no runtime detection ever
        touched that prior node). The prebake graph carries every
        catalogued CityRefer feature, so any fid the compiler bound from
        the prior resolves here. Returns ``None`` only when the fid is in
        neither graph or its centroid is missing.
        """
        s = self.state
        node = None
        rg = getattr(s, "runtime_graph", None)
        if rg is not None and hasattr(rg, "nodes"):
            node = rg.nodes.get(target_fid)
        if node is None and self._graph is not None and hasattr(self._graph, "nodes"):
            node = self._graph.nodes.get(target_fid)
        if node is None:
            return None
        return self._grid_centroid_to_world_xy(getattr(node, "centroid", None))

    def world_xy_for_node(self, target_fid: str) -> tuple[float, float] | None:
        """Thread-safe public wrapper for :meth:`_world_xy_for_node_locked`."""
        with self._lock:
            return self._world_xy_for_node_locked(target_fid)

    def _forced_preflight_choice(
        self,
        preflight_alive_rids: set[int],
        preflight_finalized: dict[int, dict],
    ) -> tuple[str, tuple[float, float]] | None:
        """Pick a fid + world xy from pre-flight commitments alone.

        The deterministic fallback when the runtime archive has no
        committable target. Returns ``(fid, world_xy)``, or ``None`` only
        when no alive reasoner carries any groundable CityRefer target
        at all (a catastrophic compile state, not the no-SAM-detection
        case).

        Tier 1 walks alive reasoner ids ascending and returns the first
        binding candidate (the agents' ranked best first) whose fid
        grounds. Tier 2 is the guarantee: every alive reasoner is alive
        because its question forest carries at least one grounded leaf
        ``referent_fid`` (a ``cityref_<id>`` potential target the broken
        filter kept it for), so when no binding candidate grounds we
        commit the lowest-rid reasoner's first groundable leaf referent.
        Grounding is the prebake-aware :meth:`world_xy_for_node`, so a
        prior cityref resolves whether or not it reached the runtime
        graph.
        """
        ordered = sorted(int(h) for h in preflight_alive_rids)
        # Tier 1: the agents' resolved binding candidates.
        for rid in ordered:
            finalized = preflight_finalized.get(int(rid))
            if not isinstance(finalized, dict):
                continue
            receipt = finalized.get("stage2_receipt") or finalized.get("receipt") or {}
            if not isinstance(receipt, dict):
                continue
            bindings = receipt.get("bindings") or receipt.get("resolved_bindings") or []
            for binding in bindings:
                if not isinstance(binding, dict):
                    continue
                for cand in binding.get("candidates") or []:
                    if not isinstance(cand, dict):
                        continue
                    fid = str(cand.get("feature_id") or "").strip()
                    if not fid:
                        continue
                    xy = self.world_xy_for_node(fid)
                    if xy is not None:
                        return fid, (float(xy[0]), float(xy[1]))
        # Tier 2: the guaranteed pre-flight potential target -- a grounded
        # question-tree leaf referent on the lowest-rid alive reasoner.
        return self._first_groundable_leaf_referent(ordered)

    def _first_groundable_leaf_referent(
        self, ordered_rids: list[int]
    ) -> tuple[str, tuple[float, float]] | None:
        """Lowest-rid alive reasoner's first groundable leaf referent.

        Walks each alive reasoner's question forest in id order and
        returns the first leaf ``referent_fid`` (a ``cityref_<id>``) the
        prebake-aware :meth:`world_xy_for_node` can ground. This is the
        pre-flight potential target every alive reasoner is guaranteed
        to carry, so it is the never-None backstop for the commit floor.
        """
        questions = getattr(self.state, "reasoner_questions", None) or {}
        for rid in ordered_rids:
            for node in questions.get(int(rid)) or []:
                if not isinstance(node, dict) or node.get("kind") != "leaf":
                    continue
                fid = str(node.get("referent_fid") or "").strip()
                if not fid:
                    continue
                xy = self.world_xy_for_node(fid)
                if xy is not None:
                    return fid, (float(xy[0]), float(xy[1]))
        return None

    def _observed_detection_fids(self, archive: list[dict]) -> list[str]:
        """``detected_*`` fids the MLLM cited as evidence in the archive.

        Filtered to those ``world_xy_for_node`` resolves. These are
        objects the drone physically observed and the examiner scored
        at a tour stop. They must be committable even though no
        reasoner pre-listed them as a Stage-2 binding: an examiner
        that sees the operator's target but whose fid never entered a
        binding would otherwise leave ``confirmed_target_xy`` pinned to
        the compile-time anchor while the right object sat metres away
        in frame.
        """
        out: set[str] = set()
        for o in archive or []:
            if not isinstance(o, dict):
                continue
            for ans in o.get("answers") or []:
                if not isinstance(ans, dict):
                    continue
                for ev in ans.get("evidence_mask_fids") or []:
                    if not isinstance(ev, str) or not ev.startswith("detected_"):
                        continue
                    if ev in out:
                        continue
                    if self.world_xy_for_node(ev) is not None:
                        out.add(ev)
        return sorted(out)

    def _groundable_valid_fids(
        self,
        reasoner_candidates_snapshot: dict[int, list[dict]],
        archive: list[dict],
        runtime_examiner_verdicts: list[dict] | None = None,
    ) -> list[str]:
        """Sorted, deduped fids the runtime graph can ground.

        The closed universe the reasoned constrained commit may pick
        from: every alive reasoner's ranked candidate ``target_fid``,
        every distinct archive ``anchor_fid``, plus every ``detected_*``
        fid the MLLM cited as evidence in the archive, plus every
        candidate named by the runtime examiner, filtered to those
        ``world_xy_for_node`` resolves. Pre-flight binding fids are
        deliberately excluded; they enter only via the
        literally-nothing-else last-resort grounder.
        """
        out: set[str] = set()
        for cands in reasoner_candidates_snapshot.values():
            for c in cands or []:
                if not isinstance(c, dict):
                    continue
                fid = str(c.get("target_fid") or "").strip()
                if fid and fid not in out and self.world_xy_for_node(fid) is not None:
                    out.add(fid)
        for o in archive or []:
            if not isinstance(o, dict):
                continue
            fid = str(o.get("anchor_fid") or "").strip()
            if fid and fid not in out and self.world_xy_for_node(fid) is not None:
                out.add(fid)
        out.update(self._observed_detection_fids(archive))
        for fid in self._runtime_examiner_candidate_fids(
            runtime_examiner_verdicts or []
        ):
            if fid and fid not in out and self.world_xy_for_node(fid) is not None:
                out.add(fid)
        return sorted(out)

    @staticmethod
    def _runtime_examiner_candidate_fids(records: list[dict]) -> list[str]:
        """Candidate fids named by the runtime examiner archive."""
        out: list[str] = []
        seen: set[str] = set()
        for rec in records or []:
            if not isinstance(rec, dict):
                continue
            for key in ("candidate_fid", "target_fid", "memory_key"):
                fid = str(rec.get(key) or "").strip()
                if not fid or fid == "free_look" or fid.startswith("pose::"):
                    continue
                if fid in seen:
                    continue
                seen.add(fid)
                out.append(fid)
        return out

    def _ground_walk_snapshot(
        self,
        reasoner_candidates_snapshot: dict[int, list[dict]],
        archive: list[dict],
        runtime_examiner_verdicts: list[dict] | None = None,
    ) -> tuple[str, tuple[float, float]] | None:
        """Deterministic groundable pick: rank-0-across-reasoners first.

        Walks the cross-reasoner ranked snapshot by ascending rank
        (every reasoner's rank 0, then every rank 1, ...), tie-broken
        by ascending rid then lexicographic fid, returning the first
        fid the runtime graph grounds. Falls to a scan of archive
        anchor fids, then runtime examiner fids, when no snapshot
        candidate grounds. Mirrors the ``_rank0_consensus_fallback``
        tie discipline; introduces no numeric weights.
        """
        by_rank: dict[int, list[tuple[int, str]]] = {}
        for rid in sorted(reasoner_candidates_snapshot):
            for c in reasoner_candidates_snapshot[rid] or []:
                if not isinstance(c, dict):
                    continue
                fid = str(c.get("target_fid") or "").strip()
                if not fid:
                    continue
                rank = int(c.get("rank") or 0)
                by_rank.setdefault(rank, []).append((int(rid), fid))
        for rank in sorted(by_rank):
            for _rid, fid in sorted(by_rank[rank], key=lambda t: (t[0], t[1])):
                xy = self.world_xy_for_node(fid)
                if xy is not None:
                    return fid, (float(xy[0]), float(xy[1]))
        seen: set[str] = set()
        for o in archive or []:
            if not isinstance(o, dict):
                continue
            fid = str(o.get("anchor_fid") or "").strip()
            if not fid or fid in seen:
                continue
            seen.add(fid)
            xy = self.world_xy_for_node(fid)
            if xy is not None:
                return fid, (float(xy[0]), float(xy[1]))
        for fid in self._runtime_examiner_candidate_fids(
            runtime_examiner_verdicts or []
        ):
            xy = self.world_xy_for_node(fid)
            if xy is not None:
                return fid, (float(xy[0]), float(xy[1]))
        return None

    def judge_tour_end(
        self,
        *,
        operator_intel: str = "",
        workdir: Path | str | None = None,
    ) -> dict[str, Any] | None:
        """Cross-reasoner end-of-tour judge.

        Runs one LLM call that sees every alive reasoner's last
        ``record_evidence`` payload, the full per-stop archive
        (``mllm_leaf_observations_archive`` + cross-pollination records),
        and the runtime ObjectGraph's neighbours block. Returns one of:

          * ``{"terminal": "submit_final_target", "target_fid": str,
              "rationale": str, ...}`` — the engine has set
              ``confirmed_target_xy`` + ``locked_detection_id`` by the
              time this returns; the executor's descent path picks them
              up.
          * ``{"terminal": "request_second_pass",
              "viewpoints_to_revisit": [...], "reason": str, ...}`` —
              the runner is expected to project the requested viewpoints
              via :func:`tour_synth.synthesize_extension` and append
              them to the tour. The engine bumps
              ``_State.judge_extension_count`` so the next call
              counts down toward the forced-commit pass.
          * ``{"terminal": "already_committed"}`` when
              ``confirmed_target_xy`` is already set (idempotent
              re-entry).

        Up to ``cfg.judge_max_extensions`` (default 2)
        ``request_second_pass`` returns are tolerated; the next call
        switches the tool surface to ``submit_final_target`` only and
        the model must commit.

        The commit floor always grounds a pre-flight potential target:
        :meth:`_forced_preflight_choice` falls back through the agents'
        binding candidates to the lowest-rid reasoner's first grounded
        question-tree leaf referent, and grounding is prebake-aware. So
        ``None`` returns only in a catastrophic state where no alive
        reasoner carries any groundable CityRefer target at all.

        Safe to call multiple times; once ``confirmed_target_xy`` is
        set the call returns immediately with ``"already_committed"``.
        """
        from worlds.search.parse_compile.judge import (
            JudgeBlocks,
            run_judge,
        )
        from worlds.search.parse_compile.candidate_aggregator import (
            build_runtime_neighbours_block,
        )

        with self._lock:
            s = self.state
            if s.confirmed_target_xy is not None:
                s.judge_last_extension = None
                return {"terminal": "already_committed"}
            archive = list(s.mllm_leaf_observations_archive or [])
            runtime_examiner_verdicts = [
                dict(v)
                for v in (s._examiner_verdict_archive or [])
                if isinstance(v, dict)
            ]
            sweep_records = list(s.cross_pollinate_records or [])
            runtime_graph = s.runtime_graph
            last_intel_text = getattr(s, "last_intel_text", "") or ""
            last_noun = getattr(s, "last_target_noun", "") or ""
            last_habitat = getattr(s, "last_target_habitat", "") or ""
            preflight_alive_rids = set(s.reasoner_alive_rids or set())
            preflight_finalized = dict(s.reasoner_finalized or {})
            alive_rids = sorted(s.reasoner_alive_rids or set())
            reasoner_candidates_snapshot: dict[int, list[dict]] = {}
            for rid in alive_rids:
                cands = s.reasoner_candidates.get(int(rid)) or []
                if cands:
                    reasoner_candidates_snapshot[int(rid)] = [
                        _candidate_belief_to_dict(c) for c in cands
                    ]
                else:
                    # No runtime record_evidence: fall back to the
                    # reasoner agent's justified preflight ranking so
                    # the judge still reasons over an agent
                    # ranking rather than nothing for this reasoner.
                    reasoner_candidates_snapshot[int(rid)] = (
                        _preflight_candidates_to_dicts(
                            preflight_finalized.get(int(rid)), last_noun
                        )
                    )
            extensions_so_far = int(s.judge_extension_count)

        max_extensions = int(getattr(self._cfg, "judge_max_extensions", 2))
        allow_extension = extensions_so_far < max_extensions
        effective_intel = operator_intel.strip() or last_intel_text.strip()

        # Degenerate fallback: no archive, no sweep, no recorded
        # candidates. Fall through to ``_forced_preflight_choice`` and
        # commit on the lowest-h_index pre-flight binding so the runner
        # still has a target.
        no_runtime_evidence = (
            not archive
            and not runtime_examiner_verdicts
            and not sweep_records
            and not any(reasoner_candidates_snapshot.values())
        )
        if no_runtime_evidence:
            return self._commit_forced_preflight_choice(
                preflight_alive_rids=preflight_alive_rids,
                preflight_finalized=preflight_finalized,
                operator_intel=effective_intel,
                workdir=workdir,
                reason="empty_archive_and_no_candidates",
            )

        # Build the distinct (anchor_fid, world_xy) list the neighbours
        # renderer needs straight from the observations archive. The
        # judge reads the per-anchor observation dicts directly;
        # no per-predicate float roll-up runs.
        seen_fids: set[str] = set()
        candidates_for_neighbours: list[tuple[str, tuple[float, float]]] = []
        for o in archive:
            if not isinstance(o, dict):
                continue
            fid = str(o.get("anchor_fid") or "")
            if not fid or fid in seen_fids:
                continue
            seen_fids.add(fid)
            xy = self.world_xy_for_node(fid)
            if xy is None:
                continue
            candidates_for_neighbours.append((fid, (float(xy[0]), float(xy[1]))))

        # Objects the drone physically observed and the examiner scored
        # at a stop become first-class judge candidates: they enter
        # the neighbours block (so "between a red car and a white van"
        # has spatial grounding for what was actually seen) and the
        # VALID_TARGET_FIDS gate below, even when no reasoner ever
        # pre-listed them as a Stage-2 binding.
        for ev_fid in self._observed_detection_fids(archive):
            if ev_fid in seen_fids:
                continue
            xy = self.world_xy_for_node(ev_fid)
            if xy is None:
                continue
            seen_fids.add(ev_fid)
            candidates_for_neighbours.append((ev_fid, (float(xy[0]), float(xy[1]))))

        # Runtime examiner candidates are concrete objects the drone
        # inspected. Include them in the spatial context even when the
        # legacy MLLM archive is empty.
        for vf_fid in self._runtime_examiner_candidate_fids(runtime_examiner_verdicts):
            if vf_fid in seen_fids:
                continue
            xy = self.world_xy_for_node(vf_fid)
            if xy is None:
                continue
            seen_fids.add(vf_fid)
            candidates_for_neighbours.append((vf_fid, (float(xy[0]), float(xy[1]))))

        neighbours_block = build_runtime_neighbours_block(
            candidates_for_neighbours,
            runtime_graph,
            radius_m=80.0,
            world_xy_resolver=self.world_xy_for_node,
        )
        parser_decomp = "; ".join(part for part in (last_noun, last_habitat) if part)

        blocks = JudgeBlocks(
            operator_intel=effective_intel,
            parser_decomposition=parser_decomp,
            alive_reasoner_candidates=reasoner_candidates_snapshot,
            mllm_leaf_observations=archive,
            runtime_examiner_verdicts=runtime_examiner_verdicts,
            neighbours_block=neighbours_block,
        )

        decision = run_judge(
            blocks=blocks,
            vllm_url=self._compiler.vllm_url,
            api_key=self._compiler.api_key,
            model=self._compiler.model,
            allow_extension=allow_extension,
            extensions_so_far=extensions_so_far,
            max_extensions=max_extensions,
            seed=None,
        )
        if (
            allow_extension
            and str(decision.get("terminal") or "") == "submit_final_target"
        ):
            guarded_decision = self._second_pass_if_weak_judge_commit(
                decision=decision,
                blocks=blocks,
                runtime_graph=runtime_graph,
            )
            if guarded_decision is not None:
                decision = guarded_decision

        terminal = str(decision.get("terminal") or "").strip()
        if terminal == "submit_final_target":
            fid = str(decision.get("target_fid") or "").strip()
            # Degenerate path: the rank-0 consensus fallback returned
            # an empty fid (no alive reasoner has any rank-0
            # candidate). Route to the reasoned cross-reasoner
            # commit so a justified target is chosen.
            if not fid:
                log.warning(
                    "judge: submit_final_target carried empty fid "
                    "(fallback=%s); routing to reasoned constrained commit",
                    decision.get("fallback"),
                )
                return self._commit_reasoned_constrained_choice(
                    blocks=blocks,
                    reasoner_candidates_snapshot=reasoner_candidates_snapshot,
                    archive=archive,
                    preflight_alive_rids=preflight_alive_rids,
                    preflight_finalized=preflight_finalized,
                    operator_intel=effective_intel,
                    workdir=workdir,
                    reason=str(decision.get("fallback") or "empty_target_fid"),
                )
            if fid not in seen_fids and not any(
                fid == c.get("target_fid")
                for cands in reasoner_candidates_snapshot.values()
                for c in cands
            ):
                log.warning(
                    "judge: submit_final_target named %s which is "
                    "not in VALID_TARGET_FIDS (archive anchor_fids ∪ "
                    "all-rank candidate target_fids); routing to "
                    "reasoned constrained commit",
                    fid,
                )
                return self._commit_reasoned_constrained_choice(
                    blocks=blocks,
                    reasoner_candidates_snapshot=reasoner_candidates_snapshot,
                    archive=archive,
                    preflight_alive_rids=preflight_alive_rids,
                    preflight_finalized=preflight_finalized,
                    operator_intel=effective_intel,
                    workdir=workdir,
                    reason="judge_target_fid_not_in_valid_set",
                )
            world_xy = self.world_xy_for_node(fid)
            if world_xy is None:
                # The picked fid was VALID but its centroid is
                # unresolvable in the runtime graph. Do NOT fall
                # through with confirmed_target_xy unset (failure
                # mode E). Route to the reasoned constrained commit
                # over the groundable enum so descent still gets a
                # justified target.
                log.warning(
                    "judge: submit_final_target fid=%s is valid but "
                    "ungroundable; routing to reasoned constrained commit",
                    fid,
                )
                return self._commit_reasoned_constrained_choice(
                    blocks=blocks,
                    reasoner_candidates_snapshot=reasoner_candidates_snapshot,
                    archive=archive,
                    preflight_alive_rids=preflight_alive_rids,
                    preflight_finalized=preflight_finalized,
                    operator_intel=effective_intel,
                    workdir=workdir,
                    reason="judge_target_fid_ungroundable",
                )
            with self._lock:
                s2 = self.state
                s2.locked_detection_id = fid
                s2.confirmed_target_xy = (
                    float(world_xy[0]),
                    float(world_xy[1]),
                )
                s2.lock_step = int(getattr(s2, "step_idx", 0) or 0)
                s2.judge_last_extension = None
            decision["world_xy_resolved"] = list(world_xy)
            log.info(
                "judge: submit_final_target fid=%s extensions_used=%d "
                "world_xy=%s",
                fid,
                extensions_so_far,
                world_xy,
            )
        elif terminal == "request_second_pass":
            with self._lock:
                self.state.judge_extension_count += 1
                self.state.judge_last_extension = {
                    "round": int(self.state.judge_extension_count),
                    "reason": str(decision.get("reason") or ""),
                    "viewpoints_to_revisit": list(
                        decision.get("viewpoints_to_revisit") or []
                    ),
                }
            log.info(
                "judge: request_second_pass extensions_used=%d -> %d "
                "viewpoints=%d",
                extensions_so_far,
                extensions_so_far + 1,
                len(decision.get("viewpoints_to_revisit") or []),
            )
        else:
            log.warning("judge: unrecognised terminal %r", terminal)

        if workdir is not None:
            self._write_judge_decision(
                workdir=workdir,
                decision=decision,
                extension_idx=extensions_so_far,
                blocks=blocks,
            )

        return decision

    def _second_pass_if_weak_judge_commit(
        self,
        *,
        decision: dict[str, Any],
        blocks: Any,
        runtime_graph: Any,
    ) -> dict[str, Any] | None:
        fid = str(decision.get("target_fid") or "").strip()
        if not fid:
            return None
        same_class_neighbours = self._same_class_neighbours_for_fid(
            fid,
            runtime_graph=runtime_graph,
            radius_m=80.0,
            limit=3,
        )
        if not same_class_neighbours:
            return None

        rationale = str(decision.get("rationale") or "")
        reason = ""
        if _judge_text_is_vacuous(rationale):
            reason = (
                "Judge produced a vacuous final rationale while "
                "same-class neighbours remain nearby."
            )
        else:
            operator_text = (
                f"{getattr(blocks, 'operator_intel', '')} "
                f"{getattr(blocks, 'parser_decomposition', '')}"
            )
            if not _text_has_judge_discriminator(operator_text):
                return None
            if _text_has_judge_discriminator(rationale):
                return None
            if not self._candidate_support_is_class_only(blocks, fid):
                return None
            if not self._judge_has_unknown_discriminator(blocks, fid):
                return None
            reason = (
                "Final commit had only class-level support while "
                "discriminating predicates were still unknown and "
                "same-class neighbours remain nearby."
            )

        runner_up = str(decision.get("runner_up_fid") or "").strip()
        viewpoints: list[dict[str, str]] = []
        seen: set[str] = set()
        for target in [fid, runner_up, *same_class_neighbours[:2]]:
            if not target or target in seen:
                continue
            seen.add(target)
            viewpoints.append(
                {
                    "target_fid": target,
                    "view_intent": "side",
                    "view_face": "principal",
                    "rationale": (
                        "Resolve the operator's discriminating visual "
                        "predicates before final commit."
                    ),
                }
            )
        if not viewpoints:
            return None
        log.info(
            "judge guard: requesting second pass for fid=%s "
            "reason=%s neighbours=%s",
            fid,
            reason,
            same_class_neighbours,
        )
        return {
            "terminal": "request_second_pass",
            "target_fid": fid,
            "reason": reason,
            "viewpoints_to_revisit": viewpoints,
        }

    def _same_class_neighbours_for_fid(
        self,
        fid: str,
        *,
        runtime_graph: Any,
        radius_m: float,
        limit: int,
    ) -> list[str]:
        with self._lock:
            graphs = [runtime_graph, getattr(self, "_graph", None)]

            def node_for(target: str) -> Any:
                for graph in graphs:
                    nodes = getattr(graph, "nodes", None)
                    if hasattr(nodes, "get"):
                        node = nodes.get(target)
                        if node is not None:
                            return node
                return None

            target_node = node_for(fid)
            target_class = str(getattr(target_node, "class_name", "") or "")
            target_xy = self._world_xy_for_node_locked(fid)
            if not target_class or target_xy is None:
                return []

            neighbours: list[tuple[float, str]] = []
            seen: set[str] = {fid}
            for graph in graphs:
                nodes = getattr(graph, "nodes", None)
                items = nodes.items() if hasattr(nodes, "items") else ()
                for other_fid, node in items:
                    other = str(other_fid or "")
                    if not other or other in seen:
                        continue
                    other_class = str(getattr(node, "class_name", "") or "")
                    if other_class != target_class:
                        continue
                    other_xy = self._world_xy_for_node_locked(other)
                    if other_xy is None:
                        continue
                    dist = math.hypot(
                        float(other_xy[0]) - float(target_xy[0]),
                        float(other_xy[1]) - float(target_xy[1]),
                    )
                    if dist <= radius_m:
                        neighbours.append((dist, other))
                        seen.add(other)
            neighbours.sort(key=lambda item: (item[0], item[1]))
            return [other for _dist, other in neighbours[:limit]]

    @staticmethod
    def _candidate_support_is_class_only(blocks: Any, fid: str) -> bool:
        support_texts: list[str] = []
        cands_by_rid = getattr(blocks, "alive_reasoner_candidates", {}) or {}
        for candidates in cands_by_rid.values():
            if not isinstance(candidates, list):
                continue
            for cand in candidates:
                if not isinstance(cand, dict):
                    continue
                if str(cand.get("target_fid") or "") != fid:
                    continue
                prose = str(cand.get("prose_belief") or "")
                if prose:
                    support_texts.append(prose)
                for qv in cand.get("question_verdicts") or []:
                    if not isinstance(qv, dict):
                        continue
                    verdict = str(qv.get("verdict") or "").lower()
                    if "support" not in verdict:
                        continue
                    support_texts.append(
                        " ".join(
                            str(qv.get(key) or "")
                            for key in ("question_id", "evidence")
                        )
                    )
        return bool(support_texts) and not any(
            _text_has_judge_discriminator(text) for text in support_texts
        )

    @staticmethod
    def _judge_has_unknown_discriminator(blocks: Any, fid: str) -> bool:
        cands_by_rid = getattr(blocks, "alive_reasoner_candidates", {}) or {}
        for candidates in cands_by_rid.values():
            if not isinstance(candidates, list):
                continue
            for cand in candidates:
                if not isinstance(cand, dict):
                    continue
                if str(cand.get("target_fid") or "") != fid:
                    continue
                for qv in cand.get("question_verdicts") or []:
                    if not isinstance(qv, dict):
                        continue
                    verdict = str(qv.get("verdict") or "").lower()
                    if "unknown" not in verdict:
                        continue
                    text = " ".join(
                        str(qv.get(key) or "") for key in ("question_id", "evidence")
                    )
                    if _text_has_judge_discriminator(text):
                        return True

        for rec in getattr(blocks, "runtime_examiner_verdicts", []) or []:
            if not isinstance(rec, dict):
                continue
            if str(rec.get("candidate_fid") or "") != fid:
                continue
            unknown = " ".join(str(p) for p in rec.get("predicates_unknown") or [])
            if _text_has_judge_discriminator(unknown):
                return True
        return False

    def _commit_forced_preflight_choice(
        self,
        *,
        preflight_alive_rids: set[int],
        preflight_finalized: dict[int, dict],
        operator_intel: str,
        workdir: Path | str | None,
        reason: str,
    ) -> dict[str, Any] | None:
        """Degenerate fallback when the runtime archive yielded nothing.

        Picks a pre-flight potential target via
        :meth:`_forced_preflight_choice` (a binding candidate, or the
        lowest-rid reasoner's first grounded leaf referent) and commits.
        Returns a dict in the same shape as ``submit_final_target`` so the
        runner can drive descent without special-casing. Returns ``None``
        only in the catastrophic case where no alive reasoner carries
        any groundable CityRefer target.
        """
        fid_xy = self._forced_preflight_choice(
            preflight_alive_rids, preflight_finalized
        )
        if fid_xy is None:
            log.warning(
                "judge: degenerate fallback (%s) found no groundable "
                "pre-flight target on any alive reasoner (no binding "
                "candidate and no grounded leaf referent); runner has no "
                "target",
                reason,
            )
            return None
        fid, xy = fid_xy
        with self._lock:
            s2 = self.state
            s2.locked_detection_id = fid
            s2.confirmed_target_xy = (float(xy[0]), float(xy[1]))
            s2.lock_step = int(getattr(s2, "step_idx", 0) or 0)
            s2.judge_last_extension = None
        decision = {
            "terminal": "submit_final_target",
            "target_fid": fid,
            "rationale": (
                f"Degenerate fallback ({reason}). Committed the lowest "
                "alive-reasoner-id pre-flight binding's first grounded "
                "candidate."
            ),
            "fallback": reason,
            "world_xy_resolved": [float(xy[0]), float(xy[1])],
        }
        if workdir is not None:
            try:
                wd_path = Path(workdir)
                tp = wd_path / "flight" / "judge_decision.json"
                tp.parent.mkdir(parents=True, exist_ok=True)
                tmp = tp.with_suffix(".tmp")
                with tmp.open("w") as fh:
                    json.dump(
                        {
                            "operator_intel": operator_intel,
                            "decision": decision,
                            "forced_preflight_fallback": True,
                        },
                        fh,
                        indent=2,
                    )
                tmp.replace(tp)
            except OSError as exc:
                log.warning("judge forced fallback write failed: %s", exc)
        log.info(
            "judge: degenerate fallback (%s) committed fid=%s xy=%s",
            reason,
            fid,
            xy,
        )
        return decision

    def _commit_reasoned_constrained_choice(
        self,
        *,
        blocks: Any,
        reasoner_candidates_snapshot: dict[int, list[dict]],
        archive: list[dict],
        preflight_alive_rids: set[int],
        preflight_finalized: dict[int, dict],
        operator_intel: str,
        workdir: Path | str | None,
        reason: str,
    ) -> dict[str, Any] | None:
        """Reasoned cross-reasoner commit (replaces the lowest-h pick).

        Reached from the empty-fid, not-in-VALID, and
        ungroundable-fid gates. Runs one constrained
        :func:`run_judge` call over the SAME blocks (each alive
        reasoner's ranked + justified candidates, the MLLM
        observation archive, the neighbours block), with
        ``target_fid`` locked to the groundable-valid enum so the
        model reasons over the agents' rankings to pick the
        operator's referent and cannot re-emit an ungroundable fid.
        On raise / unparseable / empty enum it falls to the
        deterministic cross-reasoner
        :func:`_rank0_consensus_fallback`, then a groundable
        rank-walk; :meth:`_forced_preflight_choice` is the final
        grounder, which itself falls back to a grounded leaf referent so
        a pre-flight potential target always commits. Returns a
        ``submit_final_target``-shaped decision with
        ``confirmed_target_xy`` set, or ``None`` only in the catastrophic
        case where no alive reasoner carries any groundable CityRefer
        target (the same case the no-runtime-evidence branch handles).
        """
        from worlds.search.parse_compile.judge import (
            _rank0_consensus_fallback,
            run_judge,
        )

        groundable = self._groundable_valid_fids(
            reasoner_candidates_snapshot,
            archive,
            getattr(blocks, "runtime_examiner_verdicts", []),
        )
        chosen_fid = ""
        rationale = ""
        fallback_tag = reason
        if groundable:
            try:
                rdec = run_judge(
                    blocks=blocks,
                    vllm_url=self._compiler.vllm_url,
                    api_key=self._compiler.api_key,
                    model=self._compiler.model,
                    allow_extension=False,
                    extensions_so_far=0,
                    max_extensions=0,
                    seed=None,
                    forced_target_enum=groundable,
                )
            except Exception as exc:  # noqa: BLE001
                log.exception("reasoned constrained commit raised: %s", exc)
                rdec = {}
            cand = str(rdec.get("target_fid") or "").strip()
            if cand in set(groundable):
                chosen_fid = cand
                rationale = str(rdec.get("rationale") or "").strip()
                fallback_tag = f"{reason}:reasoned_constrained"
        if not chosen_fid:
            cons = _rank0_consensus_fallback(blocks)
            cons_fid = str(cons.get("target_fid") or "").strip()
            if cons_fid and self.world_xy_for_node(cons_fid) is not None:
                chosen_fid = cons_fid
                rationale = str(cons.get("rationale") or "").strip()
                fallback_tag = f"{reason}:rank0_consensus"
        if not chosen_fid:
            gw = self._ground_walk_snapshot(
                reasoner_candidates_snapshot,
                archive,
                getattr(blocks, "runtime_examiner_verdicts", []),
            )
            if gw is not None:
                chosen_fid = gw[0]
                rationale = (
                    "Deterministic groundable rank-walk over the "
                    "cross-reasoner ranked candidates (rank-0-first) "
                    "after the reasoned commit and rank-0 consensus "
                    "could not ground."
                )
                fallback_tag = f"{reason}:rank0_then_groundwalk"
        if not chosen_fid:
            fid_xy = self._forced_preflight_choice(
                preflight_alive_rids, preflight_finalized
            )
            if fid_xy is None:
                log.warning(
                    "judge: reasoned constrained commit (%s) found no "
                    "groundable pre-flight target on any alive reasoner "
                    "(no binding candidate and no grounded leaf referent); "
                    "runner has no target",
                    reason,
                )
                return None
            chosen_fid = fid_xy[0]
            rationale = (
                "Last-resort grounder: no runtime candidate or archive "
                "anchor grounded; committed a pre-flight potential target "
                "(binding candidate or grounded leaf referent)."
            )
            fallback_tag = f"{reason}:preflight_last_resort"

        xy = self.world_xy_for_node(chosen_fid)
        if xy is None:
            log.warning(
                "judge: reasoned constrained commit picked %s but "
                "it no longer grounds; runner has no target",
                chosen_fid,
            )
            return None
        with self._lock:
            s2 = self.state
            s2.locked_detection_id = chosen_fid
            s2.confirmed_target_xy = (float(xy[0]), float(xy[1]))
            s2.lock_step = int(getattr(s2, "step_idx", 0) or 0)
            s2.judge_last_extension = None
        decision = {
            "terminal": "submit_final_target",
            "target_fid": chosen_fid,
            "rationale": (
                rationale or f"Reasoned cross-reasoner commit ({fallback_tag})."
            ),
            "runner_up_fid": "",
            "fallback": fallback_tag,
            "world_xy_resolved": [float(xy[0]), float(xy[1])],
        }
        if workdir is not None:
            try:
                wd_path = Path(workdir)
                tp = wd_path / "flight" / "judge_decision.json"
                tp.parent.mkdir(parents=True, exist_ok=True)
                tmp = tp.with_suffix(".tmp")
                with tmp.open("w") as fh:
                    json.dump(
                        {
                            "operator_intel": operator_intel,
                            "decision": decision,
                            "reasoned_constrained_fallback": True,
                        },
                        fh,
                        indent=2,
                    )
                tmp.replace(tp)
            except OSError as exc:
                log.warning("judge reasoned fallback write failed: %s", exc)
        log.info(
            "judge: reasoned constrained commit (%s) committed fid=%s xy=%s",
            fallback_tag,
            chosen_fid,
            xy,
        )
        return decision

    def _write_judge_decision(
        self,
        *,
        workdir: Path | str,
        decision: dict[str, Any],
        extension_idx: int,
        blocks: Any,
    ) -> None:
        """Persist the judge decision + prompt context for audit.

        Writes ``<workdir>/flight/judge_decision.json`` (rolling)
        plus ``<workdir>/flight/judge/extension_<n>.json`` so the
        SPA / post-mortem can replay every pass through the loop.
        """
        try:
            wd_path = Path(workdir)
            audit_dir = wd_path / "flight" / "judge"
            audit_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "extension_idx": int(extension_idx),
                "operator_intel": blocks.operator_intel,
                "parser_decomposition": blocks.parser_decomposition,
                "neighbours_block": blocks.neighbours_block,
                "alive_reasoner_candidates": {
                    str(h): cands
                    for h, cands in blocks.alive_reasoner_candidates.items()
                },
                "mllm_leaf_observations": list(blocks.mllm_leaf_observations),
                "runtime_examiner_verdicts": list(
                    getattr(blocks, "runtime_examiner_verdicts", [])
                ),
                "decision": decision,
            }
            tmp = audit_dir / f"extension_{extension_idx:02d}.json.tmp"
            target = audit_dir / f"extension_{extension_idx:02d}.json"
            with tmp.open("w") as fh:
                json.dump(payload, fh, indent=2)
            tmp.replace(target)
            # Rolling pointer.
            rolling = wd_path / "flight" / "judge_decision.json"
            tmp = rolling.with_suffix(".tmp")
            with tmp.open("w") as fh:
                json.dump(payload, fh, indent=2)
            tmp.replace(rolling)
        except OSError as exc:
            log.warning("judge decision write failed: %s", exc)

    # ------------------------------------------------------------------ #
    # Resume from checkpoint
    # ------------------------------------------------------------------ #

    _LOCK_STATE_FILENAME = "flight/lock_state.json"
    # Pinned checkpoint written exactly once on the very first lock
    # fire of an episode. ``persist_lock_state`` skips it after that,
    # so ``--resume-from-workdir`` against this run always lands back at
    # the just-locked state regardless of how far the live run drifted
    # afterwards. Useful for iterating on the post-lock flow; delete the
    # file in the source workdir to fall back to the rolling
    # latest-state checkpoint.
    _LOCK_FIRE_FILENAME = "flight/lock_fire_checkpoint.json"

    def _lock_state_payload(self) -> dict:
        assert self._state is not None
        s = self._state
        return {
            "locked_detection_id": s.locked_detection_id,
            "confirmed_target_xy": (
                list(s.confirmed_target_xy)
                if s.confirmed_target_xy is not None
                else None
            ),
            "lock_step": s.lock_step,
            "lock_lost_step": s.lock_lost_step,
            "lock_decision": dict(s.lock_decision) if s.lock_decision else None,
            "lock_phase": s.lock_phase,
            "committed_descent_xy": (
                list(s.committed_descent_xy)
                if s.committed_descent_xy is not None
                else None
            ),
            "termination_decisions": list(s.termination_decisions),
            "last_termination_step": s.last_termination_step,
        }

    @staticmethod
    def _atomic_write_json(path: Path, payload: dict) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            with tmp.open("w") as fh:
                json.dump(payload, fh, indent=2)
            tmp.replace(path)
        except OSError as e:
            log.warning("lock-state write failed at %s: %s", path, e)

    def persist_lock_state(self, workdir: Path | str) -> None:
        """Write a small JSON dump of the in-memory lock fields so a
        future ``restore_from_workdir`` against the same workdir can
        resume mid-flight at the locked state.

        Two files are produced under ``workdir/flight/``:

        - ``lock_state.json`` — rolling latest state, overwritten each
          step. Lets you iterate on later phases (committed_descent,
          landing) by replaying from "wherever the lock got to".
        - ``lock_fire_checkpoint.json`` — pinned snapshot of the lock
          state at the very first frame ``locked_detection_id`` was
          set. Written once and never overwritten in the same run.
          ``restore_from_workdir`` prefers this file when present so a
          resume hot-loop iterating on the post-lock flow always begins
          at the just-locked moment.

        Belief, scout-session message history, and the runtime graph are
        already rebuilt by perception each frame, so the lock state is
        the only state that leaks across a restart.
        """
        if self._state is None:
            return
        out_dir = Path(workdir)
        with self._lock:
            payload = self._lock_state_payload()
            locked = self._state.locked_detection_id is not None
        self._atomic_write_json(out_dir / self._LOCK_STATE_FILENAME, payload)
        if locked:
            fire_path = out_dir / self._LOCK_FIRE_FILENAME
            if not fire_path.exists():
                self._atomic_write_json(fire_path, payload)


    @property
    def state(self) -> _State:
        if self._state is None:
            raise RuntimeError("SearchLoop.start must be called before update.")
        return self._state

    @property
    def runtime_graph(self):
        return self.state.runtime_graph

    # ------------------------------------------------------------------ #
    # Turn boundary
    # ------------------------------------------------------------------ #

    def begin_turn(self, *, t_s: float | None = None) -> None:
        """Snapshot the boundary state for the next compile window.

        Call this at the start of each compile-tick step so the compiler
        sees the pre-turn detected-id snapshot + wall-clock boundary
        time, regardless of how many perception frames accumulated
        inside the window.
        """
        with self._lock:
            s = self.state
            self._turn_start_detected_ids = {
                nid
                for nid, node in s.runtime_graph.nodes.items()
                if getattr(node, "provenance", "prebaked") == "detected"
            }
            self._turn_start_t = float(t_s) if t_s is not None else time.time()

    # ------------------------------------------------------------------ #
    # Per-frame perception (graph upsert, target evidence accumulation)
    # ------------------------------------------------------------------ #

    def update_perception(
        self,
        *,
        step_idx: int,
        pose_xy: tuple[float, float],
        altitude_m: float,
        heading_deg: float,
        instruction: str,
        detections: list,
        projected_masks: dict[int, object] | None = None,
        bounds_xy_min: tuple[float, float] | None = None,
        cell_size_m: float | None = None,
        grid_shape: tuple[int, int] | None = None,
        sensor_frames_rgb: list[np.ndarray | None] | None = None,
    ) -> list[dict]:
        """Run phases 1–7 of the original step loop.

        Returns the per-step detections record (the serialisable shape
        the recorder expects).

        ``sensor_frames_rgb`` is the per-wedge RGB frame list the engine
        stashes on ``_State`` for the VL examiner crop pipeline. Entries
        may be ``None`` for wedges whose adapter did not render an RGB
        frame. The text examiner ignores the cache; callers may pass
        ``None`` to skip the bookkeeping entirely.
        """
        with self._lock:
            return self._update_perception_locked(
                step_idx=step_idx,
                pose_xy=pose_xy,
                altitude_m=altitude_m,
                heading_deg=heading_deg,
                instruction=instruction,
                detections=detections,
                projected_masks=projected_masks,
                bounds_xy_min=bounds_xy_min,
                cell_size_m=cell_size_m,
                grid_shape=grid_shape,
                sensor_frames_rgb=sensor_frames_rgb,
            )

    def _update_perception_locked(
        self,
        *,
        step_idx: int,
        pose_xy: tuple[float, float],
        altitude_m: float,
        heading_deg: float,
        instruction: str,
        detections: list,
        projected_masks: dict[int, object] | None = None,
        bounds_xy_min: tuple[float, float] | None = None,
        cell_size_m: float | None = None,
        grid_shape: tuple[int, int] | None = None,
        sensor_frames_rgb: list[np.ndarray | None] | None = None,
    ) -> list[dict]:
        s = self.state
        s.lock_fired_this_step = False
        bounds_min = bounds_xy_min or self._tile_origin_xy
        cell = float(cell_size_m or self._world_state.grid_domain.cell_size_m)
        H, W = (
            tuple(grid_shape)
            if grid_shape is not None
            else (
                int(self._world_state.grid_domain.height),
                int(self._world_state.grid_domain.width),
            )
        )

        now = time.time()

        # --- Phase 1: graph upsert + unresolved anchor resolution -----------
        upsert_ids, evidence_by_idx, step_detections = self._upsert_detections(
            detections=detections,
            projected_masks=projected_masks or {},
            step=step_idx,
            now=now,
            bounds_min=bounds_min,
            cell_size_m=cell,
        )

        # Stash the per-wedge RGB frames + per-detection pixel masks for
        # the VL examiner crop pipeline. The mapping keys on the
        # runtime-graph ``detected_<N>`` id so ``verify_arrival`` can
        # look up an observation's mask by target_fid.
        # ``_raw_to_detected`` is populated by ``_upsert_detections``
        # above; read it AFTER the upsert call.
        s.last_sensor_frames_rgb = (
            list(sensor_frames_rgb) if sensor_frames_rgb else None
        )
        s.last_detection_pixel_masks = {}
        if sensor_frames_rgb is not None:
            for det in detections:
                pixel_mask = getattr(det, "pixel_mask", None)
                if pixel_mask is None:
                    continue
                raw_id = self._detection_id(det)
                detected_id = s._raw_to_detected.get(raw_id)
                if detected_id is None:
                    continue
                meta = getattr(det, "metadata", None) or {}
                wedge_idx = (
                    int(meta.get("wedge_idx", 0)) if isinstance(meta, dict) else 0
                )
                s.last_detection_pixel_masks[detected_id] = {
                    "wedge_idx": wedge_idx,
                    "mask": pixel_mask,
                }
        s.last_perception_step_idx = int(step_idx)

        # --- Phase 2: target_noun bootstrap (cold start) --------------------
        target_noun = (s.last_target_noun or "").strip().lower()
        if not target_noun:
            desc = (instruction or "").strip().lower()
            tokens = [t for t in desc.replace(",", " ").split() if t.isalpha()]
            stop = {"the", "a", "an", "this", "that"}
            for t in tokens:
                if t not in stop:
                    target_noun = t
                    break

        if not target_noun:
            return step_detections

        # Stage B per-thread match scoring set: prefer LLM-committed
        # detection ids over generic class-noun matching.
        committed_detected_ids: set[str] = set(s.committed_detected_ids or set())

        # Adaptive paint TTL drop. Short-lived paint hints (open question
        # prompts, cover-mode dilations) land on the dashboard via this
        # list; the entries are short-lived so the SPA does not accumulate
        # stale hints across stops.
        s.adaptive_paint_layers = [
            lay
            for lay in s.adaptive_paint_layers
            if lay.get("expires_at_step", 0) > step_idx
        ]

        # Target evidence assembly. The examiner + per-stop reasoner consume
        # ``target_evidence`` per stop; here we just thread it through so
        # the per-step log line records the running counts.
        target_evidence, counts = self._assemble_target_evidence(
            detections=detections,
            upsert_ids=upsert_ids,
            committed_detected_ids=committed_detected_ids,
        )
        log.info(
            "perception update: target=%r evidence=%d (paint=%d committed=%d) "
            "active_paints=%d at pose=(%.1f, %.1f)",
            target_noun,
            len(target_evidence),
            counts["adaptive_paint"],
            counts["committed"],
            len(s.adaptive_paint_layers),
            float(pose_xy[0]),
            float(pose_xy[1]),
        )

        return step_detections

    # ------------------------------------------------------------------ #
    # Phase 8: parse-compile + per-turn artefacts
    # ------------------------------------------------------------------ #

    def should_compile(self, instruction: str) -> bool:
        """Return True iff the compile pipeline should fire for ``instruction``.

        The parse-compile pipeline is operator-NL-driven: it fires once
        on pre-flight (when the engine has never compiled, so
        ``last_intel_text is None``) and again only when a new intel
        report changes ``instruction``. Between compiles the runtime
        examiner + per-stop reasoner own commit decisions.
        """
        with self._lock:
            last = self.state.last_intel_text
        return last is None or last != instruction

    def update_compile_delta(
        self,
        *,
        step_idx: int,
        pose_xy: tuple[float, float],
        altitude_m: float,
        heading_deg: float,
        instruction: str,
        synthesize: bool = True,
    ) -> CompileTurnResult | None:
        """Follow-on operator turn: feed ``instruction`` (a new intel
        report) into the live persistent reasoners so they update
        their beliefs and re-commit a tour, then re-arm engine state from
        the result. Falls back to a fresh compile when no reasoners are armed
        (e.g. the first turn never completed). See :meth:`update_compile`.

        ``synthesize=True`` (pre-flight / pre-sweep clarification)
        re-synthesizes the whole tour. ``synthesize=False`` (mid-flight)
        re-arms the observations only; the runner then extends the live
        tour, preserving the flown prefix.
        """
        return self.update_compile(
            step_idx=step_idx,
            pose_xy=pose_xy,
            altitude_m=altitude_m,
            heading_deg=heading_deg,
            instruction=instruction,
            delta=True,
            synthesize=synthesize,
        )

    def update_compile(
        self,
        *,
        step_idx: int,
        pose_xy: tuple[float, float],
        altitude_m: float,
        heading_deg: float,
        instruction: str,
        target_xy_for_log: tuple[float, float] | None = None,
        success_radius_m: float | None = None,
        delta: bool = False,
        synthesize: bool = True,
    ) -> CompileTurnResult | None:
        """Run the parse-compile pass + per-turn artefact build.

        Returns a ``CompileTurnResult`` (``.info`` for the dashboard,
        ``.raw`` for per-turn receipt + log summary), or ``None`` when
        compile raised, when the gating predicate skips the call, or
        when a re-entrant call hits the back-pressure flag.

        Populates ``SearchSnapshot`` fields ``committed_detected_ids``,
        ``last_target_noun``,
        ``last_target_habitat``, ``last_target_spec``,
        ``last_resolved_features`` from the receipt.

        Gating: the compile is operator-NL-driven. It fires iff
        ``should_compile(instruction)`` is True (pre-flight or new intel).
        Re-entrant calls that survive the runtime gate are dropped via
        ``_active_compile`` as defense-in-depth so the worker thread
        cannot overlap a running compile.

        The engine lock is held for the duration of the compile so the
        worker thread does not race with main-thread ``update_perception``
        / ``snapshot`` calls. The gate and back-pressure flag are
        checked outside the lock so skipped calls return without
        contending.
        """
        s = self.state
        # Operator-NL gate: skip the compile entirely when the
        # instruction is unchanged from the last successful compile.
        # Returns ``None`` so the runner's drain logic treats it the
        # same as a back-pressure / failure no-op. A follow-on (delta)
        # turn always carries new intel, so it bypasses the gate.
        if not delta and not self.should_compile(instruction):
            return None
        # Quick lock to claim the compile slot. The lock is released
        # before the LLM call so perception/snapshot on the main thread
        # can keep cycling. Only the brief state mutations below
        # reacquire it.
        with self._lock:
            if s._active_compile:
                return None
            s._active_compile = True

        try:
            t_c0 = time.monotonic()
            result = None
            if delta:
                # Reuse the live persistent reasoners and feed them the new
                # intel. Falls through to a fresh compile when no reasoners
                # are armed.
                result = self._compile_delta(
                    instruction=instruction,
                    pose_xy=pose_xy,
                    altitude_m=altitude_m,
                    heading_deg=heading_deg,
                    step_idx=step_idx,
                    synthesize=synthesize,
                )
                if result is None:
                    log.info(
                        "follow-on delta: no live reasoners armed; falling "
                        "back to a fresh compile"
                    )
            if result is None:
                result = self._compile(
                    instruction=instruction,
                    pose_xy=pose_xy,
                    altitude_m=altitude_m,
                    heading_deg=heading_deg,
                    step_idx=step_idx,
                )
            with self._lock:
                # Push concept union into a SAM concept setter when supplied.
                if self._sam_concept_setter is not None:
                    try:
                        self._sam_concept_setter(result.get("sam_concepts_union") or [])
                    except Exception as e:
                        log.warning("sam concept setter failed: %s", e)

                # Stash the Stage-1 reasoner's distinguishing phrases on
                # _State so the apply-time scout citation gate can read
                # them. The compile result carries
                # ``discriminators_union`` as a list of
                # ``{"phrase": str, "kind": str}`` entries; the gate
                # only needs the phrase substrings, so flatten here.
                discriminator_phrases: list[str] = []
                for entry in result.get("discriminators_union") or []:
                    if isinstance(entry, dict):
                        phrase = entry.get("phrase")
                    else:
                        phrase = entry
                    if isinstance(phrase, str) and phrase.strip():
                        discriminator_phrases.append(phrase.strip())
                # ``discriminator_phrases`` was previously stashed on
                # ``_State._scout_discriminators`` for the scout
                # pool's apply-time citation gate; the scout is gone
                # and nothing reads this. The list is collected here
                # for downstream prompt construction only.
                del discriminator_phrases

                # Pull detected_* ids the resolver committed across all alive
                # reasoners' receipts. Populates Stage B's match-scoring set.
                ensemble = result.get("ensemble") or {}
                reasoners_payload = result.get("reasoners") or []
                alive_rids_set = {int(h) for h in (ensemble.get("alive_rids") or [])}
                this_turn_committed: set[str] = set()
                for h in reasoners_payload:
                    if int(h.get("reasoner_id", -1)) not in alive_rids_set:
                        continue
                    receipt = h.get("receipt") or {}
                    for clause in receipt.get("clauses") or []:
                        src = str(clause.get("source") or "")
                        if src.startswith("features:ids="):
                            ids_part = src[len("features:ids=") :]
                            for tok in ids_part.replace("&", "|").split("|"):
                                tok = tok.strip()
                                if tok.startswith("detected_"):
                                    this_turn_committed.add(tok)
                        fid = clause.get("feature_id") or ""
                        if isinstance(fid, str) and fid.startswith("detected_"):
                            this_turn_committed.add(fid)

                # Persist committed ids across turns (union with prior set,
                # bounded by node existence in runtime_graph).
                live_detected = {
                    nid
                    for nid, node in s.runtime_graph.nodes.items()
                    if str(getattr(node, "provenance", "")) == "detected"
                }
                s.committed_detected_ids = (
                    s.committed_detected_ids | this_turn_committed
                ) & live_detected

                if (result.get("alive_rids") or []) and not result.get("error"):
                    s.compile_seq += 1
                    s.last_intel_text = instruction

                # Fold compiler-surfaced unresolved anchors into the queue.
                s.unresolved_queue.fold_in(
                    result.get("unresolved_anchors"), step_idx=step_idx
                )
                receipt = result.get("receipt") or {}
                if receipt.get("target_noun"):
                    s.last_target_noun = str(receipt["target_noun"])
                if receipt.get("target_habitat"):
                    s.last_target_habitat = str(receipt["target_habitat"])
                if receipt:
                    s._last_receipt = dict(receipt)

                # Build target spec for the per-frame alignment scorer.
                self._build_target_spec(result=result, instruction=instruction)
                # Build resolved_features list from each valid reasoner's program.
                self._build_resolved_features(result=result, pose_xy=pose_xy)

                outstanding = s.unresolved_queue.outstanding()
                if outstanding:
                    log.info(
                        "Unresolved queue now: %s",
                        [f"'{e.anchor}'(x{e.mention_count})" for e in outstanding[:6]],
                    )

                # Capture persistent reasoners + per-reasoner
                # plans + grader weights for ``advance_at_stop``. Reset
                # the per-stop bookkeeping (status, history, queue) at
                # every compile commit so a new compile turn restarts
                # the conversation lineup.
                s.reasoners = {}
                s.reasoner_status = {}
                s.reasoner_stop_history = {}
                s.reasoner_finalized = {}
                s.reasoner_alive_rids = set()
                s.reasoner_observations = {}
                s.stop_round_seq = 0
                s.last_stop_round_step_idx = -1
                ensemble_hyps = reasoners_payload
                alive_rids_raw = set(int(h) for h in (ensemble.get("alive_rids") or []))
                for h in ensemble_hyps:
                    if not isinstance(h, dict):
                        continue
                    rid = h.get("reasoner_id")
                    if rid is None:
                        continue
                    rid = int(rid)
                    reasoner = h.get("_persistent_reasoner")
                    if reasoner is None:
                        continue
                    s.reasoners[rid] = reasoner
                    s.reasoner_status[rid] = "alive"
                    s.reasoner_stop_history[rid] = []
                    s.reasoner_finalized[rid] = dict(h)
                    if rid in alive_rids_raw:
                        s.reasoner_alive_rids.add(rid)
                    obs_list = h.get("tour_plan_observations") or []
                    s.reasoner_observations[rid] = [
                        dict(o) for o in obs_list if isinstance(o, dict)
                    ]
                    questions_list = h.get("questions") or []
                    s.reasoner_questions[rid] = [
                        dict(n) for n in questions_list if isinstance(n, dict)
                    ]
                if s.reasoners:
                    log.info(
                        "Persistent reasoners armed: %s",
                        sorted(s.reasoners.keys()),
                    )

                info = build_compile_info(
                    result=result,
                    instruction=instruction,
                    wall_s=time.monotonic() - t_c0,
                )
                return CompileTurnResult(info=info, raw=result)
        except CompileInfraError:
            # Infrastructure fault (CUDA OOM / device error in the pose
            # raycaster). The reasoners were valid; this is not a
            # compile miss. Propagate so the runner aborts loudly with
            # the attributed cause instead of degrading to None ->
            # silent empty tour.
            raise
        except IngestServerError:
            # Pre-flight union ingest hit the serverized ingest path and
            # the server was unreachable / route-not-mounted / OOM /
            # session lost. Same class of fault as CompileInfraError:
            # the reasoners were valid, this is infra, not a grounding
            # miss. Propagate so the runner aborts loud + attributed
            # rather than degrading to None -> silent empty tour.
            raise
        except Exception as e:
            log.error("  compile fail step %d: %s", step_idx, e)
            import traceback

            traceback.print_exc(limit=2)
            return None
        finally:
            with self._lock:
                s._active_compile = False

    # ------------------------------------------------------------------ #
    # Termination
    # ------------------------------------------------------------------ #

    def mark_terminated(self, step_idx: int, reason: dict | None = None) -> None:
        with self._lock:
            s = self.state
            s.terminate_step = int(step_idx)
            if reason is not None:
                s.termination_decisions.append(dict(reason))

    def predicted_target_xy(self) -> tuple[float, float] | None:
        with self._lock:
            return self.state.confirmed_target_xy

    def runtime_to_prebake_link_map(self) -> dict[str, str]:
        """Return ``{runtime_fid: prebake_fid}`` for every detected node whose
        SAM observation has been matched to a prebake feature.

        Built from the runtime ObjectGraph and ``_State._raw_to_detected``.
        Two attribution paths feed it:

          1. When the runtime mints a ``detected_<N>`` node and stamps
             ``matched_prebake_id`` on it (the cross-frame re-id path).
          2. When ``upsert_tracked_detected_batch`` short-circuits the
             ``detected_<N>`` mint because the new SAM mask falls on a
             prebake footprint (the prebake-attribution lane folds onto
             ``PrebakeEvidence`` instead). The return value of that
             batch is the prebake fid itself; ``_raw_to_detected`` then
             carries ``{sam3_1_<int>: cityref_<N>}`` directly.

        The keys include both stable ``detected_<N>`` ids and per-frame
        ``sam3_1_<int>`` track strings so a mark_table row keyed on
        either form can look up its prebake_link in O(1). Returns an
        empty dict when no links exist yet.
        """
        out: dict[str, str] = {}
        with self._lock:
            graph = self.state.runtime_graph
            raw_to_detected = dict(self.state._raw_to_detected or {})
        nodes = getattr(graph, "nodes", None) if graph is not None else None
        node_provenance: dict[str, str] = {}
        if isinstance(nodes, dict):
            for fid, node in nodes.items():
                node_provenance[str(fid)] = str(getattr(node, "provenance", "") or "")
                pb = getattr(node, "matched_prebake_id", None)
                if isinstance(pb, str) and pb:
                    out[str(fid)] = pb
        # Surface raw SAM track ids that the runtime mapped DIRECTLY to a
        # prebake fid (the short-circuit attribution lane). The target of
        # ``_raw_to_detected`` may be either a runtime ``detected_<N>``
        # (case 1 above; look up the matched_prebake_id) or the prebake
        # fid itself (case 2; the value already IS the prebake link).
        for raw_id, target_fid in raw_to_detected.items():
            target = str(target_fid)
            if target in out:
                out.setdefault(str(raw_id), out[target])
            elif node_provenance.get(target) == "prebaked":
                out[str(raw_id)] = target
                out.setdefault(target, target)
        return out

    def prebake_evidence_snapshot(
        self,
        prebake_fids: list[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return a JSON-safe snapshot of :class:`PrebakeEvidence` for the
        requested ``prebake_fids`` (or every populated prebake fid when
        ``prebake_fids`` is ``None``).

        Each value is ``{confidence_sum, observation_count, attributes,
        track_ids, evidence_refs}``. ``attributes`` is the open-vocab
        attribute-count map (e.g. ``{"color": {"gray": 6, "red": 1}}``)
        the cross-pollination sweep keys off for prebake referents.
        """
        snapshot: dict[str, dict[str, Any]] = {}
        with self._lock:
            graph = self.state.runtime_graph
        if graph is None:
            return snapshot
        try:
            from worlds.sws.graph.runtime import get_prebake_evidence
        except Exception:  # noqa: BLE001
            return snapshot
        bucket = get_prebake_evidence(graph)
        if not isinstance(bucket, dict):
            return snapshot
        wanted: set[str] | None = (
            set(prebake_fids) if prebake_fids is not None else None
        )
        for fid, ev in bucket.items():
            if wanted is not None and fid not in wanted:
                continue
            snapshot[str(fid)] = {
                "confidence_sum": float(getattr(ev, "confidence_sum", 0.0)),
                "observation_count": int(getattr(ev, "observation_count", 0)),
                "attributes": {
                    str(k): {str(vk): int(vv) for vk, vv in (v or {}).items()}
                    for k, v in (getattr(ev, "attributes", {}) or {}).items()
                },
                "track_ids": sorted(
                    str(t) for t in (getattr(ev, "track_ids", []) or [])
                ),
                "evidence_refs": list(getattr(ev, "evidence_refs", []) or []),
            }
        return snapshot

    def record_mllm_leaf_observation(
        self,
        *,
        stop_id: str,
        leaf_id: str,
        observation_dict: dict,
    ) -> None:
        """Stash a per-leaf MLLM observation for ``verify_arrival`` to read.

        Called from the runtime once per leaf at each tour stop. The
        observation dict is the serialisable form produced by
        :func:`worlds.search.parse_compile.examiner.observation_to_dict`.
        """
        if not stop_id or not leaf_id or not isinstance(observation_dict, dict):
            return
        key = (str(stop_id), str(leaf_id))
        with self._lock:
            bucket = self.state.mllm_leaf_observations.setdefault(key, [])
            entry = dict(observation_dict)
            bucket.append(entry)
            # Mirror into the monotonically-growing archive that the
            # end-of-tour judge reads. Per-stop drain only clears
            # the live bucket; the archive carries every observation
            # forward to the tour-end judge.
            self.state.mllm_leaf_observations_archive.append(entry)

    def _run_cross_pollination_sweep(
        self,
        *,
        stop_id: str,
        frame_idx: int,
    ) -> int:
        """Walk every alive reasoner's atomic question pairs against the
        runtime graph and append sweep records to
        ``_State.cross_pollinate_records``.

        Returns the number of records appended. The sweep is LLM-free;
        matching rules live in :mod:`worlds.search.parse_compile.cross_pollinate`.
        """
        from worlds.search.parse_compile.cross_pollinate import (
            build_prebake_link_classes_from_mark_table,
            cross_pollinate_evidence,
        )

        with self._lock:
            s = self.state
            runtime_graph = s.runtime_graph
            alive_h = sorted(
                h for h, status in s.reasoner_status.items() if status == "alive"
            )
            obs_by_h = {
                h: list(s.reasoner_observations.get(h) or []) for h in alive_h
            }
            questions_by_h = {
                h: [
                    dict(n)
                    for n in (s.reasoner_questions.get(h) or [])
                    if isinstance(n, dict)
                ]
                for h in alive_h
            }
            # Build the prebake_link -> SAM-class map from the most
            # recent MLLM examiner verdict's mark_table. The examiner
            # fires once per anchor at the gimbal-settle moment, so
            # taking the latest archived verdict for this stop gives
            # the engine the same frame the reasoner would see.
            mark_table_for_sweep: list[dict] = []
            for entry in reversed(s.mllm_leaf_observations_archive or []):
                if not isinstance(entry, dict):
                    continue
                if entry.get("stop_id") != stop_id:
                    continue
                mt = entry.get("mark_table") or []
                if isinstance(mt, list) and mt:
                    mark_table_for_sweep = list(mt)
                    break

        if runtime_graph is None:
            return 0

        # Resolve every active leaf-question by id against each
        # reasoner's forest. Candidate fids are the union of every
        # observation's target_fid.
        seen_leaf_ids: set[str] = set()
        active_leaves: list[dict] = []
        candidate_fids_set: set[str] = set()
        for h in alive_h:
            leaf_index = {
                n["id"]: n
                for n in questions_by_h.get(h, [])
                if isinstance(n, dict)
                and n.get("kind") == "leaf"
                and isinstance(n.get("id"), str)
            }
            for obs in obs_by_h.get(h, []):
                if not isinstance(obs, dict):
                    continue
                fid = obs.get("target_fid")
                if isinstance(fid, str) and fid:
                    candidate_fids_set.add(fid)
                for qid in obs.get("question_ids") or []:
                    if not isinstance(qid, str):
                        continue
                    leaf = leaf_index.get(qid)
                    if leaf is None:
                        continue
                    if qid in seen_leaf_ids:
                        continue
                    seen_leaf_ids.add(qid)
                    active_leaves.append(leaf)

        candidate_fids = sorted(candidate_fids_set)
        if not active_leaves or not candidate_fids:
            return 0

        candidate_world_xy: dict[str, tuple[float, float]] = {}
        for fid in candidate_fids:
            xy = self._world_xy_for_node_locked(fid)
            if xy is not None:
                candidate_world_xy[fid] = xy

        # SAM-class membership map: which class labels are currently
        # covering each prebake fid in this frame. Built from the
        # mark_table the MLLM examiner just rendered. The bridge is
        # exact set-membership — the reasoner's authored
        # ``expected_sam_classes`` intersects against this map.
        prebake_link_classes = build_prebake_link_classes_from_mark_table(
            mark_table_for_sweep
        )

        records = cross_pollinate_evidence(
            stop_id=stop_id,
            frame_idx=frame_idx,
            active_leaf_questions=active_leaves,
            candidate_fids=candidate_fids,
            runtime_graph=runtime_graph,
            candidate_world_xy=candidate_world_xy,
            prebake_link_classes=prebake_link_classes,
        )
        if not records:
            return 0
        with self._lock:
            self.state.cross_pollinate_records.extend(records)
        return len(records)

    def _drain_mllm_leaf_observations_for_stop_locked(self, stop_id: str) -> list[dict]:
        """Return (and remove) every MLLM leaf observation for ``stop_id``.

        Caller MUST hold ``self._lock``. Returns one observation per
        leaf (the most recent if a leaf fired multiple times) in
        first-fired order so the rendered evidence block matches the
        sweep sequence.
        """
        observations: list[dict] = []
        keys_to_drop: list[tuple[str, str]] = []
        for key, bucket in self.state.mllm_leaf_observations.items():
            if key[0] != stop_id or not bucket:
                continue
            observations.append(bucket[-1])
            keys_to_drop.append(key)
        for key in keys_to_drop:
            self.state.mllm_leaf_observations.pop(key, None)
        return observations

    def verify_arrival(
        self,
        *,
        stop_id: str,
        observations: list[dict],
        operator_intel: str = "",
        parser_decomposition: str = "",
        frame_idx: int = 0,
        step_idx: int = 0,
        candidate_attributes_by_fid: dict[str, dict[str, dict[str, int]]] | None = None,
    ) -> list[dict]:
        """Examiner fires on tour-stop arrival, one call per observation.

        ``observations`` is the list of ``Observation`` dicts (in
        tour.json shape) the executor wants answered at this pose.
        Each observation = ``(target_fid | target_pose, questions[],
        priority, ...)``. The examiner answers each observation
        separately so memory can track per-target predicate state, and
        a multi-target waypoint (e.g. a pose covering buildings A + B)
        produces one verdict per target.

        Returns a list of per-observation verdict dicts. Lock fires
        (and updates ``confirmed_target_xy``) when ANY observation's
        verdict satisfies the lock contract — the first one that
        clears the threshold + required-questions wins.
        """
        from worlds.search.parse_compile.examiner_agent import (
            ExaminerBundle,
            ExaminerVerdict,
            score_one_candidate_vlm,
        )

        with self._lock:
            s = self.state
            if s._examiner_memory is None:
                from worlds.search.parse_compile.examiner_agent import (
                    ExaminerMemory,
                )

                s._examiner_memory = ExaminerMemory()
            memory = s._examiner_memory
            memory.record_visit(stop_id)
            cancel_event = s._examiner_cancel

        cfg = self._cfg
        attrs_map = candidate_attributes_by_fid or {}

        # Drain per-leaf MLLM SUBAGENT observations captured during the
        # gimbal sweep over this stop. The observations ride into every
        # bundle prefix as prose answers keyed by leaf_id.
        with self._lock:
            mllm_stop_observations = self._drain_mllm_leaf_observations_for_stop_locked(
                stop_id
            )
        mllm_evidence_block = ""
        if mllm_stop_observations:
            try:
                from worlds.search.parse_compile.examiner import (
                    format_leaf_evidence_block,
                )

                mllm_evidence_block = format_leaf_evidence_block(mllm_stop_observations)
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    "mllm evidence block render failed (non-fatal): %s",
                    exc,
                )
                mllm_evidence_block = ""

        # Build a global leaf index across all reasoner forests so
        # observation.question_ids can be resolved to leaf text /
        # referent / axis. Ids are reasoner-prefixed so there are
        # no collisions across reasoners.
        leaf_index: dict[str, dict] = {}
        with self._lock:
            for nodes in (self.state.reasoner_questions or {}).values():
                for node in nodes or []:
                    if not isinstance(node, dict):
                        continue
                    if node.get("kind") != "leaf":
                        continue
                    nid = (node.get("id") or "").strip()
                    if nid:
                        leaf_index[nid] = node

        jobs: list[dict] = []
        for obs_idx, obs in enumerate(observations):
            if not isinstance(obs, dict):
                continue
            target_fid = obs.get("target_fid")
            target_pose = obs.get("target_pose")
            question_ids = [
                qid
                for qid in (obs.get("question_ids") or [])
                if isinstance(qid, str) and qid in leaf_index
            ]
            resolved_leaves = [leaf_index[qid] for qid in question_ids]
            questions = [
                str(leaf.get("text") or leaf.get("question_text") or "").strip()
                for leaf in resolved_leaves
            ]
            questions = [q for q in questions if q]
            if not questions:
                continue
            # Key for the examiner memory: the target_fid when set,
            # otherwise a deterministic pose-derived key (so multiple
            # arrivals at the same area aggregate the same way).
            if target_fid:
                key = str(target_fid)
            elif isinstance(target_pose, (list, tuple)) and len(target_pose) == 2:
                try:
                    key = (
                        f"pose::{int(round(float(target_pose[0])))}::"
                        f"{int(round(float(target_pose[1])))}"
                    )
                except (TypeError, ValueError):
                    key = "free_look"
            else:
                key = "free_look"

            # Anchor context from the runtime graph (no extra tool call
            # when we already have the centroid + category at hand).
            anchor_summary = ""
            attrs: dict[str, dict[str, int]] = {}
            crops: list[tuple[str, bytes]] = []
            with self._lock:
                node = None
                if target_fid and hasattr(s.runtime_graph, "nodes"):
                    node = s.runtime_graph.nodes.get(target_fid)
                if node is not None:
                    cat = getattr(node, "category", "?")
                    centroid = getattr(node, "centroid", None)
                    anchor_summary = f"category={cat}, centroid_grid={centroid}"
                if target_fid and target_fid in attrs_map:
                    attrs = dict(attrs_map[target_fid])
                cache_view = memory.cache_view(key)
                if mllm_evidence_block:
                    cache_view = (
                        (cache_view + "\n\n" + mllm_evidence_block)
                        if cache_view
                        else mllm_evidence_block
                    )
                if target_fid:
                    crops = self._build_examiner_crops_locked(
                        target_fid=target_fid,
                        questions=questions,
                        frame_idx=int(frame_idx),
                    )

            bundle = ExaminerBundle(
                operator_intel=operator_intel,
                parser_decomposition=parser_decomposition,
                candidate_fid=key,
                candidate_anchor_summary=anchor_summary,
                candidate_attributes_so_far=attrs,
                # Observation questions ARE the predicates the examiner
                # must answer. All questions in an observation are
                # treated as required (the reasoner opted to ask them).
                required_predicates=list(questions),
                expected_predicates=[],
                cache_view=cache_view,
                frame_idx=int(frame_idx),
                stop_id=stop_id,
                crops=crops,
            )

            with self._lock:
                ctx = self._tool_ctx_for_examiner()

            jobs.append(
                {
                    "obs_idx": int(obs_idx),
                    "target_fid": target_fid,
                    "target_pose": target_pose,
                    "question_ids": list(question_ids),
                    "resolved_leaves": [dict(leaf) for leaf in resolved_leaves],
                    "questions": list(questions),
                    "key": key,
                    "bundle": bundle,
                    "ctx": ctx,
                }
            )

        def _run_examiner_job(job: dict) -> dict:
            bundle: ExaminerBundle = job["bundle"]
            questions = list(job["questions"])
            try:
                # Single dispatch through the VL examiner. It
                # auto-falls-back to the text-only path internally when
                # ``bundle.crops`` is empty (prebake fids or
                # staleness-gated frames). One prompt surface, one
                # schema, one tune. The examiner_mode toggle was retired
                # on 2026-05-15.
                verdict = score_one_candidate_vlm(
                    bundle=bundle,
                    ctx=job["ctx"],
                    model=self._compiler.model,
                    vllm_url=self._compiler.vllm_url,
                    api_key=self._compiler.api_key,
                    cancel_event=cancel_event,
                )
            except Exception as exc:  # noqa: BLE001
                log.exception(
                    "examiner.%s worker raised %s; emitting fallback verdict",
                    bundle.candidate_fid,
                    type(exc).__name__,
                )
                verdict = ExaminerVerdict(
                    candidate_fid=str(job["key"]),
                    predicates_passed=[],
                    predicates_failed=[],
                    predicates_unknown=list(questions),
                    confidence=0.0,
                    reasoning=(
                        f"(defensive fallback: examiner worker raised "
                        f"{type(exc).__name__})"
                    ),
                    raw={"fallback": "worker_exception"},
                    n_tool_turns=0,
                )

            verdict_record = {
                "stop_id": stop_id,
                "frame_idx": int(frame_idx),
                "step_idx": int(step_idx),
                "candidate_fid": job["key"],
                "target_fid": job["target_fid"],
                "target_pose": job["target_pose"],
                "questions": list(questions),
                "question_ids": list(job["question_ids"]),
                "resolved_leaves": list(job["resolved_leaves"]),
                "memory_key": job["key"],
                "predicates_passed": list(verdict.predicates_passed),
                "predicates_failed": list(verdict.predicates_failed),
                "predicates_unknown": list(verdict.predicates_unknown),
                "confidence": float(verdict.confidence),
                "reasoning": verdict.reasoning,
                "n_tool_turns": int(verdict.n_tool_turns or 0),
                "n_crops": int(len(bundle.crops)),
            }
            return {
                "obs_idx": int(job["obs_idx"]),
                "questions": questions,
                "verdict": verdict,
                "record": verdict_record,
            }

        results_by_obs_idx: dict[int, dict] = {}
        max_workers = max(1, int(getattr(cfg, "runtime_examiner_max_concurrent", 1)))
        if len(jobs) > 1 and max_workers > 1:
            worker_count = min(max_workers, len(jobs))
            log.info(
                "examiner fanout stop=%s observations=%d workers=%d",
                stop_id,
                len(jobs),
                worker_count,
            )
            with ThreadPoolExecutor(
                max_workers=worker_count,
                thread_name_prefix="runtime-examiner",
            ) as pool:
                future_to_idx = {
                    pool.submit(_run_examiner_job, job): int(job["obs_idx"])
                    for job in jobs
                }
                for fut in as_completed(future_to_idx):
                    results_by_obs_idx[future_to_idx[fut]] = fut.result()
        else:
            for job in jobs:
                results_by_obs_idx[int(job["obs_idx"])] = _run_examiner_job(job)

        verdicts: list[dict] = []
        for obs_idx in sorted(results_by_obs_idx):
            result = results_by_obs_idx[obs_idx]
            verdict = result["verdict"]
            questions = list(result["questions"])
            verdict_record = dict(result["record"])
            with self._lock:
                # Fold the verdict into the per-candidate cache so the
                # next stop's examiner prompt can read the cross-stop
                # predicate history. The serializable archive is what
                # tour-end judgment reads. Parallel examiner calls
                # use the same stop-start memory snapshot; updates are
                # applied here in observation order for deterministic
                # archive/memory state.
                self.state._examiner_memory.update_from_verdict(
                    verdict,
                    required_predicates=questions,
                    step_idx=step_idx,
                )
                self.state._examiner_verdict_archive.append(dict(verdict_record))
            verdicts.append(verdict_record)

        return verdicts

    def _examiner_mask_entries_for_target_locked(
        self,
        target_fid: str,
        masks: dict[str, dict[str, Any]],
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return current-frame mask entries that can verify ``target_fid``.

        Runtime masks are keyed by the concrete detected node id. When
        an observation targets a prebake fid, follow the runtime node's
        ``matched_prebake_id`` stamp so the examiner still receives the
        fresh SAM crop for that physical object.
        """

        if not target_fid:
            return []
        direct = masks.get(target_fid)
        if direct is not None:
            return [(target_fid, direct)]

        runtime_nodes = getattr(getattr(self.state, "runtime_graph", None), "nodes", {})
        out: list[tuple[str, dict[str, Any], int]] = []
        seen: set[str] = set()
        for mask_fid, entry in masks.items():
            if mask_fid in seen:
                continue
            node = (
                runtime_nodes.get(mask_fid) if hasattr(runtime_nodes, "get") else None
            )
            mapped = str(getattr(node, "matched_prebake_id", "") or "")
            if mapped != target_fid:
                continue
            mask_pixels = entry.get("mask") if isinstance(entry, dict) else None
            try:
                area = int(np.asarray(mask_pixels).astype(bool).sum())
            except (TypeError, ValueError):
                area = 0
            seen.add(mask_fid)
            out.append((mask_fid, entry, area))
        out.sort(key=lambda item: (-item[2], item[0]))
        return [(mask_fid, entry) for mask_fid, entry, _area in out]

    def _build_examiner_crops_locked(
        self,
        *,
        target_fid: str,
        questions: list[str],
        frame_idx: int,
    ) -> list[tuple[str, bytes]]:
        """Return JPEG crops backing the observation, or ``[]`` if none.

        Caller must already hold ``self._lock``. The crop list mirrors
        the staleness guarantee on ``_State.last_perception_step_idx``:
        a frame from a different stop (delta > 1 step) yields no crops
        and the examiner falls back to the text path inside
        ``score_one_candidate_vlm``.
        """

        s = self.state
        frames = s.last_sensor_frames_rgb
        masks = s.last_detection_pixel_masks
        last_step = s.last_perception_step_idx
        if frames is None or not masks or last_step is None:
            return []
        if abs(int(frame_idx) - int(last_step)) > 1:
            return []
        entries = self._examiner_mask_entries_for_target_locked(target_fid, masks)
        if not entries:
            return []
        from worlds.perception.crop import crop_for_mask

        # The label captures the question intent so the model knows the
        # crop maps to THIS observation, not a coincidental neighbour.
        question_hint = "+".join(q[:32] for q in questions[:2]) or "(no questions)"
        crops: list[tuple[str, bytes]] = []
        for source_fid, entry in entries[:4]:
            wedge_idx = int(entry.get("wedge_idx", 0))
            mask_pixels = entry.get("mask")
            if mask_pixels is None or not (0 <= wedge_idx < len(frames)):
                continue
            frame = frames[wedge_idx]
            if frame is None:
                continue
            jpeg = crop_for_mask(frame, mask_pixels)
            if jpeg is None:
                continue
            label = (
                f"candidate={target_fid} source_mask={source_fid} "
                f"wedge={wedge_idx} q={question_hint!r}"
            )
            crops.append((label, jpeg))
        return crops

    def advance_at_stop(
        self,
        *,
        stop_id: str,
        pose_xy: tuple[float, float],
        alt_m: float,
        heading_deg: float,
        observations: list[dict],
        step_idx: int,
        operator_intel: str = "",
        parser_decomposition: str = "",
        frame_idx: int = 0,
        candidate_attributes_by_fid: dict[str, dict[str, dict[str, int]]] | None = None,
        workdir: Path | str | None = None,
    ) -> None:
        """One round of the persistent-reasoner conversation on stop arrival.

        Sequence:

          1. Call :meth:`verify_arrival` to score the stop's observations
             against the current runtime graph + SAM votes; the
             per-observation verdicts feed the top half of the stop
             decision packet.
          2. Run the cross-pollination sweep so the next stop's decision
             packet renders sibling-reasoner evidence alongside this
             stop's MLLM verdicts.
          3. For each alive reasoner build the stop decision
             packet from the examiner verdicts and call
             :func:`reasoner_loop.advance_reasoner_one_round`. The reasoner
             commits one ``record_evidence`` (overwrites
             ``_State.reasoner_candidates[rid]`` with the current
             ranked list) or carries on (prior list stays in place).
             Reasoners are immortal across stops; the tour is
             immutable mid-flight.
          4. Persist per-reasoner evidence under
             ``compile/turn_<NNNN>/stop_<NNN>/`` for the SPA +
             post-mortem and mirror the rank-0 narrative into
             ``flight/turns/turn_<NNNN>/h<rid>/evidence.json`` for the
             live recorder.

        Returns ``None``: no per-stop commit fires. The runner calls
        :meth:`judge_tour_end` at tour exhaustion to commit a
        target across reasoners.
        """
        prep = self.advance_at_stop_prep(
            stop_id=stop_id,
            pose_xy=pose_xy,
            alt_m=alt_m,
            heading_deg=heading_deg,
            observations=observations,
            step_idx=step_idx,
            operator_intel=operator_intel,
            parser_decomposition=parser_decomposition,
            frame_idx=frame_idx,
            candidate_attributes_by_fid=candidate_attributes_by_fid,
        )
        with self._lock:
            alive_h = sorted(self.state.reasoner_alive_rids or set())
        replies: dict[int, Any] = {}
        packets_by_rid: dict[int, str] = {}
        for rid in alive_h:
            reply, packet = self.advance_at_stop_reasoner_for_rid(
                rid=rid, prep_record=prep
            )
            if packet is not None:
                packets_by_rid[rid] = packet
            if reply is not None:
                replies[rid] = reply
        self.advance_at_stop_finalize(
            prep_record=prep,
            alive_h=alive_h,
            replies_by_rid=replies,
            packets_by_rid=packets_by_rid,
            workdir=workdir,
        )
        return None

    def advance_at_stop_prep(
        self,
        *,
        stop_id: str,
        pose_xy: tuple[float, float],
        alt_m: float,
        heading_deg: float,
        observations: list[dict],
        step_idx: int,
        operator_intel: str = "",
        parser_decomposition: str = "",
        frame_idx: int = 0,
        candidate_attributes_by_fid: dict[str, dict[str, dict[str, int]]] | None = None,
    ) -> "StopPrep":
        """Shared per-stop prep: examiner + cross-pollination + verdict
        pairing + tool context.

        Called exactly ONCE per stop, in tour order, by every caller
        (the serial :meth:`advance_at_stop` composition and the
        compliant-parallel dispatch). All ``_State`` mutation here —
        ``verify_arrival``'s ``ExaminerMemory`` updates + anchor-
        observation drain, and ``_run_cross_pollination_sweep``'s
        ``_State.cross_pollinate_records`` append — therefore fires
        once per stop in deterministic tour order, never racing across
        concurrent stop threads. The returned record is immutable; the
        per-reasoner rounds read it without any further shared
        per-stop work.
        """
        # Step 1: examiner per observation (predicate verdicts).
        verdicts = self.verify_arrival(
            stop_id=stop_id,
            observations=observations,
            operator_intel=operator_intel,
            parser_decomposition=parser_decomposition,
            frame_idx=frame_idx,
            step_idx=step_idx,
            candidate_attributes_by_fid=candidate_attributes_by_fid,
        )

        # Step 2: cross-pollination sweep. Walk every active atomic
        # question pair across every alive reasoner against the runtime
        # graph's attribute_votes and geometry. Records flow into
        # ``_State.cross_pollinate_records`` for the next stop's decision
        # packet renderer and into the judge's atomic evidence
        # table.
        try:
            self._run_cross_pollination_sweep(stop_id=stop_id, frame_idx=int(frame_idx))
        except Exception as exc:  # noqa: BLE001
            log.warning("cross_pollinate sweep raised (non-fatal): %s", exc)

        # Pair observations with their verdicts in input order. Observations
        # whose questions were empty produced no verdict; pair them with an
        # empty verdict so the packet still lists them.
        verdict_by_idx: dict[int, dict] = {}
        v_iter = iter(verdicts)
        for i, obs in enumerate(observations):
            if not isinstance(obs, dict):
                continue
            qids = [
                qid
                for qid in (obs.get("question_ids") or [])
                if isinstance(qid, str) and qid.strip()
            ]
            if not qids:
                continue
            try:
                verdict_by_idx[i] = next(v_iter)
            except StopIteration:
                break

        observations_with_verdicts: list[dict] = []
        for i, obs in enumerate(observations):
            if not isinstance(obs, dict):
                continue
            observations_with_verdicts.append(
                {
                    "observation": dict(obs),
                    "verdict": verdict_by_idx.get(i, {}),
                }
            )

        with self._lock:
            ctx = self._tool_ctx_for_examiner()

        return StopPrep(
            stop_id=stop_id,
            step_idx=int(step_idx),
            pose_xy=(float(pose_xy[0]), float(pose_xy[1])),
            alt_m=float(alt_m),
            heading_deg=float(heading_deg),
            observations_with_verdicts=observations_with_verdicts,
            ctx=ctx,
        )

    def advance_at_stop_reasoner_for_rid(
        self,
        *,
        rid: int,
        prep_record: "StopPrep",
    ) -> tuple[Any | None, str | None]:
        """One persistent-reasoner round for ``rid`` against the
        immutable ``prep_record`` from :meth:`advance_at_stop_prep`.

        Returns ``(reply, packet)``; ``(None, None)`` means the round
        was skipped (idempotency guard already saw this stop for this
        rid, or the reasoner has no reasoner). The per-reasoner lock
        serialises rounds against the SAME rid; distinct rids carry
        independent ``Reasoner`` transcripts and run concurrently.
        """
        from worlds.search.parse_compile.homework_packets import (
            build_stop_decision_packet,
        )
        from worlds.search.parse_compile.reasoner_loop import (
            advance_reasoner_one_round,
        )

        stop_id = prep_record.stop_id
        step_idx = prep_record.step_idx
        pose_xy = prep_record.pose_xy
        alt_m = prep_record.alt_m
        heading_deg = prep_record.heading_deg
        observations_with_verdicts = prep_record.observations_with_verdicts
        ctx = prep_record.ctx

        with self._lock:
            reasoner = self.state.reasoners.get(rid)
            history_list = self.state.reasoner_stop_history.setdefault(rid, [])
            if stop_id in history_list:
                # Idempotency guard: same stop, same reasoner — skip.
                return (None, None)
            history_list.append(stop_id)
            grounded = set()
            finalized = self.state.reasoner_finalized.get(rid) or {}
            receipt = finalized.get("stage2_receipt") or {}
            for binding in receipt.get("bindings") or []:
                if not isinstance(binding, dict):
                    continue
                for cand in binding.get("candidates") or []:
                    fid = cand.get("feature_id") if isinstance(cand, dict) else None
                    if isinstance(fid, str) and fid:
                        grounded.add(fid)
        evidence_grounded_fids: set[str] = set()

        def _add_evidence_grounded(fid: object) -> None:
            if not isinstance(fid, str):
                return
            clean = fid.strip()
            if not clean or clean == "free_look" or clean.startswith("pose::"):
                return
            evidence_grounded_fids.add(clean)

        for entry in observations_with_verdicts:
            if not isinstance(entry, dict):
                continue
            obs = entry.get("observation") or {}
            if isinstance(obs, dict):
                _add_evidence_grounded(obs.get("target_fid"))
            verdict = entry.get("verdict") or {}
            if isinstance(verdict, dict):
                for key in ("candidate_fid", "target_fid", "memory_key"):
                    _add_evidence_grounded(verdict.get(key))
        if evidence_grounded_fids:
            grounded.update(evidence_grounded_fids)
        if reasoner is None:
            return (None, None)

        # Build the question-tree / atomic / sweep rollups for this
        # reasoner's view of the stop. The block walks the live
        # verdict + sweep archives so the reasoner sees what every
        # prior stop has produced, grouped under each leaf in its
        # Question forest.
        questions_for_h = list(self.state.reasoner_questions.get(rid) or [])
        valid_leaf_ids_for_h: set[str] = {
            str(n.get("id"))
            for n in questions_for_h
            if isinstance(n, dict) and n.get("kind") == "leaf" and n.get("id")
        }
        candidate_fids: list[str] = []
        atomic_rollup_by_fid: dict[str, dict[str, list[dict]]] = {}
        sweep_by_fid: dict[str, list[dict]] = {}
        scene_scout_by_fid: dict[str, list[dict]] = {}
        # Per-leaf prose answers (most-recent wins) keyed by leaf_id
        # for the per-observation block in the stop decision packet.
        mllm_evidence_by_leaf: dict[str, str] = {}
        with self._lock:
            obs_for_h = self.state.reasoner_observations.get(rid) or []
            for obs in obs_for_h:
                if not isinstance(obs, dict):
                    continue
                fid = obs.get("target_fid")
                if isinstance(fid, str) and fid and fid not in candidate_fids:
                    candidate_fids.append(fid)
            import re as _re

            _detected_re = _re.compile(r"\bdetected_\d+\b")
            for arch_entry in self.state.mllm_leaf_observations_archive or []:
                if not isinstance(arch_entry, dict):
                    continue
                fid = arch_entry.get("anchor_fid")
                if not isinstance(fid, str) or not fid:
                    continue
                _add_evidence_grounded(fid)
                qid = (arch_entry.get("leaf_id") or "").strip()
                if not qid:
                    continue
                # Only surface answers whose leaf belongs to this
                # reasoner's forest; other reasoners' leaves live in
                # their own prefixed namespace.
                if qid not in valid_leaf_ids_for_h:
                    continue
                arch_stop = arch_entry.get("stop_id") or ""
                spec = arch_entry.get("view_spec") or {}
                prose = arch_entry.get("prose_answer") or ""
                bucket = atomic_rollup_by_fid.setdefault(fid, {})
                bucket.setdefault(qid, []).append(
                    {
                        "question_id": qid,
                        "question_text": arch_entry.get("question_text") or "",
                        "referent_fid": fid,
                        "attribute_axis": arch_entry.get("attribute_axis") or "other",
                        "prose_answer": prose,
                        "stop_id": arch_stop,
                        "view_band": str(spec.get("band", "any")),
                        "view_face": str(spec.get("face", "any")),
                        "source": "mllm",
                    }
                )
                if isinstance(prose, str) and prose.strip():
                    mllm_evidence_by_leaf[qid] = prose
                # ``detected_*`` ids the MLLM mentioned in prose are
                # valid grounding targets for ``record_evidence`` — a
                # heuristic scan replaces the prior structured
                # ``evidence_mask_fids`` citation channel. Catalogue
                # ids stay gated by Stage 2 bindings (above).
                if isinstance(prose, str) and prose:
                    for det_fid in _detected_re.findall(prose):
                        grounded.add(det_fid)
            for rec in self.state.cross_pollinate_records or []:
                if not isinstance(rec, dict):
                    continue
                qid = rec.get("question_id") or ""
                if qid and qid not in valid_leaf_ids_for_h:
                    continue
                fid = rec.get("candidate_fid") or rec.get("anchor_fid")
                if not isinstance(fid, str) or not fid:
                    continue
                _add_evidence_grounded(fid)
                sweep_by_fid.setdefault(fid, []).append(rec)
            # Dual-node mode: a runtime ``detected_<N>`` node that resolves
            # to a real world_xy is grounded by OBSERVATION, not by a reasoner
            # tool lookup, so it is a valid ``record_evidence`` target. The
            # MLLM-prose id scan above only catches detections the examiner
            # happened to name; this admits every observed object so the
            # reasoner can commit, say, the operator's car even though the MLLM
            # described it in prose without citing its internal id.
            if os.environ.get("WORLD_STATE_DUAL_NODE_DETECTION"):
                rg = self.state.runtime_graph
                if rg is not None and hasattr(rg, "nodes"):
                    for _det_fid, _det_node in rg.nodes.items():
                        if getattr(_det_node, "provenance", "") != "detected":
                            continue
                        if self._world_xy_for_node_locked(_det_fid) is not None:
                            grounded.add(_det_fid)
            prior_extension_request = self.state.judge_last_extension
        if evidence_grounded_fids:
            grounded.update(evidence_grounded_fids)
        # Resolve observation question_ids into leaf payloads so the
        # per-observation block in the decision packet shows the
        # reasoner what it actually asked about.
        leaf_index_for_h: dict[str, dict] = {
            str(n["id"]): n
            for n in questions_for_h
            if isinstance(n, dict)
            and n.get("kind") == "leaf"
            and isinstance(n.get("id"), str)
        }
        obs_with_verdicts_resolved: list[dict] = []
        for entry in observations_with_verdicts:
            obs_dict = dict(entry.get("observation") or {})
            obs_dict["resolved_leaves"] = [
                leaf_index_for_h[qid]
                for qid in obs_dict.get("question_ids") or []
                if isinstance(qid, str) and qid in leaf_index_for_h
            ]
            obs_with_verdicts_resolved.append(
                {"observation": obs_dict, "verdict": entry.get("verdict") or {}}
            )

        packet = build_stop_decision_packet(
            stop_id=stop_id,
            pose_xy=(float(pose_xy[0]), float(pose_xy[1])),
            alt_m=float(alt_m),
            heading_deg=float(heading_deg),
            step_idx=int(step_idx),
            observations_with_verdicts=obs_with_verdicts_resolved,
            questions=questions_for_h,
            candidate_fids=candidate_fids,
            atomic_rollup_by_fid=atomic_rollup_by_fid,
            sweep_by_fid=sweep_by_fid,
            scene_scout_by_fid=scene_scout_by_fid,
            mllm_evidence_by_leaf=mllm_evidence_by_leaf,
            prior_extension_request=prior_extension_request,
        )

        captured_rid = rid

        def _record_high_level_scores(
            scores: list[dict],
            _rid: int = captured_rid,
        ) -> None:
            with self._lock:
                bucket = self.state.reasoner_question_scores.setdefault(int(_rid), {})
                for entry in scores or []:
                    if not isinstance(entry, dict):
                        continue
                    cand = str(entry.get("candidate_fid") or "").strip()
                    qid = str(entry.get("question_id") or "").strip()
                    if not cand or not qid:
                        continue
                    record = dict(entry)
                    record["stop_id"] = stop_id
                    record["source"] = "agent"
                    bucket.setdefault(cand, []).append(record)

        try:
            with self._get_per_reasoner_lock(rid):
                reply = advance_reasoner_one_round(
                    reasoner=reasoner,
                    user_message=packet,
                    ctx=ctx,
                    grounded_fids=grounded,
                    valid_leaf_ids=valid_leaf_ids_for_h,
                    id_remap={},
                    on_high_level_scores=_record_high_level_scores,
                    max_tool_turns=int(
                        getattr(self._cfg, "agent_max_tool_turns_per_stop", 6)
                    ),
                    rid_tag=f"r{rid}",
                )
        except Exception as exc:  # noqa: BLE001
            log.exception(
                "advance_reasoner_one_round raised for h%d at %s",
                rid,
                stop_id,
            )
            from worlds.search.parse_compile.reasoner_loop import (
                CarryOnReply,
            )

            reply = CarryOnReply(note=f"exception: {exc}")
        return (reply, packet)

    def advance_at_stop_finalize(
        self,
        *,
        prep_record: "StopPrep",
        alive_h: list[int],
        replies_by_rid: dict[int, Any],
        packets_by_rid: dict[int, str],
        workdir: Path | str | None = None,
    ) -> None:
        """Fold the per-rid replies into ``_State`` and persist the
        per-stop artefacts. Called exactly ONCE per stop, in tour
        order, after every per-rid reasoner round for the stop has
        finished. ``stop_round_seq`` therefore advances once per stop
        in deterministic tour order, matching the serial path.
        """
        from worlds.search.parse_compile.reasoner_loop import (
            RecordEvidenceReply,
        )

        stop_id = prep_record.stop_id
        step_idx = prep_record.step_idx
        pose_xy = prep_record.pose_xy
        alt_m = prep_record.alt_m
        heading_deg = prep_record.heading_deg
        observations_with_verdicts = prep_record.observations_with_verdicts

        # Carry-on replies leave the prior candidate list in place; the
        # tour is immutable mid-flight so there is no observation /
        # plan mutation here. The candidate list overwrite IS the
        # commit; the end-of-tour judge reads it.
        with self._lock:
            s = self.state
            for rid, reply in replies_by_rid.items():
                if isinstance(reply, RecordEvidenceReply):
                    s.reasoner_candidates[int(rid)] = list(reply.candidates)
            s.stop_round_seq += 1
            s.last_stop_round_step_idx = int(step_idx)
            stop_seq_idx = int(s.stop_round_seq - 1)
            compile_turn = int(s.compile_seq)

        # Persist per-stop artefacts under
        # ``compile/turn_<turn>/stop_<stop_seq>/`` and per-reasoner
        # evidence under ``flight/turns/turn_<turn>/h<rid>/evidence.json``.
        # The ``flight/turns/.../evidence.json`` mirror is the SPA-facing
        # rank-evolution surface the judge reads at tour end.
        if workdir is not None:
            try:
                stop_dir = (
                    Path(workdir)
                    / "compile"
                    / f"turn_{max(0, compile_turn - 1):04d}"
                    / f"stop_{stop_seq_idx:03d}"
                )
                payload = {
                    "stop_id": stop_id,
                    "step_idx": int(step_idx),
                    "pose_xy": [float(pose_xy[0]), float(pose_xy[1])],
                    "alt_m": float(alt_m),
                    "heading_deg": float(heading_deg),
                    "observations_with_verdicts": observations_with_verdicts,
                    "replies": {
                        str(rid): _stop_reply_to_dict(reply)
                        for rid, reply in replies_by_rid.items()
                    },
                }
                self._atomic_write_json(stop_dir / "stop_round.json", payload)
                for rid, reply in replies_by_rid.items():
                    self._atomic_write_json(
                        stop_dir / "agent_replies" / f"r{rid}.json",
                        {
                            "h_index": int(rid),
                            "stop_id": stop_id,
                            "reply": _stop_reply_to_dict(reply),
                            "packet": packets_by_rid.get(rid, ""),
                        },
                    )
                # SPA-facing evidence mirror. Overwrites per stop; this
                # file's contents at tour end ARE the judge's view
                # of each reasoner's current best candidate list.
                with self._lock:
                    candidates_by_rid = {
                        int(rid): list(
                            self.state.reasoner_candidates.get(int(rid)) or []
                        )
                        for rid in alive_h
                    }
                flight_turn_dir = (
                    Path(workdir)
                    / "flight"
                    / "turns"
                    / f"turn_{max(0, compile_turn - 1):04d}"
                )
                for rid, cands in candidates_by_rid.items():
                    reply = replies_by_rid.get(rid)
                    rationale = (
                        reply.rationale
                        if isinstance(reply, RecordEvidenceReply)
                        else ""
                    )
                    cand_dicts = [_candidate_belief_to_dict(c) for c in cands]
                    leader_dict = cand_dicts[0] if cand_dicts else None
                    alt_dicts = cand_dicts[1:] if len(cand_dicts) > 1 else []
                    self._atomic_write_json(
                        flight_turn_dir / f"r{rid}" / "evidence.json",
                        {
                            "h_index": int(rid),
                            "stop_id": stop_id,
                            "step_idx": int(step_idx),
                            "stop_seq_idx": stop_seq_idx,
                            "rationale": rationale,
                            "leader": leader_dict,
                            "alternatives": alt_dicts,
                            "candidates": cand_dicts,
                        },
                    )
            except Exception:
                log.exception("stop_round persistence write failed for %s", stop_id)

        return None

    def _get_per_reasoner_lock(self, rid: int) -> threading.Lock:
        """Lazily create + return the non-reentrant ``threading.Lock``
        guarding rid's ``Reasoner`` transcript. Two concurrent
        stop-round threads for the same rid serialise through this
        lock; different rids proceed in parallel. The meta-lock guards
        the dict mutation only and is released before the returned
        lock is acquired."""
        key = int(rid)
        with self._stop_round_locks_meta:
            lock = self._stop_round_per_reasoner_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._stop_round_per_reasoner_locks[key] = lock
        return lock

    def _tool_ctx_for_examiner(self):
        """Build a :class:`ToolContext` the examiner can run tool calls against.

        Mirrors the per-reasoner context the Stage-2 reasoner used: the
        prebake graph + runtime graph (shared mutable reference), the
        per-episode ``_scout_tool_cache`` (shared with the grader so
        examiner queries land on cache-hit), and the tile metadata for
        spatial filters. ``grid_shape`` is unused by the tool surface
        the examiner touches (``search_features`` /
        ``get_feature_context`` read graph-only); the (0, 0)
        placeholder follows the scout pool's
        convention at agentic.py:3514.
        """
        from worlds.search.llm.tools import ToolContext

        s = self.state
        cell_size_m = self._cell_size_m
        return ToolContext(
            scene=[],
            grid_shape=(0, 0),
            features=self._base_features or {},
            graph=s.runtime_graph,
            tile_name=self._tile_name,
            tile_origin_xy=self._tile_origin_xy,
            cell_size_m=cell_size_m,
            llm_base_url=self._compiler.vllm_url,
            llm_model=self._compiler.model,
            tool_result_cache=None,
            tool_cache_counters=None,
        )

    def snapshot(self) -> SearchSnapshot:
        with self._lock:
            s = self.state
            return SearchSnapshot(
                runtime_graph=s.runtime_graph,
                evidence_log=tuple(s.evidence_log),
                thread_history=tuple(s.thread_history),
                committed_detected_ids=frozenset(s.committed_detected_ids),
                last_target_noun=s.last_target_noun,
                last_target_habitat=s.last_target_habitat,
                last_target_spec=s.last_target_spec,
                last_resolved_features=tuple(s.last_resolved_features),
                locked_detection_id=s.locked_detection_id,
                confirmed_target_xy=s.confirmed_target_xy,
                lock_step=s.lock_step,
                terminate_step=s.terminate_step,
                lock_lost_step=s.lock_lost_step,
                lock_decision=dict(s.lock_decision) if s.lock_decision else None,
                lock_phase=s.lock_phase,
                committed_descent_xy=s.committed_descent_xy,
                adaptive_paint_layers=tuple(s.adaptive_paint_layers),
                retracted_paint_ids=frozenset(s.retracted_paint_ids),
                last_scout_step=s.last_scout_step,
                last_orchestrator_step=s.last_orchestrator_step,
                last_termination_step=s.last_termination_step,
                termination_decisions=tuple(s.termination_decisions),
                lock_fired_this_step=s.lock_fired_this_step,
                planned_rollout_xy=tuple(s.planned_rollout_xy),
                unresolved_outstanding=tuple(s.unresolved_queue.outstanding()),
                commit_diagnostics=(
                    dict(s.last_commit_diagnostics)
                    if s.last_commit_diagnostics is not None
                    else None
                ),
                compile_seq=s.compile_seq,
            )

    def set_planned_rollout(self, rollout: list[tuple[float, float]]) -> None:
        """Stash the planner's most recent multi-hop rollout so the
        snapshot exposes it for the recorder's planned_route overlay."""
        with self._lock:
            self.state.planned_rollout_xy = list(rollout)

    # ------------------------------------------------------------------ #
    # Commit predicate (PR2): planner-side descend_and_land trigger
    # ------------------------------------------------------------------ #

    def compute_commit_diagnostics(
        self,
        *,
        step_idx: int,
        pose_xy: tuple[float, float],
        bounds_min: tuple[float, float],
        cell_size_m: float,
        fov_m: float,
        scout_evidence_count: int,
    ) -> dict:
        """Update per-frame commit diagnostics and return a JSON-safe dict.

        Tracks: dwell_ticks_top_cell (consecutive frames within
        commit_dwell_radius_m of the current belief peak),
        observed_mass_fraction (cumulative belief mass under any
        observed cell), distance_to_belief_peak_m, top_cell_xy,
        scout_evidence_count.
        """
        with self._lock:
            return self._compute_commit_diagnostics_locked(
                step_idx=step_idx,
                pose_xy=pose_xy,
                bounds_min=bounds_min,
                cell_size_m=cell_size_m,
                fov_m=fov_m,
                scout_evidence_count=scout_evidence_count,
            )

    def _compute_commit_diagnostics_locked(
        self,
        *,
        step_idx: int,
        pose_xy: tuple[float, float],
        bounds_min: tuple[float, float],
        cell_size_m: float,
        fov_m: float,
        scout_evidence_count: int,
    ) -> dict:
        s = self.state
        del step_idx, pose_xy, bounds_min, cell_size_m, fov_m
        # Belief-grid driven commit diagnostics were tied to the canvas
        # peak. With the canvas gone, the commit decision flows through
        # the cross-reasoner judge at tour-end. We still publish
        # an empty diagnostics dict so the dashboard schema stays
        # stable.
        diag = {
            "dwell_ticks_top_cell": 0,
            "observed_mass_fraction": 0.0,
            "distance_to_belief_peak_m": float("nan"),
            "top_cell_xy": None,
            "scout_evidence_count": int(scout_evidence_count),
            "belief_peak_value": 0.0,
        }
        s.last_commit_diagnostics = diag
        return diag

    def evaluate_commit_predicate(self, *, step_idx: int) -> dict | None:
        """Return a commit decision dict when the planner-side predicate
        fires, else None.

        Predicate: observed_mass_fraction >= threshold AND dwell_ticks
        >= threshold AND scout_evidence_count >= threshold AND no scout
        lock active AND no prior commit fired.
        """
        with self._lock:
            s = self.state
            if s.confirmed_target_xy is not None:
                return None  # scout already locked
            if s.commit_step is not None:
                return None  # planner already committed
            diag = s.last_commit_diagnostics
            if diag is None:
                return None
            if diag["observed_mass_fraction"] < float(
                self._cfg.commit_observed_mass_fraction_threshold
            ):
                return None
            if diag["dwell_ticks_top_cell"] < int(
                self._cfg.commit_dwell_ticks_threshold
            ):
                return None
            if diag["scout_evidence_count"] < int(
                self._cfg.commit_scout_evidence_threshold
            ):
                return None
            return {
                "step": int(step_idx),
                "trigger_reason": "planner_commit",
                "target_xy": diag["top_cell_xy"],
                "diagnostics": dict(diag),
            }

    def inject_planner_commit(
        self,
        *,
        step_idx: int,
        target_xy: tuple[float, float],
        decision: dict,
    ) -> None:
        """Inject a planner-side commit, mirroring the scout target_lock
        path. Sets confirmed_target_xy + lock_step + lock_decision so the
        episode runner's existing descent path takes over.
        """
        with self._lock:
            s = self.state
            if s.confirmed_target_xy is not None:
                return
            s.confirmed_target_xy = (float(target_xy[0]), float(target_xy[1]))
            s.lock_step = int(step_idx)
            s.last_termination_step = int(step_idx)
            s.lock_fired_this_step = True
            s.commit_step = int(step_idx)
            s.commit_decision = dict(decision)
            s.lock_decision = {
                "trigger_reason": decision.get("trigger_reason", "planner_commit"),
                "world_xy": [s.confirmed_target_xy[0], s.confirmed_target_xy[1]],
                "lock_step": int(step_idx),
                "diagnostics": decision.get("diagnostics") or {},
                "examiner": decision.get("examiner"),
            }
            s.termination_decisions.append(
                {
                    "step": int(step_idx),
                    "decision": "confirm",
                    "trigger_reason": decision.get("trigger_reason", "planner_commit"),
                    "drone_xy": list(s.confirmed_target_xy),
                    "diagnostics": decision.get("diagnostics") or {},
                    "examiner": decision.get("examiner"),
                }
            )
            log.info(
                "PLANNER COMMIT step=%d xy=(%.1f, %.1f) reason=%s diag=%s",
                int(step_idx),
                s.confirmed_target_xy[0],
                s.confirmed_target_xy[1],
                decision.get("trigger_reason", "planner_commit"),
                decision.get("diagnostics") or {},
            )

    # ------------------------------------------------------------------ #
    # Internal phase helpers
    # ------------------------------------------------------------------ #

    # SAM 3.1 video masklet accumulator. Voxel unions per track persist
    # until the track is unseen for this many frames; then we evict so
    # the dict doesn't grow unbounded over a long episode.
    ACCUMULATOR_MAX_AGE_FRAMES = 50

    def _accumulate_track_voxels(
        self,
        track_id: str,
        voxel_set_now: np.ndarray | None,
        voxel_z_range_now: tuple[float, float] | None,
        *,
        frame_idx: int,
    ) -> tuple[np.ndarray | None, tuple[float, float] | None]:
        """Union the current frame's voxel set with this track's running
        accumulator. Returns ``(accumulated_voxels, accumulated_z_range)``.

        First sighting of a track installs the current frame as the
        accumulator. Subsequent frames union via ``np.unique`` so the
        voxel set monotonically grows as the drone observes the masklet
        from more angles. The matcher consumes this accumulated set, so
        asymmetric coverage against a candidate prebake improves with
        each frame.
        """
        if (
            voxel_set_now is None
            or voxel_set_now.shape[0] == 0
            or voxel_z_range_now is None
        ):
            return None, None
        prior = self.state._track_voxel_sets.get(track_id)
        if prior is None:
            voxels = np.asarray(voxel_set_now, dtype=np.int32).reshape(-1, 3)
            z_lo = float(voxel_z_range_now[0])
            z_hi = float(voxel_z_range_now[1])
        else:
            voxels = np.concatenate(
                [
                    np.asarray(prior["voxels"], dtype=np.int32).reshape(-1, 3),
                    np.asarray(voxel_set_now, dtype=np.int32).reshape(-1, 3),
                ],
                axis=0,
            )
            voxels = np.unique(voxels, axis=0)
            z_lo = min(float(prior["z_min_m"]), float(voxel_z_range_now[0]))
            z_hi = max(float(prior["z_max_m"]), float(voxel_z_range_now[1]))
        self.state._track_voxel_sets[track_id] = {
            "voxels": voxels,
            "z_min_m": z_lo,
            "z_max_m": z_hi,
            "last_frame": int(frame_idx),
        }
        return voxels, (z_lo, z_hi)

    def _evict_stale_track_voxels(self, *, current_frame: int) -> None:
        """Drop accumulator entries not refreshed in
        ``ACCUMULATOR_MAX_AGE_FRAMES`` frames. The matcher folds the
        accumulated voxel set onto the matched node's ``mask_belief``
        every frame, so eviction loses no data — only stops a stale track
        id from holding a hot voxel cloud against the next reincarnation
        of that id by SAM."""
        cutoff = current_frame - self.ACCUMULATOR_MAX_AGE_FRAMES
        stale = [
            tid
            for tid, entry in self.state._track_voxel_sets.items()
            if int(entry.get("last_frame", -10_000)) < cutoff
        ]
        for tid in stale:
            self.state._track_voxel_sets.pop(tid, None)

    def _upsert_detections(
        self,
        *,
        detections: list,
        projected_masks: dict[int, object],
        step: int,
        now: float,
        bounds_min: tuple[float, float],
        cell_size_m: float,
    ) -> tuple[dict[int, str], dict[int, EvidenceItem], list[dict]]:
        """Project + upsert detections and resolve unresolved anchors.

        Mirrors the logic at run_citynav.py:1085–1198.
        """
        from worlds.sws.graph import (
            upsert_detected,
            upsert_tracked_detected_batch,
        )

        s = self.state
        # World-space tracker: assign a STABLE cross-frame ``track_id``
        # ('wt_<n>') in place on each detection BEFORE the upsert, so
        # ``_find_track``'s primary exact-id match re-identifies the
        # object directly instead of relying on the per-frame world-IoU
        # fallback (which churns and folds thin diagonals together). Runs
        # on whatever detections arrive (image-mode SAM, video, or
        # synthetic) — it is situation-agnostic. ``None`` keeps the
        # legacy IoU-collapse behaviour.
        if self._world_tracker is not None:
            self._world_tracker.update(detections)
        # Reset per-frame raw-id -> detected_<N> map. With the world
        # tracker on, the raw id is the stable 'wt_<n>'; this map is the
        # by-product so downstream scout code can resolve ``det`` ->
        # runtime-graph id without re-running the match.
        s._raw_to_detected = {}
        # Pass the raw SAM track id straight through to the world-state
        # upsert. ``_find_track`` falls back to world-bbox IoU when the
        # raw id has churned, so cross-frame re-ID is preserved without a
        # parallel canonical-UUID layer.
        tracked_by_idx: dict[int, str] = {
            i: self._detection_id(det)
            for i, det in enumerate(detections)
            if (det.metadata or {}).get("track_id")
        }
        evidence_by_idx: dict[int, EvidenceItem] = {
            i: _detection_to_evidence(det, now) for i, det in enumerate(detections)
        }

        upsert_ids: dict[int, str] = {}
        if projected_masks:
            batch_replaces: list[dict] = []
            batch_index_map: list[int] = []
            for i, tp in projected_masks.items():
                track_id = tracked_by_idx.get(i)
                if track_id is None:
                    continue
                det = detections[i]
                base = _detection_to_mapobject(det, bounds_min, cell_size_m, now)
                voxel_set_now = (det.metadata or {}).get("voxel_set")
                voxel_z_range_now = (det.metadata or {}).get("voxel_z_range")
                voxel_set_acc, voxel_z_range_acc = self._accumulate_track_voxels(
                    track_id, voxel_set_now, voxel_z_range_now, frame_idx=step
                )
                batch_replaces.append(
                    {
                        "track_id": track_id,
                        "base_node": base,
                        "grid_mask": getattr(tp, "grid_mask", None),
                        "cells": getattr(tp, "cells", None),
                        "confidence": float(det.confidence),
                        "frame_idx": step,
                        "now": now,
                        "evidence_id": evidence_by_idx[i].id,
                        "voxel_set": voxel_set_acc,
                        "voxel_z_range": voxel_z_range_acc,
                        "sam_label": det.label,
                    }
                )
                batch_index_map.append(i)
            # Serverize the per-stop cupy ingest when INGEST_SERVER_URL is
            # set (same _state_lock that serializes the union path). The
            # server resets _dedup_by_track_id before the batch and
            # returns a byte-identical graph snapshot + the sidecar; we
            # rebind s.runtime_graph so the dedup_sidecar / node.tags read
            # below is faithful. The else branch is the in-process path
            # verbatim.
            from worlds.search.world_state_ingest_client import (
                ingest_server_enabled,
                ingest_tracked_via_server,
            )

            if ingest_server_enabled():
                fids_out, s.runtime_graph = ingest_tracked_via_server(
                    s.runtime_graph,
                    batch_replaces,
                    tile_name=self._tile_name,
                    shrink_on_miss=self._cfg.belief_shrink_on_miss,
                )
            else:
                # Reset the per-graph dedup sidecar before this batch so
                # any records the matcher writes belong to this frame's
                # detections.
                s.runtime_graph.__dict__["_dedup_by_track_id"] = {}
                fids_out = upsert_tracked_detected_batch(
                    s.runtime_graph,
                    batch_replaces,
                    shrink_on_miss=self._cfg.belief_shrink_on_miss,
                )
            dedup_sidecar = s.runtime_graph.__dict__.get("_dedup_by_track_id", {})
            for src_i, fid in zip(batch_index_map, fids_out):
                upsert_ids[src_i] = fid
                # Copy the matcher's dedup record back onto the
                # DetectedObject metadata. Detected nodes carry the
                # record in ``node.tags['dedup']``; prebake attributions
                # carry it in the per-graph sidecar (the prebake itself
                # is immutable, so tags can't be stamped on it).
                track_id = (detections[src_i].metadata or {}).get("track_id")
                dedup_payload = None
                node = s.runtime_graph.nodes.get(fid)
                if node is not None and "dedup" in node.tags:
                    try:
                        dedup_payload = json.loads(node.tags["dedup"])
                    except Exception:
                        dedup_payload = node.tags["dedup"]
                elif track_id and track_id in dedup_sidecar:
                    dedup_payload = dedup_sidecar[track_id]
                if dedup_payload is not None:
                    detections[src_i].metadata["dedup"] = dedup_payload
            # Materialise dedup records also from detected-node tags so the
            # lifecycle state machine sees every track this frame, not only
            # those that landed in the per-graph sidecar (prebake-attributed
            # path). Detected-node folds stamp tags["dedup"] which the per-
            # graph sidecar does not see, so without this we'd miss the
            # detect→detect re-id case.
            lifecycle_sidecar: dict = dict(dedup_sidecar)
            for src_i, fid in zip(batch_index_map, fids_out):
                track_id = (detections[src_i].metadata or {}).get("track_id")
                if not track_id or track_id in lifecycle_sidecar:
                    continue
                node = s.runtime_graph.nodes.get(fid)
                if node is None or "dedup" not in node.tags:
                    continue
                try:
                    parsed = json.loads(node.tags["dedup"])
                except Exception:
                    continue
                if isinstance(parsed, dict):
                    lifecycle_sidecar[track_id] = parsed
            self._apply_attribution_lifecycle(
                dedup_sidecar=lifecycle_sidecar,
                step=step,
                now=now,
            )
            s.runtime_graph.step_index = step
            s.runtime_graph.tau = now
            self._evict_stale_track_voxels(current_frame=step)

        step_detections: list[dict] = []
        for i, det in enumerate(detections):
            ev = evidence_by_idx[i]
            if i in upsert_ids:
                upserted_id = upsert_ids[i]
            else:
                node = _detection_to_mapobject(det, bounds_min, cell_size_m, now)
                # Insurance: this else-branch is effectively dead in the
                # canonical gimbal config (the world tracker stamps a
                # track_id on every detection, so every det goes through
                # the batch above), but routing it to the server too
                # keeps the session graph from desyncing on the
                # off-canonical path.
                from worlds.search.world_state_ingest_client import (
                    ingest_server_enabled as _ing_on,
                )

                if _ing_on():
                    from worlds.search.world_state_ingest_client import (
                        upsert_detected_via_server,
                    )

                    upserted_id, s.runtime_graph = upsert_detected_via_server(
                        s.runtime_graph,
                        node,
                        tile_name=self._tile_name,
                        now=now,
                        step_index=step,
                        evidence_id=ev.id,
                    )
                else:
                    upserted_id = upsert_detected(
                        s.runtime_graph,
                        node,
                        now=now,
                        step_index=step,
                        evidence_id=ev.id,
                    )
            # Per-frame raw_sam_id -> detected_<N> map. Every downstream
            # scout cache (votes, verdicts, snapshots, dispatch count) keys
            # off detected_<N> directly; ``_effective_track_id`` reads this
            # to translate a raw SAM-id-bearing detection back to its
            # runtime-graph node.
            raw_id = self._detection_id(det)
            if raw_id and isinstance(upserted_id, str):
                s._raw_to_detected[raw_id] = upserted_id
                # Identity entry so the legacy ``_sam_to_detected`` lookups
                # (still scattered through ``_build_sam_delta`` /
                # ``_build_cached_verdict_refs`` / cached-verdict resolution
                # paths) keep returning the same ``detected_<N>``. The
                # canonical-UUID layer is gone, so these maps are now
                # ``detected_<N>`` -> ``detected_<N>``.
                s._sam_to_detected[upserted_id] = upserted_id
            # Persist this detection's depth-projected world (x, y)
            # cloud onto the runtime graph keyed by ``detected_<N>`` so
            # the dashboard briefer can render a pixel-fidelity outline
            # at the location the drone actually saw — not where the
            # pre-flight satellite SAM thought the object was. The
            # latest observation wins; per-frame multi-wedge sees the
            # same id and overwrites in order. Layering: the engine
            # stays CityNav-agnostic, the cloud is in world metres; the
            # compiler does the world -> satellite-pixel projection at
            # briefer time.
            md = det.metadata or {}
            cloud = md.get("world_xy_cloud") if isinstance(md, dict) else None
            if cloud is not None and isinstance(upserted_id, str):
                bucket = s.runtime_graph.__dict__.setdefault(
                    "_detected_world_clouds", {}
                )
                try:
                    arr = np.asarray(cloud, dtype=np.float32)
                    if arr.ndim == 2 and arr.shape[1] >= 2 and arr.shape[0] > 0:
                        bucket[upserted_id] = arr[:, :2]
                except (TypeError, ValueError):
                    pass
            resolved = s.unresolved_queue.try_resolve_from_detection(
                upserted_id, det.attributes, det.label
            )
            if resolved is not None:
                log.info(
                    "Unresolved anchor %r resolved at runtime: detected_id=%s label=%r",
                    resolved.anchor,
                    upserted_id,
                    det.label,
                )
                grounding_ev = EvidenceItem(
                    kind="anchor_grounded",
                    reference_time=now,
                    raw={
                        "anchor": resolved.anchor,
                        "anchor_kind": resolved.anchor_kind,
                        "resolved_to": upserted_id,
                        "label": det.label,
                        "confidence": float(det.confidence),
                        "attributes": dict(det.attributes or {}),
                        "centroid_xy": list(det.world_xy),
                    },
                    metadata={
                        "source": "runtime_grounding",
                        "source_tier": det.source_tier,
                        "step": step,
                        "provenance": "benchmark.citynav",
                    },
                )
                s.evidence_log.append(grounding_ev)
            s.evidence_log.append(ev)
            # ``world_xy_cloud`` is a numpy array — drop it before the
            # per-step JSON sidecar, which is read by the dashboard and
            # has no use for the raw per-pixel cloud.
            md_for_json = {
                k: v for k, v in (det.metadata or {}).items() if k != "world_xy_cloud"
            }
            det_record = {
                "world_xy": list(det.world_xy),
                "label": det.label,
                "confidence": float(det.confidence),
                "class_hint": det.class_hint,
                "source_tier": det.source_tier,
                "description": det.description,
                "attributes": dict(det.attributes or {}),
                "metadata": {k: _json_safe(v) for k, v in md_for_json.items()},
            }
            if det.pixel_mask is not None:
                det_record["pixel_mask_b64"] = _encode_mask_b64(det.pixel_mask)
            if det.pixel_bbox is not None:
                det_record["pixel_bbox"] = list(det.pixel_bbox)
            step_detections.append(det_record)

        return upsert_ids, evidence_by_idx, step_detections

    @staticmethod
    def _flight_episode_dir() -> Path | None:
        """Resolve the per-episode live dir from ``SEARCH_FLIGHT_EPISODE_DIR``.

        Opt-in debugging hook: set the env var to an existing directory
        to have the engine's per-frame attribution audit writers
        (``match_scores.jsonl`` / ``attribution_changes.jsonl``) land
        there. Unset (the default), the writers no-op.
        """
        wd = os.environ.get("SEARCH_FLIGHT_EPISODE_DIR")
        if not wd:
            return None
        p = Path(wd)
        return p if p.is_dir() else None

    @staticmethod
    def _append_jsonl(path: Path, record: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=_json_safe) + "\n")
        except OSError:
            pass

    def _apply_attribution_lifecycle(
        self,
        *,
        dedup_sidecar: dict,
        step: int,
        now: float,
    ) -> None:
        """Strengthen / hold / switch / detach the per-track prebake commitment.

        Reads the matcher's top-3 candidates from the dedup sidecar for
        each track this frame, consults :attr:`_State._track_attribution`,
        and updates it. On ``switch`` and ``detach`` the lifecycle calls
        :func:`world_state.graph.revoke_track_contribution` so the
        previous frames' folds onto the now-abandoned prebake(s) are
        subtracted from the aggregate evidence ledger; on ``detach`` the
        detected node's ``matched_prebake_id`` stamp is cleared so the
        planner stops treating the node as anchored to a stale prebake.

        Per the eager-commit posture, the matcher has already folded
        this frame's geometric truth onto whichever prebake(s) the
        coverage rule selected. The lifecycle never undoes the current
        frame's fold; it only revokes prior frames' folds when the held
        commitment is broken. See ``docs/matcher_lit_review.md`` §2 for
        the precedent.
        """
        from worlds.sws.graph import revoke_track_contribution

        s = self.state
        ep_dir = self._flight_episode_dir()

        for track_id, rec in dedup_sidecar.items():
            if not isinstance(rec, dict):
                continue
            top3 = rec.get("top3") or []
            match_block = rec.get("match") or {}
            primary = match_block.get("fid")
            match_score = float(rec.get("match_score", 0.0))
            all_folded = rec.get("all_attribution_fids")
            if not all_folded and primary:
                all_folded = [primary]
            else:
                all_folded = list(all_folded or [])

            if top3:
                top1 = top3[0]
                top1_fid = top1.get("fid")
                top1_frac_in = float(top1.get("frac_in_sam", 0.0))
                top1_frac_of = float(top1.get("frac_of_prebake", 0.0))
                top1_score = max(top1_frac_in, top1_frac_of)
                top1_passed = bool(top1.get("gate_passed"))
            else:
                top1 = None
                top1_fid = None
                top1_score = 0.0
                top1_passed = False

            prev = s._track_attribution.get(track_id)
            decision: str
            revoked: list[str] = []

            # Lifecycle branches decouple the per-frame fold gate from the
            # commitment decision:
            #
            #   - top3 empty            -> detach   (no SAM candidates at all)
            #   - top1 == matched_fid   -> strengthen if gate passed, else
            #                              hold_subgate (commitment still
            #                              geometrically consistent; this
            #                              frame just dipped under the gate)
            #   - top1 != matched_fid   -> switch streak when margin > δ AND
            #                              the competitor cleared the gate;
            #                              hold_competitor otherwise.
            #
            # The per-frame matcher gate (frac_in or frac_of ≥ threshold)
            # only governs whether to FOLD this frame's evidence onto the
            # ledger; it does not govern the commitment stamp. Conflating
            # the two caused a single sub-gate frame to revoke an entire
            # multi-frame attribution history.
            if prev is None or prev.matched_fid is None:
                if primary is not None and top1_passed:
                    s._track_attribution[track_id] = AttributionState(
                        matched_fid=primary,
                        last_frame_score=match_score or top1_score,
                        accumulated_score=match_score or top1_score,
                        frames_held=1,
                    )
                    decision = "fresh"
                else:
                    # No prior commitment, no candidate cleared the gate
                    # this frame either. Skip the audit row to keep the
                    # signal-to-noise ratio of match_scores.jsonl up
                    # without losing real lifecycle events.
                    continue
            elif top1 is None:
                # Truly absent: matcher returned no candidates for this
                # track this frame (z-gap filtered all of them out, or
                # the voxel set was empty). Revoke the held commitment
                # from the prebake's ledger.
                revoked = revoke_track_contribution(
                    s.runtime_graph,
                    track_id,
                    only_fids=[prev.matched_fid],
                )
                self._clear_matched_prebake_stamp_for_track(track_id)
                s._track_attribution.pop(track_id, None)
                decision = "detach"
            elif top1_fid == prev.matched_fid:
                if top1_passed:
                    new_acc = (
                        _ATTRIBUTION_ALPHA * prev.accumulated_score
                        + (1.0 - _ATTRIBUTION_ALPHA) * top1_score
                    )
                    s._track_attribution[track_id] = AttributionState(
                        matched_fid=prev.matched_fid,
                        last_frame_score=top1_score,
                        accumulated_score=new_acc,
                        frames_held=prev.frames_held + 1,
                        competitor_fid=None,
                        competitor_streak=0,
                        competitor_accumulated=0.0,
                    )
                    decision = "strengthen"
                else:
                    # Same prebake is still #1 by geometric overlap, but
                    # the per-frame gate just barely missed. Hold the
                    # commitment; let the EMA decay so a prolonged sub-
                    # gate drift will eventually be overtaken by a
                    # competitor.
                    s._track_attribution[track_id] = AttributionState(
                        matched_fid=prev.matched_fid,
                        last_frame_score=top1_score,
                        accumulated_score=_ATTRIBUTION_ALPHA * prev.accumulated_score,
                        frames_held=prev.frames_held + 1,
                        competitor_fid=None,
                        competitor_streak=0,
                        competitor_accumulated=0.0,
                    )
                    decision = "hold_subgate"
            else:
                margin = top1_score - prev.accumulated_score
                if margin > _ATTRIBUTION_DELTA and top1_passed:
                    if prev.competitor_fid == top1_fid:
                        new_streak = prev.competitor_streak + 1
                        new_comp_acc = (
                            _ATTRIBUTION_ALPHA * prev.competitor_accumulated
                            + (1.0 - _ATTRIBUTION_ALPHA) * top1_score
                        )
                    else:
                        new_streak = 1
                        new_comp_acc = top1_score
                    if new_streak >= _ATTRIBUTION_K:
                        revoked = revoke_track_contribution(
                            s.runtime_graph,
                            track_id,
                            only_fids=[prev.matched_fid],
                        )
                        s._track_attribution[track_id] = AttributionState(
                            matched_fid=top1_fid,
                            last_frame_score=top1_score,
                            accumulated_score=new_comp_acc,
                            frames_held=1,
                        )
                        decision = "switch"
                    else:
                        s._track_attribution[track_id] = AttributionState(
                            matched_fid=prev.matched_fid,
                            last_frame_score=prev.last_frame_score,
                            accumulated_score=prev.accumulated_score,
                            frames_held=prev.frames_held + 1,
                            competitor_fid=top1_fid,
                            competitor_streak=new_streak,
                            competitor_accumulated=new_comp_acc,
                        )
                        decision = "contradicted"
                else:
                    # Competitor is #1 this frame but either the margin
                    # isn't decisive or the competitor itself didn't pass
                    # the gate. Hold the commitment; decay the EMA.
                    s._track_attribution[track_id] = AttributionState(
                        matched_fid=prev.matched_fid,
                        last_frame_score=prev.last_frame_score,
                        accumulated_score=_ATTRIBUTION_ALPHA * prev.accumulated_score,
                        frames_held=prev.frames_held + 1,
                        competitor_fid=None,
                        competitor_streak=0,
                        competitor_accumulated=0.0,
                    )
                    decision = "hold_competitor"

            cur_state = s._track_attribution.get(track_id)

            if ep_dir is not None:
                self._append_jsonl(
                    ep_dir / "match_scores.jsonl",
                    {
                        "step": int(step),
                        "ts": float(now),
                        "track_id": str(track_id),
                        "decision": decision,
                        "primary_fid": primary,
                        "match_score": match_score,
                        "matched_fid": (
                            cur_state.matched_fid if cur_state is not None else None
                        ),
                        "accumulated_score": (
                            cur_state.accumulated_score
                            if cur_state is not None
                            else 0.0
                        ),
                        "frames_held": (
                            cur_state.frames_held if cur_state is not None else 0
                        ),
                        "competitor_fid": (
                            cur_state.competitor_fid if cur_state is not None else None
                        ),
                        "competitor_streak": (
                            cur_state.competitor_streak if cur_state is not None else 0
                        ),
                        "top3": top3,
                    },
                )
                if decision in {"fresh", "switch", "detach"}:
                    self._append_jsonl(
                        ep_dir / "attribution_changes.jsonl",
                        {
                            "step": int(step),
                            "ts": float(now),
                            "track_id": str(track_id),
                            "decision": decision,
                            "old_matched_fid": (
                                prev.matched_fid if prev is not None else None
                            ),
                            "new_matched_fid": (
                                cur_state.matched_fid if cur_state is not None else None
                            ),
                            "revoked_from": revoked,
                            "primary_fid": primary,
                            "top1_fid": top1_fid,
                            "top1_score": top1_score,
                            "accumulated_score": (
                                cur_state.accumulated_score
                                if cur_state is not None
                                else 0.0
                            ),
                            "frames_held": (
                                prev.frames_held if prev is not None else 0
                            ),
                        },
                    )

    def _clear_matched_prebake_stamp_for_track(self, track_id: str) -> None:
        """On detach, clear ``matched_prebake_id`` on any detected node carrying this track.

        The stamp is "current best near-miss", so when the lifecycle
        revokes the held attribution the node should no longer advertise
        the now-abandoned prebake to the planner. Next frame the matcher
        can re-attribute cleanly.
        """
        graph = self.state.runtime_graph
        for fid, node in getattr(graph, "nodes", {}).items():
            if getattr(node, "track_id", None) == track_id:
                if getattr(node, "matched_prebake_id", None) is not None:
                    node.matched_prebake_id = None


    @staticmethod
    def _detection_id(det) -> str:
        """Stable per-detection id.

        Precedence: the world tracker's stable id ('wt_<n>') wins when
        present — it is the canonical cross-frame identity authority and
        must override the per-frame-churning raw SAM ``sam3_1_object_id``
        so ``_find_track``'s exact-id match re-identifies the object.
        Falls back to the raw SAM id / track_id / label@xy when the
        tracker did not run (disabled, synthetic perception, tests).
        """
        meta = getattr(det, "metadata", None) or {}
        if isinstance(meta, dict):
            track = meta.get("track_id")
            if isinstance(track, str) and track.startswith("wt_"):
                return track
            obj_id = meta.get("sam3_1_object_id")
            if obj_id is not None:
                return f"sam3_1_{int(obj_id)}"
            if track:
                return str(track)
        label = str(getattr(det, "label", "?") or "?")
        xy = getattr(det, "world_xy", None) or (0.0, 0.0)
        return f"{label}@{float(xy[0]):.0f},{float(xy[1]):.0f}"

    @staticmethod
    def _short_uuid(canonical: str) -> str:
        """First 8 hex chars of a canonical UUID, for readable logs."""
        return canonical[:8] if canonical else "<none>"


    def _effective_track_id(self, det) -> str:
        """Resolve a detection to its runtime-graph ``detected_<N>`` id.

        World-state's ``upsert_tracked_detected`` / ``upsert_detected_batch``
        already collapsed cross-frame SAM int-id churn onto a stable
        ``detected_<N>`` via world-bbox IoU match. The engine just reads
        that back here. If the upsert has not yet run for this frame
        (e.g. tests that call ``_build_sam_delta`` without going through
        ``_upsert_detections``), fall back to the raw SAM id so the
        engine keeps a stable string handle.
        """
        raw = self._detection_id(det)
        mapped = self.state._raw_to_detected.get(raw)
        return mapped if mapped is not None else raw

    @staticmethod
    def _bbox_world_iou(
        a: tuple[float, float, float, float] | None,
        b: tuple[float, float, float, float] | None,
    ) -> float:
        """Axis-aligned IoU on ``(x_min, y_min, x_max, y_max)`` world bboxes.

        Returns ``0.0`` when either bbox is missing or degenerate.
        """
        if a is None or b is None:
            return 0.0
        ax0, ay0, ax1, ay1 = (float(v) for v in a)
        bx0, by0, bx1, by1 = (float(v) for v in b)
        ix0 = max(ax0, bx0)
        iy0 = max(ay0, by0)
        ix1 = min(ax1, bx1)
        iy1 = min(ay1, by1)
        iw = ix1 - ix0
        ih = iy1 - iy0
        if iw <= 0.0 or ih <= 0.0:
            return 0.0
        inter = iw * ih
        a_area = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
        b_area = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
        union = a_area + b_area - inter
        if union <= 0.0:
            return 0.0
        return float(inter / union)

    @staticmethod
    def _detection_bbox_world(
        det,
    ) -> tuple[float, float, float, float] | None:
        """Read the world-frame bbox the perception adapter projected.

        ``sam3_1_video_adapter`` projects the four pixel-bbox corners
        through the same nadir projection as the centroid and stashes
        the axis-aligned envelope in ``metadata["world_bbox"]``. We
        read it here so the engine doesn't need to reproject (it lacks
        the pose/sensor context at this boundary). Returns ``None``
        when the metadata is absent or malformed; callers degrade to
        centroid-only gating.
        """
        meta = getattr(det, "metadata", None) or {}
        if not isinstance(meta, dict):
            return None
        raw = meta.get("world_bbox")
        if raw is None:
            return None
        try:
            x0, y0, x1, y1 = (float(v) for v in raw)
        except (TypeError, ValueError):
            return None
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1)

    @staticmethod
    def _fmt_bbox(bbox: tuple[float, float, float, float] | None) -> str:
        if bbox is None:
            return "none"
        return f"[{bbox[0]:.1f},{bbox[1]:.1f},{bbox[2]:.1f},{bbox[3]:.1f}]"


    def _assemble_target_evidence(
        self,
        *,
        detections: list,
        upsert_ids: dict[int, str],
        committed_detected_ids: set[str],
    ) -> tuple[list[tuple[float, float, float]], dict[str, int]]:
        """Build the per-frame ``target_evidence`` list for ``perception_update``.

        Two sources only:

        - **Adaptive paint layers** — the scout paints world-XY records
          via ``ScoutCommit.paint`` (resolved through ``resolve_paint``)
          and the orchestrator decays/reweights them. They feed the
          belief at ``alpha * weight``.
        - **Scout-committed detections** — when the scout fires
          ``commit_target`` on a SAM mask, that detection's id is added
          to ``state.committed_detected_ids`` and every subsequent frame
          contributes weight 1.0 evidence at the detection centroid.

        No heuristic class/anchor/attribute scoring runs here. The scout
        owns target verification; this function just assembles whatever
        the scout has already decided is evidence.
        """
        s = self.state
        target_evidence: list[tuple[float, float, float]] = []
        adaptive_paint = 0
        committed_match = 0

        paint_min_alpha_for_use = self._cfg.paint_min_alpha
        for lay in s.adaptive_paint_layers:
            xy = lay.get("world_xy")
            a = float(lay.get("alpha", 1.0))
            w = float(lay.get("weight", 1.0))
            if xy and len(xy) == 2 and a >= paint_min_alpha_for_use:
                target_evidence.append(
                    (float(xy[0]), float(xy[1]), max(0.0, min(1.0, a * w)))
                )
                adaptive_paint += 1

        if committed_detected_ids:
            for i, det in enumerate(detections):
                upserted_id = upsert_ids.get(i)
                if upserted_id in committed_detected_ids:
                    target_evidence.append(
                        (float(det.world_xy[0]), float(det.world_xy[1]), 1.0)
                    )
                    committed_match += 1

        return target_evidence, {
            "adaptive_paint": adaptive_paint,
            "committed": committed_match,
        }

    def _build_compiler_input(
        self,
        *,
        instruction: str,
        pose_xy: tuple[float, float],
        altitude_m: float,
        heading_deg: float,
        step_idx: int,
    ) -> "CompilerInput":
        """Build the per-turn CompilerInput. Shared by the fresh-compile
        and follow-on (delta) paths so both see the same live graph,
        world-state, and pose."""
        s = self.state
        mission = {
            "instruction": instruction,
            "target_focus": "target",
            "facts": {"named_locations": []},
        }
        # Keep WorldState aligned with the live graph snapshot and step.
        self._world_state.object_graph = self._graph
        self._world_state.step_index = step_idx
        robot_pose = RobotPose(
            x=float(pose_xy[0]),
            y=float(pose_xy[1]),
            z=float(altitude_m),
            yaw_deg=float(heading_deg),
            timestamp=time.time(),
        )
        sensor_spec_for_input = getattr(s, "sensor_spec", None)
        compiler_sensor_config: Any
        if sensor_spec_for_input is not None:
            compiler_sensor_config = getattr(sensor_spec_for_input, "name", None)
        else:
            compiler_sensor_config = None
        return CompilerInput(
            mission=mission,
            scene=self._world_state.scene,
            grid_shape=(
                int(self._world_state.grid_domain.height),
                int(self._world_state.grid_domain.width),
            ),
            features=self._base_features,
            tile_name=self._tile_name,
            graph=s.runtime_graph,
            evidence_log=list(s.evidence_log),
            world_state=self._world_state,
            robot_pose=robot_pose,
            tile_origin_xy=self._tile_origin_xy,
            cell_size_m=float(self._world_state.grid_domain.cell_size_m),
            sensor_config=compiler_sensor_config,
            satellite_view=self._satellite_view,
            step_idx=int(step_idx),
            resume_from=self._resume_from,
            observation_backend=self._observation_backend,
            start_altitude_m=float(altitude_m),
            ortho_ground_z_m=self._ortho_ground_z_m,
        )

    def _compile(
        self,
        *,
        instruction: str,
        pose_xy: tuple[float, float],
        altitude_m: float,
        heading_deg: float,
        step_idx: int,
    ) -> dict:
        ci = self._build_compiler_input(
            instruction=instruction,
            pose_xy=pose_xy,
            altitude_m=altitude_m,
            heading_deg=heading_deg,
            step_idx=step_idx,
        )
        return self._compiler.compile(ci)

    def _compile_delta(
        self,
        *,
        instruction: str,
        pose_xy: tuple[float, float],
        altitude_m: float,
        heading_deg: float,
        step_idx: int,
        synthesize: bool = True,
    ) -> dict | None:
        """Follow-on (delta) compile: reuse the live persistent reasoners
        from the prior turn and feed them ``instruction`` as new intel.

        Returns the compile result (same shape as :meth:`_compile`), or
        ``None`` when no live reasoners are armed (the caller then falls back
        to a fresh compile). Each reused reasoner continues its prior-turn
        conversation, re-queries the now-enriched graph, and re-commits a
        tour plan; the synthesizer rebuilds the tour from the merged
        observations exactly as on a fresh turn."""
        s = self.state
        reasoners_by_rid = {
            int(rid): reasoner
            for rid, reasoner in (s.reasoners or {}).items()
            if reasoner is not None
        }
        if not reasoners_by_rid:
            return None
        plans_by_rid: dict[int, dict] = {}
        for rid in reasoners_by_rid:
            fin = s.reasoner_finalized.get(rid) or {}
            plan = fin.get("_stage1_plan")
            if isinstance(plan, dict) and plan:
                plans_by_rid[rid] = plan
        ci = self._build_compiler_input(
            instruction=instruction,
            pose_xy=pose_xy,
            altitude_m=altitude_m,
            heading_deg=heading_deg,
            step_idx=step_idx,
        )
        return self._compiler.compile(
            ci,
            reuse_reasoners=reasoners_by_rid,
            reuse_plans=plans_by_rid,
            delta_intel=instruction,
            synthesize=synthesize,
        )

    def _build_target_spec(self, *, result: dict, instruction: str) -> None:
        s = self.state
        ensemble_dict = result.get("ensemble") or {}
        reasoners = ensemble_dict.get("reasoners") or []
        parsed_for_spec = None
        best_clause_count = -1
        for h in reasoners:
            p = (h or {}).get("parse_tree")
            if not p or not isinstance(p, dict):
                continue
            if not p.get("target_noun"):
                continue
            n_clauses = len(p.get("clauses") or [])
            if n_clauses > best_clause_count:
                best_clause_count = n_clauses
                parsed_for_spec = p
        if parsed_for_spec is None:
            rcpt = result.get("receipt") or {}
            if rcpt.get("target_noun") and rcpt.get("clauses"):
                parsed_for_spec = dict(rcpt)
        if parsed_for_spec is not None:
            try:
                from worlds.perception.target_spec import TargetSpec

                # Compile result already carries the Stage-1.5 union;
                # surface it so runtime SAM segments the same set
                # preflight covered.
                union_specs_raw = result.get("sam_concepts_union_specs") or []
                if not union_specs_raw:
                    flat = result.get("sam_concepts_union") or []
                    union_specs_raw = [
                        {"class": str(c), "roles": ["target"]} for c in flat
                    ]
                s.last_target_spec = TargetSpec.from_parser_output(
                    parsed_for_spec,
                    raw_instruction=instruction,
                    union_concepts=union_specs_raw or None,
                )
                log.info(
                    "target_spec: noun=%r anchors=%s neighbor_classes=%s "
                    "visual_attrs=%s visual_concepts=%s",
                    s.last_target_spec.target_noun,
                    s.last_target_spec.anchor_names,
                    s.last_target_spec.neighbor_classes,
                    {
                        k: list(v)
                        for k, v in s.last_target_spec.visual_attributes.items()
                    },
                    s.last_target_spec.visual_concepts,
                )
            except Exception as e:
                log.warning("TargetSpec build failed: %s", e)

    def _build_resolved_features(
        self, *, result: dict, pose_xy: tuple[float, float]
    ) -> None:
        s = self.state
        try:
            drone_x_now = float(pose_xy[0])
            drone_y_now = float(pose_xy[1])
            bx_min = float(self._tile_origin_xy[0])
            by_min = float(self._tile_origin_xy[1])
            csz = float(self._world_state.grid_domain.cell_size_m)
            nodes = getattr(self._graph, "nodes", None) or {}

            def _feature_world_xy(fid: str) -> tuple[float, float] | None:
                node = nodes.get(fid)
                if node is None:
                    return None
                cen = getattr(node, "centroid", None)
                if cen is not None and len(cen) == 2:
                    row, col = cen
                    x = bx_min + (float(col) + 0.5) * csz
                    y = by_min + (float(row) + 0.5) * csz
                    return (x, y)
                return None

            resolved: list[dict] = []
            ensemble_obj = result.get("ensemble") or {}
            alive_rids_set = {int(h) for h in (ensemble_obj.get("alive_rids") or [])}
            for h in ensemble_obj.get("reasoners") or []:
                rid_val = h.get("reasoner_id")
                is_alive = isinstance(rid_val, int) and int(rid_val) in alive_rids_set
                if not is_alive:
                    continue
                prog = h.get("program") or {}
                layers = [
                    lay
                    for lay in (prog.get("layers") or [])
                    if isinstance(lay, dict) and lay.get("role") == "target"
                ]
                for lay in layers:
                    src = str(lay.get("source") or "")
                    anchor_phrase = lay.get("anchor")
                    role = lay.get("role")
                    fids: list[str] = []
                    if src.startswith("feature:"):
                        want = src[len("feature:") :].strip().lower()
                        for nid, n in nodes.items():
                            if (getattr(n, "name", "") or "").strip().lower() == want:
                                fids.append(nid)
                    elif src.startswith("features:ids="):
                        spec_ids = src[len("features:ids=") :]
                        for tok in spec_ids.replace("&", "|").split("|"):
                            tok = tok.strip()
                            if tok in nodes:
                                fids.append(tok)
                    xys = []
                    dists = []
                    for fid in fids:
                        xy = _feature_world_xy(fid)
                        if xy is None:
                            continue
                        xys.append([round(xy[0], 1), round(xy[1], 1)])
                        dists.append(
                            round(
                                math.hypot(xy[0] - drone_x_now, xy[1] - drone_y_now),
                                1,
                            )
                        )
                    if fids:
                        resolved.append(
                            {
                                "reasoner_id": h.get("reasoner_id"),
                                "alive": bool(is_alive),
                                "source": src,
                                "anchor": anchor_phrase,
                                "role": role,
                                "feature_ids": fids[:8],
                                "feature_world_xys": xys[:8],
                                "feature_distances_m": dists[:8],
                            }
                        )
            s.last_resolved_features = resolved
        except Exception as e:
            log.warning("resolved_features build failed: %s", e)


# ---------------------------------------------------------------------------
# Module-private helpers
# ---------------------------------------------------------------------------


def _detection_to_mapobject(det, bounds_min, cell_size_m, now):
    import numpy as np
    from worlds.sws.graph.model import MapObject

    meta = det.metadata or {}
    # Prefer the perception adapter's rasterised tile cells when present —
    # they are the ground truth for mask-IoU re-identification. Falls
    # back to a 1x1 cell at the projected centroid when the adapter did
    # not stamp cells (no-tile harnesses; legacy code).
    raw_cells = meta.get("tile_cells")
    cells: np.ndarray | None = None
    if raw_cells is not None:
        try:
            cells_arr = np.asarray(raw_cells, dtype=np.int32).reshape(-1, 2)
            if cells_arr.size > 0:
                cells = cells_arr
        except (TypeError, ValueError):
            cells = None

    col = int((det.world_xy[0] - bounds_min[0]) / cell_size_m)
    row = int((det.world_xy[1] - bounds_min[1]) / cell_size_m)
    if cells is not None:
        centroid = (
            int(round(float(cells[:, 0].mean()))),
            int(round(float(cells[:, 1].mean()))),
        )
        bbox = (
            int(cells[:, 0].min()),
            int(cells[:, 1].min()),
            int(cells[:, 0].max()),
            int(cells[:, 1].max()),
        )
        cell_count = int(cells.shape[0])
    else:
        centroid = (row, col)
        bbox = (row, col, row, col)
        cell_count = 1
    fid_placeholder = "detected_pending"
    semantic_attributes: dict[str, dict[str, int]] = {
        key: {value: 1} for key, value in (det.attributes or {}).items()
    }
    return MapObject(
        id=fid_placeholder,
        class_name=det.class_hint,
        name=det.label,
        tags={
            "label": det.label,
            "source_tier": det.source_tier,
        }
        | ({"description": det.description} if det.description else {}),
        centroid=centroid,
        bbox=bbox,
        cell_count=cell_count,
        orientation=None,
        orientation_confidence=0.0,
        provenance="detected",
        first_seen_t=now,
        last_seen_t=now,
        observation_count=1,
        confidence=float(det.confidence),
        embedding=det.embedding,
        semantic_attributes=semantic_attributes,
        cells=cells,
    )


def _detection_to_evidence(det, now: float) -> EvidenceItem:
    return EvidenceItem(
        kind="sensor_update",
        reference_time=now,
        raw={
            "label": det.label,
            "world_xy": list(det.world_xy),
            "confidence": det.confidence,
            "description": det.description,
            "source_tier": det.source_tier,
            **(det.metadata or {}),
        },
        metadata={
            "source": det.source_tier,
            "stated_confidence": det.confidence,
            "provenance": "benchmark.citynav",
        },
    )


def _json_safe(v):
    if isinstance(v, (str, int, float, bool, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    return str(v)


def _encode_mask_b64(mask) -> str:
    """PNG-encode a crop-pixel bool mask to base64."""
    import base64
    import io

    from PIL import Image

    arr = np.asarray(mask, dtype=bool)
    img = Image.fromarray((arr.astype(np.uint8) * 255), mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


__all__ = [
    "SearchLoop",
    "SearchLoopConfig",
    "SearchSnapshot",
]
