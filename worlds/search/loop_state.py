"""What the loop holds: its knobs, one episode's state, and the records that
cross a stop.

``SearchLoop`` (``search_loop.py``) owns one :class:`_State` per episode, and
each stage of Algorithm 1 that runs around the compile reads or writes it
under the loop's lock:

* lines 1-5, the compile (§III-C, Interpretation through Tour synthesis):
  ``update_compile`` leaves the Reasoners, their observations and question
  forests, and the target noun;
* line 8, perception (§III-B, Updates from perception): ``update_perception``
  leaves the runtime graph, the evidence log and each stop's
  :class:`StopPerception`;
* lines 9-10, the stop round (§III-C, Execution and verification): the
  ``advance_at_stop_*`` calls leave the Examiner's memory and verdict
  archive, the graph's deterministic checks and each Reasoner's ranked
  candidates, and hand a stop's shared inputs across as a :class:`StopPrep`;
* lines 11-15, the Judge (§III-C, Adjudication): ``judge_tour_end`` leaves
  the extension count and the commit, read out as a :class:`SearchSnapshot`.

:class:`SearchLoopConfig` holds the knobs, each overridable by a ``SEARCH_*``
env var.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any

from worlds.search.protocol import EvidenceItem


def _parse_bool(raw: str) -> bool:
    """Truthy parsing that accepts the common forms so ``SEARCH_FOO=true``
    works the way humans expect, not just ``=="1"``."""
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


@dataclass
class SearchLoopConfig:
    """Tuning knobs, each overridable via a ``SEARCH_*`` env var."""

    # Examiner toggles for the Phase-C verify path (examiner_agent).
    # A per-leaf image examiner is not shipped.
    examiner_enabled: bool = True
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
    # graph upsert
    belief_shrink_on_miss: bool = False

    @classmethod
    def from_env(cls) -> "SearchLoopConfig":
        """Build a config from ``SEARCH_*`` env overrides.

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
            judge_max_extensions=_env_override(
                "SEARCH_JUDGE_MAX_EXTENSIONS",
                base.judge_max_extensions,
                int,
            ),
            agent_max_tool_turns_per_stop=_env_override(
                "SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP",
                base.agent_max_tool_turns_per_stop,
                int,
            ),
            runtime_examiner_max_concurrent=_env_override(
                "SEARCH_EXAMINER_MAX_CONCURRENT",
                base.runtime_examiner_max_concurrent,
                int,
            ),
            examiner_enabled=_env_override(
                "SEARCH_EXAMINER",
                base.examiner_enabled,
                _parse_bool,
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
    ``sweep_records_seen`` is how many cross-pollination records existed
    when this stop's prep finished: a Reasoner round on this stop reads
    those and none a later stop's prep appends while the round runs.
    """

    stop_id: str
    step_idx: int
    frame_idx: int
    pose_xy: tuple[float, float]
    alt_m: float
    heading_deg: float
    observations_with_verdicts: list[dict]
    ctx: object
    sweep_records_seen: int


@dataclass
class StopPerception:
    """One stop's perception, as ``update_perception`` recorded it.

    ``frames`` are the per-wedge RGB frames (an entry is ``None`` for a
    wedge with no RGB render), ``corners`` their view-square ground corners
    [FL, FR, BR, BL], and ``masks`` the per-detection pixel masks keyed by
    the runtime ``detected_<N>`` id with the wedge that produced each,
    in the image space of ``frames[wedge_idx]``, and the SAM label it was
    segmented under.
    """

    frames: list | None
    corners: list | None
    masks: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class SearchSnapshot:
    """Read-only view of the commit, for the runner and the flight harness.

    ``lock_step`` is set (to 0) when a commit lands and ``terminate_step``
    is never set; the flight harness's row reads both
    (``benchmarks/flight/harness.py::_row``).
    """

    locked_detection_id: str | None
    confirmed_target_xy: tuple[float, float] | None
    lock_step: int | None
    terminate_step: int | None


@dataclass
class _State:
    """Mutable per-episode autonomy state owned by ``SearchLoop``."""

    runtime_graph: object  # ObjectGraph
    # One item per detection upserted; the compiler's follow-on turns read
    # it as the evidence brief.
    evidence_log: list[EvidenceItem] = field(default_factory=list)
    # The target the compile's receipt names, and where it lives; the
    # Judge's parser decomposition and the pre-flight candidates read them.
    last_target_noun: str | None = None
    last_target_habitat: str | None = None
    # Last instruction string seen by ``update_compile``: the compile
    # fires again only when the instruction changes (``should_compile``).
    last_intel_text: str | None = None
    locked_detection_id: str | None = None
    confirmed_target_xy: tuple[float, float] | None = None
    # 0 once a commit lands: the engine commits after its sweep, before the
    # replay's first action. ``terminate_step`` is never set.
    lock_step: int | None = None
    terminate_step: int | None = None
    # Monotonic counter; bumped in ``update_compile`` after a compile
    # call returns at least one alive reasoner. Collapsed turns (no
    # alive rids) do not bump it.
    compile_seq: int = 0
    # The harness's ``SensorSpec`` (set by the run's episode setup, or the
    # flight harness); its ``.name`` becomes ``CompilerInput.sensor_config``.
    sensor_spec: Any = None
    # Back-pressure flag: defense-in-depth against an overlapping compile
    # worker; the primary gate is ``should_compile`` (operator-NL change),
    # but a re-entrant call that survives the runtime gate still drops here
    # without overlapping the running pass.
    _active_compile: bool = False
    # Reasoner stop rounds whose retries the serve's weather outlasted: the
    # round ends with no ranking and the episode goes on. The row counts them.
    stop_rounds_lost_to_transport: int = 0
    # Per-track 3D voxel accumulator for the SAM 3.1 video adapter. Each
    # entry: ``{"voxels": (N, 3) int32, "z_min_m": float, "z_max_m": float,
    # "last_frame": int}``. Grows by frame-union (np.unique) for as long as
    # the track is alive; entries not seen for ACCUMULATOR_MAX_AGE_FRAMES
    # frames are evicted. The runtime track matcher (`_find_track_3d`)
    # consumes the accumulated voxel set, not the
    # single-frame voxel set, so asymmetric coverage improves with time
    # as the drone observes from multiple angles.
    _track_voxel_sets: dict[str, dict] = field(default_factory=dict)
    # Per-frame raw detection id -> ``detected_<N>`` map populated by the
    # upsert in ``perception_fold.upsert_detections``; ``fold_stop`` reads it
    # to key each stop's masks by the runtime node they landed on.
    _raw_to_detected: dict[str, str] = field(default_factory=dict)
    # Per-episode examiner memory. Carries predicate confirmations,
    # refutations, and consecutive-pass counters across tour stops so
    # the examiner at stop N+k can credit predicates already confirmed
    # at stop N. Populated by ``SearchLoop.verify_arrival``;
    # reset on ``SearchLoop.start``.
    _examiner_memory: Any = None
    # Append-only serializable view of runtime examiner verdicts.
    # The per-stop rounds already hand these records to the reasoners;
    # tour-end judgment reads the same evidence from here.
    _examiner_verdict_archive: list[dict] = field(default_factory=list)
    # ----------------------------------------------------------------
    # Persistent reasoner state (per-stop conversations).
    # ----------------------------------------------------------------
    # The ``Reasoner`` instance that ran Ground and Ask, per reasoner. Captured
    # at the end of ``update_compile`` from the compiler's finalized
    # dict (``_persistent_reasoner`` key) so per-stop rounds resume the
    # SAME conversation that ran Ground and Ask (APC discount on the shared
    # prefix). Keyed by reasoner_id.
    reasoners: dict[int, Any] = field(default_factory=dict)
    # Per-reasoner status. Set to "alive" at compile-commit time
    # and stays "alive" for the whole episode: reasoners are
    # immortal across stops. ``reasoner_alive_rids`` is the
    # canonical alive-set; the cross-pollination sweep walks the
    # reasoners this dict marks alive.
    reasoner_status: dict[int, str] = field(default_factory=dict)
    # Per-reasoner stop history. One entry per stop the reasoner has
    # already seen. Used as a defensive idempotency check so the same
    # reasoner never sees the same stop_id twice in one episode.
    reasoner_stop_history: dict[int, list[str]] = field(default_factory=dict)
    # The finalized reasoner dicts the compiler produced this turn.
    # Keyed by reasoner_id; the value is the raw finalized dict so
    # the tour-end judge's degenerate fallback can read pre-flight
    # bindings via ``adjudication._forced_preflight_choice``.
    reasoner_finalized: dict[int, dict] = field(default_factory=dict)
    # Pre-flight broken filter: alive reasoner ids carried forward
    # into the runtime. Read by the tour-end judge and the
    # degenerate ``_forced_preflight_choice`` fallback. Broken
    # reasoners are not entered here.
    reasoner_alive_rids: set[int] = field(default_factory=set)
    # Per-reasoner observation list authored at Ask. Initialised
    # from each finalized's ``tour_plan_observations`` at compile
    # commit; read-only thereafter. The tour is immutable mid-flight:
    # the tour-end judge may request second-pass viewpoints, which the
    # executor appends through
    # :func:`worlds.search.feature_tour.apply_judge_extension` without
    # mutating this dict.
    reasoner_observations: dict[int, list[dict]] = field(default_factory=dict)
    # Per-reasoner CURRENT ranked candidate list. Overwritten per stop
    # by every ``record_evidence`` reply; carry-on leaves the prior list
    # in place. Read by the tour-end judge. Each value is a list
    # of :class:`reasoning.stop_round.CandidateBelief`.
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
    # stop by ``advance_at_stop_finalize``. Reset at compile-commit so each
    # new compile turn restarts the numbering.
    stop_round_seq: int = 0
    # Each stop's perception keyed by the ``step_idx`` ``update_perception``
    # recorded it under. A pass perceives every stop before any is graded,
    # so the Examiner's marked view and the stop packet's detections look up
    # the stop they serve by its ``frame_idx``; a stop with no record gets
    # no view. A record lives until its stop is finalized, so a pass holds
    # one frame per stop it has perceived and not yet finalized (~12 MB per
    # 2,016-pixel frame).
    perception_by_step: dict[int, StopPerception] = field(default_factory=dict)
    # Per-reasoner Question forest authored at Ask and frozen
    # for the runtime. Keyed by ``reasoner_index -> list[Question]``.
    # Ids are reasoner-prefixed (``r{i}::``) so the runtime addresses
    # every node globally. The sweep and the per-stop decision packet
    # resolve leaves through this index.
    reasoner_questions: dict[int, list[dict]] = field(default_factory=dict)
    # The graph's deterministic checks, appended at each stop's prep by
    # ``cross_pollinate.cross_pollinate_evidence``. Each record carries
    # (stop_id, frame_idx, candidate_fid, question_id, question_text,
    # parent_id, attribute_axis, referent_fid, match_score, visibility,
    # evidence_summary, evidence_mask_fids, source="sweep"). Grows
    # monotonically; each stop's Reasoner packet renders the rows under the
    # leaf questions they check.
    cross_pollinate_records: list[dict] = field(default_factory=list)
