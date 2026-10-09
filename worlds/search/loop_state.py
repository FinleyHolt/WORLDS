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

import os
from dataclasses import dataclass, field
from typing import Any

from worlds.search.protocol import EvidenceItem


def _parse_bool(raw: str) -> bool:
    """``1``/``true`` is on; ``0``/``false`` off (config load refuses
    anything else)."""
    return raw.strip().lower() in ("1", "true")


#: Each ``SearchLoopConfig`` knob's ``SEARCH_*`` variable and the parser for
#: its field type.
_ENV_KNOBS = {
    "judge_max_extensions": ("SEARCH_JUDGE_MAX_EXTENSIONS", int),
    "agent_max_tool_turns_per_stop": ("SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP", int),
    "runtime_examiner_max_concurrent": ("SEARCH_EXAMINER_MAX_CONCURRENT", int),
    "examiner_enabled": ("SEARCH_EXAMINER", _parse_bool),
    "examiner_timeout_s": ("SEARCH_EXAMINER_TIMEOUT_S", float),
}


@dataclass
class SearchLoopConfig:
    """Tuning knobs. Each field's value comes from its ``SEARCH_*``
    variable, which loading the run config sets; the defaults serve a loop
    built without one (tests)."""

    examiner_enabled: bool = True
    examiner_timeout_s: float = 1800.0
    # Second passes the Judge may request before its next call may only commit.
    judge_max_extensions: int = 2
    # Tool turns per Reasoner stop round before it carries on unchanged.
    agent_max_tool_turns_per_stop: int = 6
    # Examiner calls in flight per stop, one per observation.
    runtime_examiner_max_concurrent: int = 3

    def __post_init__(self) -> None:
        if self.runtime_examiner_max_concurrent < 1:
            raise ValueError(
                "SEARCH_EXAMINER_MAX_CONCURRENT="
                f"{self.runtime_examiner_max_concurrent}: at least one Examiner call must fly"
            )

    @classmethod
    def from_env(cls) -> "SearchLoopConfig":
        """Build a config from the ``SEARCH_*`` variables; an unset one
        leaves the field's default."""
        overrides = {}
        for name, (envvar, parser) in _ENV_KNOBS.items():
            raw = os.environ.get(envvar)
            if raw is None:
                continue
            try:
                overrides[name] = parser(raw)
            except ValueError as exc:
                raise ValueError(f"{envvar}={raw!r}: {exc}") from None
        return cls(**overrides)


@dataclass(frozen=True)
class StopPrep:
    """A stop's shared inputs, made once by ``advance_at_stop_prep`` and read
    by each of its concurrent Reasoner rounds and its finalize.

    ``ctx`` is the stop's ``ToolContext``, which each round copies.
    ``sweep_records_seen`` is how many sweep records existed when the prep
    finished; a round reads those and none a later stop's prep appends.
    ``sweep_records`` are the ones this stop's sweep appended, which its
    ``stop_round.json`` keeps.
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
    sweep_records: list[dict]


@dataclass
class StopPerception:
    """One stop's perception, as ``update_perception`` recorded it.

    ``frame`` is the stop's RGB frame, ``corners`` its view-square ground
    corners [FL, FR, BR, BL], and ``masks`` the per-detection pixel masks
    keyed by the runtime ``detected_<N>`` id, in the frame's image space,
    each with the SAM label it was segmented under.
    """

    frame: Any
    corners: Any
    masks: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class SearchSnapshot:
    """Read-only view of the commit, for the runner and the flight harness:
    the fid committed and its world position."""

    locked_detection_id: str | None
    confirmed_target_xy: tuple[float, float] | None


@dataclass
class _State:
    """Mutable per-episode autonomy state owned by ``SearchLoop``."""

    runtime_graph: object  # ObjectGraph
    # One item per detection upserted; a fresh compile's Interpret reads it
    # as the evidence brief.
    evidence_log: list[EvidenceItem] = field(default_factory=list)
    # The target noun the compile's receipt names.
    last_target_noun: str | None = None
    # The last instruction compiled (``SearchLoop.should_compile``).
    last_intel_text: str | None = None
    # The concept union the segmenter holds; every compile adds its union to it.
    sam_concepts: list[str] = field(default_factory=list)
    locked_detection_id: str | None = None
    confirmed_target_xy: tuple[float, float] | None = None
    # One past the last compile turn that kept a Reasoner: the alive
    # Reasoners' turn is ``compile_seq - 1``.
    compile_seq: int = 0
    # Reasoner stop rounds that ended with no ranking after the transport's
    # retries; the episode goes on and the row counts them.
    stop_rounds_lost_to_transport: int = 0
    # Per world-tracker track, the voxels it projected to over every frame it
    # was seen in: ``{"voxels": (N, 3) int32, "last_frame"}``, evicted after ``ACCUMULATOR_MAX_AGE_FRAMES`` unseen.
    # The 3D matcher reads the union, so coverage grows as views accrue.
    _track_voxel_sets: dict[str, dict] = field(default_factory=dict)
    # Track id -> the ``detected_<N>`` node it upserted into.
    _track_to_detected: dict[str, str] = field(default_factory=dict)
    # ``ExaminerMemory``: predicate confirmations and refutations carried
    # across stops.
    _examiner_memory: Any = None
    # Every Examiner verdict, in order; the Judge reads it.
    _examiner_verdict_archive: list[dict] = field(default_factory=list)
    # Per Reasoner id, the ``Reasoner`` that ran Ground and Ask; its stop
    # rounds continue the same conversation (shared prefix cache).
    reasoners: dict[int, Any] = field(default_factory=dict)
    # Per Reasoner id, the stop ids it has seen; a stop is never served twice.
    reasoner_stop_history: dict[int, list[str]] = field(default_factory=dict)
    # Per Reasoner id, the compiler's finalized record (receipt, plan).
    reasoner_finalized: dict[int, dict] = field(default_factory=dict)
    # The kept Reasoners: the first M whose plans passed the broken filter.
    reasoner_alive_rids: set[int] = field(default_factory=set)
    # Per Reasoner id, the observations its Ask authored; fixed for the flight.
    reasoner_observations: dict[int, list[dict]] = field(default_factory=dict)
    # Per Reasoner id, its latest ranking (``CandidateBelief`` list); a
    # carry-on reply leaves it in place.
    reasoner_candidates: dict[int, list[Any]] = field(default_factory=dict)
    # Second passes the Judge has requested this episode.
    judge_extension_count: int = 0
    # The pending second-pass request (``round``, ``reason``,
    # ``viewpoints_to_revisit``) the next pass's stop packets show; ``None``
    # once the Judge commits.
    judge_last_extension: dict | None = None
    # Stops finalized this compile turn; numbers ``stop_<NNN>/`` records.
    stop_round_seq: int = 0
    # Each stop's perception by ``step_idx``, held until the stop is
    # finalized (~12 MB per 2,016-pixel frame); a pass perceives every stop
    # before grading any.
    perception_by_step: dict[int, StopPerception] = field(default_factory=dict)
    # Per Reasoner id, its question forest from Ask; ids are prefixed
    # ``r{i}::`` so they are unique across Reasoners.
    reasoner_questions: dict[int, list[dict]] = field(default_factory=dict)
    # The graph's deterministic checks of each leaf, appended at every stop's
    # prep (``cross_pollinate.cross_pollinate_evidence``); the stop packets
    # render them under the leaves they check.
    cross_pollinate_records: list[dict] = field(default_factory=list)
