"""Tour synthesizer: turn per-reasoner tour plans into a fixed visit list.

Each Stage 2 reasoner emits a tour plan with per-observation priorities
(``submit_tour_plan``); :func:`is_reasoner_plan_broken` drops any
reasoner whose observations reach no question-tree leaf with a
non-empty ``referent_fid``; :func:`synthesize_tour` collapses the
surviving per-reasoner observations onto unique ``(target_fid,
target_pose, view_intent, view_face, view_from_fid)`` tuples via
:func:`dedup_and_aggregate` and orders the resulting stops with
:func:`shortest_hamiltonian_path` under straight-line distance.
Every stop is visited; there is no prize, no skipping, no budget.

Per-stop pose is picked by the voxel-grid picker
``_pick_observation_pose`` → ``perception.viewpoint.pick_viewpoint`` ->
``PerspectivePicker`` (flightsim) / ``OrthographicPicker`` (citynav_native).
It builds a 2.5D voxel grid from the runtime ObjectGraph, samples
candidates (ring around target when no ``view_from_fid`` is set,
lines through any target-cell × any view-from-cell otherwise),
rejects candidates whose xy lands within ``voxel_picker_headroom_m``
of an occupied roof OR inside the target's footprint, and scores
survivors by the Johnson + Massios-Fisher + Koopman per-object term
× composition (target-frame-fraction window + diversity bonus) with
per-task face weights (roof hits / wall hits weighted differently
for ``attribute`` vs ``spatial_relation`` tasks). Local-search
refinement around the winner closes any sub-optimal-sample-edge gap.
Per-component score diag lands on each ``TourStop`` as
``pose_picker_diag`` and persists into ``tour.json``.

The runtime executor (the compliant-parallel sweep) visits each stop's
pose and captures one nadir orthographic frame there; the stop's
``leaves`` carry the per-leaf questions the MLLM examiner grades.
"""

from __future__ import annotations

import concurrent.futures
import itertools
import json
import logging
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence, cast

import numpy as np


log = logging.getLogger(__name__)

TOUR_SCHEMA_VERSION = "1.0"
TOUR_SYNTHESIZER_VERSION = "1.0"

# Stop-count thresholds for the Hamiltonian-path planner.
_HAMILTON_BRUTE_FORCE_CEILING = 11
_HAMILTON_DP_CEILING = 20


@dataclass
class TourSynthesizerConfig:
    """Knobs that govern per-observation pose resolution, the gimbal
    sweep, and the shortest-path walk over the resulting tour stops.
    """

    fov_m: float = 120.0
    # CityNav-compliant agent action space (defaults from
    # vlnce/actions.py in the official CityNav repo). ``_snap_to_lattice``
    # quantises every resolved pose onto this grid: MOVE_FORWARD 5 m,
    # TURN ±30°, GO_UP/DOWN ±2 m.
    agent_forward_step_m: float = 5.0
    agent_yaw_step_deg: float = 30.0
    agent_altitude_step_m: float = 2.0

    # ── Voxel-grid pose picker (perception.viewpoint.perspective) ────────
    # Drives every observation's pose when the perspective picker is
    # dispatched. The orthographic picker ignores these; see
    # ``_pick_observation_pose``.
    voxel_picker_altitude_m: float = 80.0
    voxel_picker_headroom_m: float = 10.0
    # Koopman 1-exp cumulative coverage rate. 0.02 saturates at ~150 hits.
    voxel_picker_koopman_alpha: float = 0.02
    # Composition: target should occupy ~25% of the frame with sigma 0.20.
    voxel_picker_ideal_target_fraction: float = 0.25
    voxel_picker_target_fraction_sigma: float = 0.20
    # Diversity bonus saturates at 4 other features visible in frame.
    voxel_picker_diversity_saturation: int = 4
    # GSD-style range cap: drop the score sharply above this range so the
    # Johnson knee can't reward a distant-but-just-resolvable target.
    voxel_picker_max_useful_range_m: float = 200.0
    voxel_picker_range_softness_m: float = 30.0
    # Local-search refinement: after the coarse grid pick, sample N
    # offsets in a small radius around the winner and keep the better
    # pose if it scores higher.
    voxel_picker_refine_n: int = 8
    voxel_picker_refine_radius_m: float = 12.0
    # Multi-altitude retry for the feasibility-first sampler. When the
    # inverse-viewshed + airspace mask at the requested altitude is
    # empty (cars in courtyards behind 50-70 m rims), the picker lifts
    # the drone by ``altitude_lift_step_m`` (or jumps straight to the
    # analytic min observer altitude derived from the chord-clearance
    # bound, whichever is higher) and resamples. Hard ceiling at
    # ``altitude_lift_max_m`` so a fully occluded target returns None.
    voxel_picker_altitude_lift_step_m: float = 15.0
    voxel_picker_altitude_lift_max_m: float = 100.0
    # Annular sampler inside the feasible mask. ``sample_n`` draws 96
    # candidate poses per target: enough to cover the ring densely
    # while keeping per-target wall-time bounded.
    # ``annulus_fraction`` is the +/- fraction of the composition-optimal
    # slant range; widens automatically if the band underfills.
    voxel_picker_viewshed_sample_n: int = 96
    voxel_picker_viewshed_annulus_fraction: float = 0.5

    # ── Collective-coverage planner (perception.viewpoint.planner) ───────
    # When enabled, the synthesizer picks the shortest tour whose chosen
    # poses jointly cover every dedup'd observation's target. One pose
    # may serve multiple observations when its FOV / view square happens
    # to include them. Default True per the SR-under-200-steps budget
    # (project_citynav_compliance_audit.md): fewer stops directly reduce
    # step count, which is the single biggest SR lever.
    viewpoint_collective: bool = True
    # CP-SAT primary, greedy weighted set-cover fallback. CP-SAT is
    # exact at this scale (5-15 reqs x 1 candidate / req under the v1
    # picker = small ILP). Greedy ships as the safety net (CP-SAT
    # INFEASIBLE / timeout / ortools missing).
    viewpoint_collective_solver: str = "cp_sat"
    viewpoint_collective_solver_timeout_s: float = 5.0
    # Coverage-multiplier safety knob. Coverage threshold per req =
    # ``mult * _JOHNSON_PX_BY_TASK[task(req)]``. Default 1.0 matches
    # the picker's Johnson threshold exactly; raise above 1.0 to require
    # a sturdier covering pose.
    viewpoint_collective_coverage_mult: float = 1.0
    # Orthographic picker's view-square safety margin. Absorbs yaw-warp
    # jitter at the rotated square's edge.
    viewpoint_collective_ortho_margin_m: float = 5.0


ViewIntent = Literal["top_down", "side", "any"]
ViewFace = Literal["north", "south", "east", "west", "principal", "any"]


def rasterise_height_map(runtime_graph: Any, grid_shape: tuple[int, int]) -> np.ndarray:
    """``(H, W) float32`` height-above-ground stamped from the graph.

    Iterates every ``MapObject`` on ``runtime_graph.nodes``; reads its
    ``tags["height_m"]`` (or ``tags["height"]``); rasterises that height
    onto the node's ``cells`` (``(N, 2) int32`` row/col list) via a
    per-cell ``max`` so taller buildings dominate overlapping
    footprints. Nodes with no height tag or no cells are skipped.

    Used by the visibility-driven pose resolver to threshold an
    obstacle grid at a flight altitude. Pure NumPy, no GPU.
    """
    H, W = int(grid_shape[0]), int(grid_shape[1])
    height_map = np.zeros((H, W), dtype=np.float32)
    nodes = getattr(runtime_graph, "nodes", None)
    if not isinstance(nodes, dict):
        return height_map
    for node in nodes.values():
        tags = getattr(node, "tags", None)
        if not isinstance(tags, dict):
            continue
        raw = tags.get("height_m")
        if raw is None:
            raw = tags.get("height")
        if raw is None:
            continue
        try:
            h = float(raw)
        except (TypeError, ValueError):
            continue
        if not (h > 0.0):
            continue
        cells = getattr(node, "cells", None)
        if cells is None:
            continue
        try:
            cells_arr = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
        except (TypeError, ValueError):
            continue
        if cells_arr.size == 0:
            continue
        rs = cells_arr[:, 0]
        cs = cells_arr[:, 1]
        in_bounds = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
        if not in_bounds.any():
            continue
        rs = rs[in_bounds]
        cs = cs[in_bounds]
        # np.maximum.at is the right primitive: scattered max-stamp.
        np.maximum.at(height_map, (rs, cs), np.float32(h))
    return height_map


@dataclass
class Observation:
    """One (target, leaf-question-ids) pair the reasoner wants to resolve at a pose.

    Every waypoint carries a list of observations. Each observation
    names what the examiner should *look at* (a graph feature, a
    runtime detection, or a target pose for free-form discovery) and
    the ids of the leaf questions the examiner should grade about it.
    A single pose can carry multiple observations when its FOV covers
    multiple targets.

    The mode (exploit / cover / discover) is a label the dashboard
    derives from the observation shape:

      - one observation, ``target_fid`` resolves to a high-priority
        candidate -> exploit
      - several observations spanning an anchor's neighbours -> cover
      - observations with ``target_fid`` and ``target_pose`` both
        ``None`` -> discover

    ``question_ids`` references leaf Question nodes that live on the
    contributing reasoner's Question forest. The runtime resolves
    the leaf payload at examiner time.
    """

    # The thing to observe. Exactly one of ``target_fid`` /
    # ``target_pose`` is typically set:
    #   - ``target_fid``: feature_id from the runtime graph
    #     (cityref_<N>, detected_<N>, road_<N>, building_<N>, ...).
    #   - ``target_pose``: world (x, y) when the observation is an
    #     area / region without a discrete graph feature (discovery
    #     mode, lawnmower coverage of an open space).
    # When both are ``None``, the observation is "look around at this
    # pose and answer the listed leaves about whatever is visible".
    target_fid: str | None = None
    target_pose: tuple[float, float] | None = None
    # Ids of leaf Question nodes the examiner should grade at this
    # observation. Resolved against the contributing reasoner's
    # Question forest at runtime.
    question_ids: list[str] = field(default_factory=list)
    # Reasoner's prior on importance of this observation, in [0, 1].
    # Aggregated across reasoners by the synthesizer.
    priority: float = 0.5
    # View hints: which face of the target the examiner needs to see,
    # which anchor the camera should look *from*, etc. Same semantics
    # as the previous waypoint-level fields but per-target so the
    # synthesizer's pose resolver can pick a pose that satisfies all
    # observations on a waypoint.
    view_intent: Literal["top_down", "side", "any"] = "any"
    view_face: ViewFace = "any"
    view_from_fid: str | None = None
    # Operator-facing label for the dashboard ("Building", "Willmore
    # Road", "light blue car"). Used for marker colouring and the
    # per-stop hover popup; not load-bearing for verification.
    intel_target: str = ""


@dataclass
class ReasonerPlan:
    """Per-reasoner tour plan.

    The reasoner emits a Question forest (``questions``) and a flat
    ``observations`` list whose entries reference leaf ids on the
    forest. The deterministic resolver translates each observation
    into a drone pose and gimbal target; each observation becomes its
    own ``TourStop``.
    """

    h_index: int
    observations: list[Observation] = field(default_factory=list)
    questions: list[dict] = field(default_factory=list)
    bindings_receipt: dict = field(default_factory=dict)
    intel_text: str = ""


def is_reasoner_plan_broken(plan: "ReasonerPlan") -> bool:
    """Deterministic broken-reasoner predicate.

    A reasoner is broken iff it has no observations, or no
    observation's ``question_ids`` reaches a question-tree leaf
    carrying a non-empty ``referent_fid``. Broken reasoners
    contribute no stops to the tour.
    """
    if not plan.observations:
        return True
    leaves_by_id: dict[str, dict] = {}
    for node in plan.questions or []:
        if not isinstance(node, dict):
            continue
        if node.get("kind") != "leaf":
            continue
        nid = node.get("id")
        if isinstance(nid, str) and nid:
            leaves_by_id[nid] = node
    for obs in plan.observations:
        for qid in obs.question_ids or []:
            if not isinstance(qid, str):
                continue
            leaf = leaves_by_id.get(qid)
            if leaf is None:
                continue
            ref = leaf.get("referent_fid")
            if isinstance(ref, str) and ref.strip():
                return False
    return True


@dataclass
class TourStop:
    """One stop on the synthesized tour.

    Like ``ProposedWaypoint``, a stop is a pose plus observations.
    """

    stop_id: str
    pose: tuple[float, float, float, float]
    observe_radius_m: float
    observations: list[Observation] = field(default_factory=list)
    contributing_reasoners: list[dict] = field(default_factory=list)
    # Authoritative per-leaf evidence payload the runtime examiner fires
    # against. Each entry carries
    # ``{leaf_id, h_index, obs_idx, anchor_fid, view_spec,
    #   question_text, attribute_axis, referent_fid, objects_to_mask,
    #   priority, intel_target}``. Populated by the leaf-grained
    # collective synthesizer (and the per-obs fallback when collective
    # coverage is disabled).
    leaves: list[dict] = field(default_factory=list)
    # Per-backend picker diag (perspective: score breakdown; orthographic:
    # source / target_xy / altitude) so a post-mortem can read tour.json
    # and see why this pose won. Empty dict when no picker fired.
    pose_picker_diag: dict | None = None


def _snap_to_lattice(
    pose: tuple[float, float, float, float],
    *,
    forward_step_m: float = 5.0,
    yaw_step_deg: float = 30.0,
    alt_step_m: float = 2.0,
) -> tuple[float, float, float, float]:
    """Snap a continuous pose onto the CityNav agent's discrete lattice.

    The agent action space is ``MOVE_FORWARD 5 m``, ``TURN ±30°``,
    ``GO_UP / GO_DOWN ±2 m``. Snap to absolute world multiples of
    those steps so two stops with nearby continuous poses land on the
    same lattice node when they should and on different nodes when
    they shouldn't. Heading is wrapped into ``[0, 360)``.
    """
    x, y, alt_m, heading_deg = pose
    x_snap = round(float(x) / float(forward_step_m)) * float(forward_step_m)
    y_snap = round(float(y) / float(forward_step_m)) * float(forward_step_m)
    alt_snap = round(float(alt_m) / float(alt_step_m)) * float(alt_step_m)
    heading_snap = (
        round(float(heading_deg) / float(yaw_step_deg)) * float(yaw_step_deg)
    ) % 360.0
    return (x_snap, y_snap, alt_snap, heading_snap)


@dataclass
class _ResolverContext:
    """Inputs the per-observation pose resolver needs.

    Bundles ``runtime_graph``, ``bounds``, ``cell_size_m``,
    optional ``height_map`` and ``sensor_config`` plus the
    backend / altitude hint the viewpoint dispatcher needs so call
    sites pass one object instead of seven positional arguments.
    """

    runtime_graph: Any
    bounds: tuple[float, float, float, float] | None
    cell_size_m: float | None
    height_map: np.ndarray | None
    sensor_config: dict | str | None
    # Observation backend the runtime crops frames through; drives
    # ``perception.viewpoint`` dispatch. REQUIRED (no default): a silent
    # "flightsim" default routed citynav_native/GeoNav reqs to the
    # perspective pose server and let the mismatch slip through. Every
    # construction site must pass it so a missing thread fails loud.
    observation_backend: str
    # Altitude hint for backends whose picker needs it (today only
    # ``citynav_native``'s OrthographicPicker). The perspective picker
    # ignores this; it reads ``cfg.voxel_picker_altitude_m`` instead.
    start_altitude_m: float | None = None
    # Per-block upstream ground datum (``GROUND_LEVEL[map]``) the
    # orthographic picker uses to size the altitude-driven view square
    # (``side = 2 * (alt - ground)``). Supplied by the caller so the
    # picker never reads a per-object height prior. ``None`` for the
    # perspective backend, which ignores it.
    ortho_ground_z_m: float | None = None
    # Side-channel keyed by ``_observation_pose_key`` so the viewpoint
    # picker can surface its per-component score breakdown to the stop
    # record. The dedup_and_aggregate pass reads this back and attaches
    # it to the TourStop after ``_resolve_observation_pose`` returns,
    # so it lands in tour.json for post-mortem.
    pose_picker_diags: dict[tuple, dict[str, Any]] = field(default_factory=dict)


def _observation_pose_key(obs: "Observation") -> tuple:
    """The 5-tuple the synthesiser uses to dedup observations.

    ``dedup_and_aggregate`` and the pose cache both key on this exact
    shape so a pose computed during pre-warming hits the cache when
    the synthesiser later asks for it.
    """
    target_pose_key = (
        (float(obs.target_pose[0]), float(obs.target_pose[1]))
        if obs.target_pose is not None
        else None
    )
    return (
        obs.target_fid,
        target_pose_key,
        obs.view_intent,
        obs.view_face,
        obs.view_from_fid,
    )


class PoseCache:
    """Thread-safe future-keyed cache for per-observation pose picks.

    The compiler creates one of these per compile turn the moment
    Stage 2/3 starts. Each reasoner's greedy-finalize hook calls
    :meth:`prewarm` with that reasoner's observations; identical
    tuples across reasoners dispatch a single underlying compute.
    By the time the cross-grader returns and the tour synthesiser
    fires, the cache is fully populated and ``synthesize_tour``
    becomes pure lookup.

    The perspective picker's voxel raycast inside
    :func:`_pick_observation_pose` is the load-bearing cost
    (~150 ms per pose); parallelising it under the grader wall is the
    main win. The orthographic picker is microseconds, so pre-warming
    is essentially free there.

    Pose computation is deterministic in the 5-tuple
    ``(target_fid, target_pose, view_intent, view_face, view_from_fid)``;
    nothing the grader produces changes the picked pose, so the cache
    is correct even though the prewarmer runs before grading.
    """

    def __init__(self, max_workers: int = 4) -> None:
        self._cache: dict[tuple, concurrent.futures.Future] = {}
        self._lock = threading.Lock()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="pose-prewarm",
        )
        self._closed = False

    def prewarm(
        self,
        observations: list,
        ctx: _ResolverContext,
        cfg: TourSynthesizerConfig,
    ) -> int:
        """Submit one pose compute per *new* unique tuple. Returns the
        number of compute calls actually dispatched (0 if every tuple
        was already in the cache or the cache is closed)."""
        if self._closed:
            return 0
        dispatched = 0
        for obs in observations:
            if not obs.target_fid and obs.target_pose is None:
                continue
            key = _observation_pose_key(obs)
            with self._lock:
                if key in self._cache:
                    continue
                fut = self._executor.submit(
                    _resolve_observation_pose_uncached, obs, ctx, cfg
                )
                self._cache[key] = fut
                dispatched += 1
        return dispatched

    def get_or_compute(
        self,
        obs: "Observation",
        ctx: _ResolverContext,
        cfg: TourSynthesizerConfig,
    ) -> tuple[float, float, float, float] | None:
        """Return the cached pose (waiting on an in-flight compute when
        necessary) or fall through to a live compute on cache miss.

        Miss path also stores the freshly-computed result so a later
        identical lookup hits the cache. The miss path covers the
        narrow case where the synthesiser sees an observation the
        compiler never prewarmed (e.g., observations injected by a
        grader-driven revision, or a compile path with no prewarming
        thread).
        """
        key = _observation_pose_key(obs)
        with self._lock:
            fut = self._cache.get(key)
        if fut is not None:
            return cast("tuple[float, float, float, float] | None", fut.result())
        pose = _resolve_observation_pose_uncached(obs, ctx, cfg)
        done = concurrent.futures.Future()  # type: ignore[var-annotated]
        done.set_result(pose)
        with self._lock:
            self._cache.setdefault(key, done)
        return pose

    def stats(self) -> dict:
        """Snapshot for logging: how many tuples have landed."""
        with self._lock:
            n_total = len(self._cache)
            n_done = sum(1 for f in self._cache.values() if f.done())
        return {"n_total": n_total, "n_done": n_done}

    def shutdown(self) -> None:
        """Release the prewarm threadpool. Idempotent."""
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=False)


def _node_centroid_rc(runtime_graph: Any, fid: str) -> tuple[int, int] | None:
    """Read ``(row, col)`` from the runtime graph's node entry."""
    nodes = getattr(runtime_graph, "nodes", None)
    if not isinstance(nodes, dict):
        return None
    node = nodes.get(fid)
    if node is None:
        return None
    centroid = getattr(node, "centroid", None)
    if not isinstance(centroid, (list, tuple)) or len(centroid) != 2:
        return None
    try:
        return (int(round(float(centroid[0]))), int(round(float(centroid[1]))))
    except (TypeError, ValueError):
        return None


def _runtime_graph_to_cityref_features(
    runtime_graph: Any,
) -> dict[str, list[dict[str, Any]]]:
    """Adapt a runtime ObjectGraph into the per-class feature-dict shape
    the viewpoint picker consumes.

    Each ObjectGraph node (a ``MapObject``) carries the fields we need:
    ``cells`` (sparse (row, col) array), ``centroid``, ``class_name``,
    ``name``, and ``tags`` (with ``altitude_m`` / ``height_m`` as strings
    from the bake). Nodes whose id doesn't follow the ``cityref_<int>``
    convention (e.g. ``detected_<N>``) are skipped -- the feature dict
    is a prebake layer, not a runtime layer.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    nodes = getattr(runtime_graph, "nodes", None) or {}
    mask_cache = None
    try:
        from worlds.sws.graph.mask_cache import get_mask_cache

        mask_cache = get_mask_cache(runtime_graph)
    except Exception:
        mask_cache = None
    n_total = 0
    n_non_cityref = 0
    n_bad_int_parse = 0
    n_no_cells = 0
    n_empty_cells = 0
    n_bad_cells_shape = 0
    for nid, node in nodes.items():
        n_total += 1
        if not isinstance(nid, str) or not nid.startswith("cityref_"):
            n_non_cityref += 1
            continue
        try:
            cid = int(nid.split("_", 1)[1])
        except ValueError:
            n_bad_int_parse += 1
            continue
        cells = getattr(node, "cells", None)
        if cells is None and mask_cache is not None and nid in mask_cache:
            try:
                cells = mask_cache.read_cells(nid)
            except Exception:
                cells = None
        if cells is None:
            n_no_cells += 1
            continue
        try:
            arr = np.asarray(cells, dtype=np.int32).reshape(-1, 2)
        except Exception:
            n_bad_cells_shape += 1
            continue
        if arr.size == 0:
            n_empty_cells += 1
            continue
        centroid = getattr(node, "centroid", None) or (
            int(round(arr[:, 0].mean())),
            int(round(arr[:, 1].mean())),
        )
        tags = getattr(node, "tags", {}) or {}
        try:
            altitude_m = float(tags.get("altitude_m", 0.0))
        except (TypeError, ValueError):
            altitude_m = 0.0
        try:
            height_m = float(tags.get("height_m", 0.0))
        except (TypeError, ValueError):
            height_m = 0.0
        class_name = str(getattr(node, "class_name", "") or "unknown")
        feat = {
            "name": getattr(node, "name", None) or "",
            "cells": arr.tolist(),
            "centroid_row": int(centroid[0]),
            "centroid_col": int(centroid[1]),
            "cityref_id": cid,
            "altitude_m": altitude_m,
            "height_m": height_m,
        }
        out.setdefault(class_name, []).append(feat)
    if not out:
        log.warning(
            "_runtime_graph_to_cityref_features: empty result; nodes_seen=%d "
            "non_cityref=%d bad_int_parse=%d no_cells=%d empty_cells=%d "
            "bad_cells_shape=%d",
            n_total,
            n_non_cityref,
            n_bad_int_parse,
            n_no_cells,
            n_empty_cells,
            n_bad_cells_shape,
        )
    return out


def _target_xy_from_features(
    features: Mapping[str, Sequence[Mapping[str, Any]]],
    target_fid: str,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
) -> tuple[float, float] | None:
    """Resolve a target fid's world (x, y) centroid from the feature dict.

    Mirrors the centroid math in ``perception.viewpoint.perspective``
    so the orthographic picker (which ignores the voxel raycast) can
    still pin the drone over the target.
    """
    bx0, by0 = float(bounds[0]), float(bounds[1])
    cs = float(cell_size_m)
    for _cls, feats in features.items():
        for ft in feats:
            cid = ft.get("cityref_id")
            if cid is None or f"cityref_{cid}" != target_fid:
                continue
            cr = ft.get("centroid_row")
            cc = ft.get("centroid_col")
            if cr is None or cc is None:
                return None
            return (
                bx0 + (float(cc) + 0.5) * cs,
                by0 + (float(cr) + 0.5) * cs,
            )
    return None


def _build_viewpoint_request(
    obs: Observation,
    ctx: _ResolverContext,
    cfg: TourSynthesizerConfig,
) -> Any | None:
    """Build a ``perception.viewpoint.ViewpointRequest`` for one observation.

    Shared by the single-pose path (``_pick_observation_pose``) and the
    collective-coverage path (``_collective_resolve``) so both feed the
    same picker request shape. Returns ``None`` when the observation
    can't be turned into a request (no target_fid, missing context,
    perception import failure, features empty, centroid missing).
    """
    if obs.target_fid is None:
        log.warning(
            "_build_viewpoint_request: obs.target_fid is None "
            "(view_from=%s view_intent=%s view_face=%s); returning None",
            obs.view_from_fid,
            obs.view_intent,
            obs.view_face,
        )
        return None
    if ctx.bounds is None or ctx.cell_size_m is None:
        log.warning(
            "_build_viewpoint_request: target=%s missing ctx "
            "(bounds=%r cell_size=%r); returning None",
            obs.target_fid,
            ctx.bounds,
            ctx.cell_size_m,
        )
        return None
    try:
        from worlds.perception.sensor_spec import resolve_sensor
        from worlds.perception.viewpoint import ViewpointRequest
    except Exception:  # noqa: BLE001
        log.warning(
            "_build_viewpoint_request: target=%s perception import failed; "
            "returning None",
            obs.target_fid,
            exc_info=True,
        )
        return None

    features = _runtime_graph_to_cityref_features(ctx.runtime_graph)
    if not features:
        log.warning(
            "_build_viewpoint_request: target=%s features dict empty after "
            "_runtime_graph_to_cityref_features (see prior warning for counts); "
            "returning None",
            obs.target_fid,
        )
        return None

    target_xy = _target_xy_from_features(
        features, obs.target_fid, ctx.bounds, ctx.cell_size_m
    )
    if target_xy is None:
        log.warning(
            "_build_viewpoint_request: target=%s no centroid in features; returning None",
            obs.target_fid,
        )
        return None

    sensor = resolve_sensor(ctx.sensor_config) if ctx.sensor_config else None
    # Perspective tuning bag. Inert for the orthographic picker (it
    # reads ``altitude_hint_m`` + the collective-ortho knobs); kept
    # opaque so adding a backend that wants other knobs doesn't
    # perturb this signature.
    picker_knobs: dict[str, Any] = {
        "altitude_m": float(cfg.voxel_picker_altitude_m),
        "headroom_m": float(cfg.voxel_picker_headroom_m),
        "koopman_alpha": float(cfg.voxel_picker_koopman_alpha),
        "ideal_target_fraction": float(cfg.voxel_picker_ideal_target_fraction),
        "target_fraction_sigma": float(cfg.voxel_picker_target_fraction_sigma),
        "diversity_saturation": int(cfg.voxel_picker_diversity_saturation),
        "max_useful_range_m": float(cfg.voxel_picker_max_useful_range_m),
        "range_softness_m": float(cfg.voxel_picker_range_softness_m),
        "refine_n": int(cfg.voxel_picker_refine_n),
        "refine_radius_m": float(cfg.voxel_picker_refine_radius_m),
        "altitude_lift_step_m": float(cfg.voxel_picker_altitude_lift_step_m),
        "altitude_lift_max_m": float(cfg.voxel_picker_altitude_lift_max_m),
        "viewshed_sample_n": int(cfg.voxel_picker_viewshed_sample_n),
        "viewshed_annulus_fraction": float(cfg.voxel_picker_viewshed_annulus_fraction),
        "collective_coverage_mult": float(cfg.viewpoint_collective_coverage_mult),
        "collective_ortho_margin_m": float(cfg.viewpoint_collective_ortho_margin_m),
        # Per-block upstream ground datum for the orthographic view-square
        # sizing (citynav_native). Defaults to 0 when the backend doesn't
        # supply one; the perspective picker ignores it.
        "ortho_ground_z_m": (
            float(ctx.ortho_ground_z_m) if ctx.ortho_ground_z_m is not None else 0.0
        ),
    }

    altitude_hint_m = (
        float(ctx.start_altitude_m)
        if ctx.start_altitude_m is not None
        else float(cfg.voxel_picker_altitude_m)
    )

    return ViewpointRequest(
        target_fid=obs.target_fid,
        target_xy=target_xy,
        features=features,
        bounds=ctx.bounds,
        cell_size_m=float(ctx.cell_size_m),
        height_map=ctx.height_map,
        view_intent=str(obs.view_intent),
        view_face=str(obs.view_face),
        view_from_fid=obs.view_from_fid,
        sensor=sensor,
        altitude_hint_m=altitude_hint_m,
        backend=str(ctx.observation_backend),
        picker_knobs=picker_knobs,
    )


def _pick_observation_pose(
    obs: Observation,
    ctx: _ResolverContext,
    cfg: TourSynthesizerConfig,
) -> tuple[float, float, float, float] | None:
    """Per-observation pose picker. Dispatches to the
    ``perception.viewpoint`` picker registered for
    ``ctx.observation_backend``.

    Returns the canonical ``(x, y, altitude_m, heading_deg)`` tuple
    ``_snap_to_lattice`` consumes, or ``None`` when the picker finds
    no clear pose (caller drops the observation).
    """
    req = _build_viewpoint_request(obs, ctx, cfg)
    if req is None:
        return None
    try:
        from worlds.perception.viewpoint import pick_viewpoint
    except Exception:  # noqa: BLE001
        log.warning(
            "_pick_observation_pose: target=%s perception import failed; "
            "returning None",
            obs.target_fid,
            exc_info=True,
        )
        return None

    result = pick_viewpoint(req)
    if result is None:
        log.warning(
            "_pick_observation_pose: target=%s backend=%s view_from=%s "
            "pick_viewpoint returned None; dropping observation",
            obs.target_fid,
            ctx.observation_backend,
            obs.view_from_fid,
        )
        return None

    log.info(
        "viewpoint pose target=%s backend=%s view_from=%s "
        "pose=(%.1f, %.1f, %.1f) yaw=%.1f source=%s",
        obs.target_fid,
        ctx.observation_backend,
        obs.view_from_fid,
        result.pose_xy[0],
        result.pose_xy[1],
        result.altitude_m,
        result.yaw_deg,
        result.diag.get("source"),
    )

    # Stash the JSON-serialisable diag in the resolver-context side-
    # channel keyed by the observation's dedup tuple. dedup_and_aggregate
    # reads this back after _resolve_observation_pose returns and
    # attaches it to the TourStop. Per-backend diag shape (perspective
    # vs orthographic) lands as-is; the picker already coerced numpy
    # scalars to Python types before returning.
    ctx.pose_picker_diags[_observation_pose_key(obs)] = dict(result.diag)
    return (
        float(result.pose_xy[0]),
        float(result.pose_xy[1]),
        float(result.altitude_m),
        float(result.yaw_deg),
    )


def _resolve_observation_pose_uncached(
    obs: Observation,
    ctx: _ResolverContext,
    cfg: TourSynthesizerConfig,
) -> tuple[float, float, float, float] | None:
    """Pick a lattice-snapped drone pose for one observation.

    Returns ``None`` when the observation can't be resolved (its
    ``target_fid`` has no node in the runtime graph and there is no
    ``target_pose``). The caller drops unresolved observations.
    """
    # The voxel-grid pose picker is the only path. It enforces the
    # airspace check (drone xy not inside any feature's footprint with
    # cell_top within ``headroom_m`` of drone altitude), the "drone on
    # a line from any X-cell to any Y-cell, never over X" geometric
    # constraint when ``view_from_fid`` is set, the Johnson +
    # Massios-Fisher + Koopman + composition score with per-task face
    # weights, and a local-search refinement around the winner.
    # Returns None when the picker can't find any clear pose (target
    # absent from the voxel grid, every candidate failed the airspace
    # check, no rays hit the target). The caller drops the observation
    # in that case -- matches the pre-existing "unresolvable
    # observation" contract.
    picked_pose = _pick_observation_pose(obs, ctx, cfg)
    if picked_pose is None:
        log.warning(
            "_resolve_observation_pose_uncached: viewpoint picker returned None "
            "for target=%s backend=%s view_from=%s view_intent=%s view_face=%s "
            "(see prior _pick_observation_pose warnings); dropping observation",
            obs.target_fid,
            ctx.observation_backend,
            obs.view_from_fid,
            obs.view_intent,
            obs.view_face,
        )
        return None
    return _snap_to_lattice(
        picked_pose,
        forward_step_m=cfg.agent_forward_step_m,
        yaw_step_deg=cfg.agent_yaw_step_deg,
        alt_step_m=cfg.agent_altitude_step_m,
    )


def _resolve_observation_pose(
    obs: Observation,
    ctx: _ResolverContext,
    cfg: TourSynthesizerConfig,
    *,
    pose_cache: PoseCache | None = None,
) -> tuple[float, float, float, float] | None:
    """Cache-aware wrapper around :func:`_resolve_observation_pose_uncached`.

    On cache hit, waits on the prewarmed compute (already done in most
    cases since the prewarmer ran while the grader was still going).
    On cache miss, computes live and stores the result so any later
    identical lookup hits the cache.
    """
    if pose_cache is not None:
        return pose_cache.get_or_compute(obs, ctx, cfg)
    return _resolve_observation_pose_uncached(obs, ctx, cfg)


def _is_pose_authoritative_leaf(node: Mapping[str, Any]) -> bool:
    """Return True when a leaf's view_spec drives pose.

    A leaf whose ``view_spec`` is the all-sentinel composition shape
    (band=any, face=any, view_from_fid="", range_hint_m=0.0) has no
    pose authority on its own and should not contribute a per-leaf
    stop; the examiner still fires under a sibling leaf's pose when
    one exists at this anchor.
    """
    if node.get("kind") != "leaf":
        return False
    spec = node.get("view_spec") or {}
    if not isinstance(spec, dict):
        return False
    band = str(spec.get("band", "any"))
    face = str(spec.get("face", "any"))
    from_fid = str(spec.get("view_from_fid", "") or "").strip()
    try:
        range_hint = float(spec.get("range_hint_m", 0.0) or 0.0)
    except (TypeError, ValueError):
        range_hint = 0.0
    return not (
        band == "any" and face == "any" and not from_fid and range_hint == 0.0
    )


def _per_leaf_entries(
    plans: list["ReasonerPlan"],
) -> list[dict]:
    """Walk every alive plan and emit one entry per pose-authoritative leaf.

    Each entry carries everything the picker, the examiner, and the
    runtime need: the leaf's id, owning reasoner + observation
    indices, ``referent_fid`` (the picker target), ``view_spec``,
    question text + axis + ``objects_to_mask``, plus the owning
    observation's priority and intel_target. Returns entries in a
    stable iteration order (by reasoner index, then observation
    index, then leaf id) so cross-process planner runs land identical
    req-key sequences.
    """
    entries: list[dict] = []
    for plan in plans:
        if is_reasoner_plan_broken(plan):
            continue
        leaves_by_id: dict[str, dict] = {}
        for node in plan.questions or []:
            if not isinstance(node, dict):
                continue
            if node.get("kind") != "leaf":
                continue
            nid = node.get("id")
            if isinstance(nid, str) and nid:
                leaves_by_id[nid] = node
        for obs_idx, obs in enumerate(plan.observations or []):
            if not obs.question_ids:
                continue
            for qid in obs.question_ids:
                if not isinstance(qid, str):
                    continue
                qid = qid.strip()
                if not qid:
                    continue
                leaf = leaves_by_id.get(qid)
                if leaf is None:
                    continue
                if not _is_pose_authoritative_leaf(leaf):
                    continue
                referent = (leaf.get("referent_fid") or "").strip()
                if not referent:
                    continue
                spec = dict(leaf.get("view_spec") or {})
                req_key = (
                    f"r{int(plan.h_index)}__obs{obs_idx:03d}__leaf__{qid}"
                )
                entries.append(
                    {
                        "req_key": req_key,
                        "h_index": int(plan.h_index),
                        "obs_idx": obs_idx,
                        "leaf_id": qid,
                        "referent_fid": referent,
                        "view_spec": spec,
                        "question_text": str(leaf.get("text") or ""),
                        "attribute_axis": str(leaf.get("attribute_axis") or "other"),
                        "objects_to_mask": [
                            str(m)
                            for m in (leaf.get("objects_to_mask") or [])
                            if isinstance(m, str) and m.strip()
                        ],
                        "priority": float(obs.priority),
                        "intel_target": str(obs.intel_target or ""),
                        "obs_view_intent": str(obs.view_intent or "any"),
                        "obs_view_face": str(obs.view_face or "any"),
                        "obs_view_from_fid": obs.view_from_fid,
                        "obs_target_fid": obs.target_fid,
                    }
                )
    entries.sort(
        key=lambda e: (
            int(e["h_index"]),
            int(e["obs_idx"]),
            str(e["leaf_id"]),
        )
    )
    return entries


def _build_viewpoint_request_for_leaf(
    entry: dict,
    ctx: _ResolverContext,
    cfg: TourSynthesizerConfig,
) -> Any | None:
    """Build a ``ViewpointRequest`` from one leaf entry.

    Structurally identical to :func:`_build_viewpoint_request` but
    reads pose constraints from the leaf's ``view_spec`` (band, face,
    view_from_fid, range_hint_m). Adds ``range_hint_m`` to
    ``picker_knobs`` as a soft preference; the perspective picker
    folds it into its composition score, the orthographic picker
    ignores it.
    """
    target_fid = _entry_examiner_target_fid(entry)
    if not target_fid:
        return None
    if ctx.bounds is None or ctx.cell_size_m is None:
        log.warning(
            "_build_viewpoint_request_for_leaf: leaf=%s missing ctx "
            "(bounds=%r cell_size=%r); returning None",
            entry.get("leaf_id"),
            ctx.bounds,
            ctx.cell_size_m,
        )
        return None
    try:
        from worlds.perception.sensor_spec import resolve_sensor
        from worlds.perception.viewpoint import ViewpointRequest
    except Exception:  # noqa: BLE001
        log.warning(
            "_build_viewpoint_request_for_leaf: leaf=%s perception import failed",
            entry.get("leaf_id"),
            exc_info=True,
        )
        return None

    features = _runtime_graph_to_cityref_features(ctx.runtime_graph)
    if not features:
        log.warning(
            "_build_viewpoint_request_for_leaf: leaf=%s target=%s "
            "features dict empty",
            entry.get("leaf_id"),
            target_fid,
        )
        return None

    target_xy = _target_xy_from_features(
        features, target_fid, ctx.bounds, ctx.cell_size_m
    )
    if target_xy is None:
        log.warning(
            "_build_viewpoint_request_for_leaf: leaf=%s target=%s "
            "no centroid in features",
            entry.get("leaf_id"),
            target_fid,
        )
        return None

    spec = entry.get("view_spec") or {}
    view_intent = str(spec.get("band", "any"))
    view_face = str(spec.get("face", "any"))
    from_fid = str(spec.get("view_from_fid", "") or "").strip()
    view_from_fid = from_fid if from_fid else None
    try:
        range_hint = float(spec.get("range_hint_m", 0.0) or 0.0)
    except (TypeError, ValueError):
        range_hint = 0.0

    sensor = resolve_sensor(ctx.sensor_config) if ctx.sensor_config else None
    picker_knobs: dict[str, Any] = {
        "altitude_m": float(cfg.voxel_picker_altitude_m),
        "headroom_m": float(cfg.voxel_picker_headroom_m),
        "koopman_alpha": float(cfg.voxel_picker_koopman_alpha),
        "ideal_target_fraction": float(cfg.voxel_picker_ideal_target_fraction),
        "target_fraction_sigma": float(cfg.voxel_picker_target_fraction_sigma),
        "diversity_saturation": int(cfg.voxel_picker_diversity_saturation),
        "max_useful_range_m": float(cfg.voxel_picker_max_useful_range_m),
        "range_softness_m": float(cfg.voxel_picker_range_softness_m),
        "refine_n": int(cfg.voxel_picker_refine_n),
        "refine_radius_m": float(cfg.voxel_picker_refine_radius_m),
        "altitude_lift_step_m": float(cfg.voxel_picker_altitude_lift_step_m),
        "altitude_lift_max_m": float(cfg.voxel_picker_altitude_lift_max_m),
        "viewshed_sample_n": int(cfg.voxel_picker_viewshed_sample_n),
        "viewshed_annulus_fraction": float(cfg.voxel_picker_viewshed_annulus_fraction),
        "collective_coverage_mult": float(cfg.viewpoint_collective_coverage_mult),
        "collective_ortho_margin_m": float(cfg.viewpoint_collective_ortho_margin_m),
        "ortho_ground_z_m": (
            float(ctx.ortho_ground_z_m) if ctx.ortho_ground_z_m is not None else 0.0
        ),
        # Soft slant-range preference; 0.0 = no hint, picker uses
        # its default ``max_useful_range_m`` behaviour unchanged.
        "range_hint_m": float(range_hint),
    }

    altitude_hint_m = (
        float(ctx.start_altitude_m)
        if ctx.start_altitude_m is not None
        else float(cfg.voxel_picker_altitude_m)
    )

    return ViewpointRequest(
        target_fid=target_fid,
        target_xy=target_xy,
        features=features,
        bounds=ctx.bounds,
        cell_size_m=float(ctx.cell_size_m),
        height_map=ctx.height_map,
        view_intent=view_intent,
        view_face=view_face,
        view_from_fid=view_from_fid,
        sensor=sensor,
        altitude_hint_m=altitude_hint_m,
        backend=str(ctx.observation_backend),
        picker_knobs=picker_knobs,
    )


def _entry_examiner_target_fid(entry: dict) -> str:
    target = str(entry.get("obs_target_fid") or "").strip()
    if target:
        return target
    return str(entry.get("referent_fid") or "").strip()


def _leaves_to_synthetic_observations(
    leaves_at_stop: list[dict],
) -> list[Observation]:
    """Roll leaves grouped at one stop up to examiner observations.

    The synthetic observations preserve the reasoner's candidate intent
    for examiner scoring and SPA / judge rendering. Prefer the owning
    observation's target_fid when present; fall back to the leaf
    referent for leaves that carry no target_fid and for anchor-only
    observations.
    Each target at the stop becomes one Observation whose
    ``question_ids`` is the union of the leaves' ids on that target,
    whose ``view_intent`` / ``view_face`` / ``view_from_fid`` summarise
    across the leaves' view_specs (consensus when uniform, ``"any"`` /
    ``None`` when mixed), and whose ``priority`` is the max across the
    contributing leaves.
    """
    by_target: dict[str, dict] = {}
    for leaf in leaves_at_stop:
        target = _entry_examiner_target_fid(leaf)
        if not target:
            continue
        bucket = by_target.get(target)
        if bucket is None:
            bucket = {
                "target_fid": target,
                "question_ids": [],
                "seen_ids": set(),
                "max_priority": 0.0,
                "intel_target": "",
                "bands": set(),
                "faces": set(),
                "from_fids": set(),
            }
            by_target[target] = bucket
        leaf_id = str(leaf.get("leaf_id") or "")
        if leaf_id and leaf_id not in bucket["seen_ids"]:
            bucket["seen_ids"].add(leaf_id)
            bucket["question_ids"].append(leaf_id)
        try:
            pr = float(leaf.get("priority") or 0.0)
        except (TypeError, ValueError):
            pr = 0.0
        if pr > bucket["max_priority"]:
            bucket["max_priority"] = pr
        intel = str(leaf.get("intel_target") or "")
        if intel and not bucket["intel_target"]:
            bucket["intel_target"] = intel
        spec = leaf.get("view_spec") or {}
        bucket["bands"].add(str(spec.get("band", "any")))
        bucket["faces"].add(str(spec.get("face", "any")))
        from_fid = str(spec.get("view_from_fid", "") or "").strip()
        bucket["from_fids"].add(from_fid if from_fid else "")

    out: list[Observation] = []
    for _target, b in by_target.items():
        bands = b["bands"]
        view_intent: Literal["top_down", "side", "any"] = (
            cast(Literal["top_down", "side", "any"], next(iter(bands)))
            if len(bands) == 1
            else "any"
        )
        faces = b["faces"]
        face = next(iter(faces)) if len(faces) == 1 else "any"
        view_face_cast = cast(ViewFace, face)
        from_fids = {f for f in b["from_fids"] if f}
        from_fid: str | None = next(iter(from_fids)) if len(from_fids) == 1 else None
        out.append(
            Observation(
                target_fid=str(b["target_fid"]),
                target_pose=None,
                question_ids=list(b["question_ids"]),
                priority=float(b["max_priority"]),
                view_intent=view_intent,
                view_face=view_face_cast,
                view_from_fid=from_fid,
                intel_target=str(b["intel_target"]),
            )
        )
    out.sort(key=lambda o: (-float(o.priority), str(o.target_fid or "")))
    return out


def dedup_and_aggregate_collective(
    plans: list[ReasonerPlan],
    ctx: _ResolverContext,
    cfg: TourSynthesizerConfig,
    *,
    start_xy: tuple[float, float],
) -> list[TourStop]:
    """Leaf-grained collective-coverage tour planner.

    Stage 1: walk every alive plan's pose-authoritative leaves
    (composition leaves and view_spec-sentinel leaves are skipped),
    build one ``ViewpointRequest`` per leaf keyed by
    ``r{i}__obs{j}__leaf__{leaf_id}``.

    Stage 2: call ``plan_collective_tour`` to pick the minimum-cost
    ordered cover. Compatible leaf specs collapse onto one
    ``CandidatePose``; incompatible specs (different bands or faces
    on the same anchor) get separate poses.

    Stage 3: materialise one ``TourStop`` per selected
    ``CandidatePose`` carrying the leaves its coverage set names.
    Uncovered leaves get per-leaf fallback stops via the per-obs
    single-pose path.

    Each stop's ``leaves`` is the authoritative payload the runtime
    examiner fires against; ``observations`` is the rolled-up summary
    that preserves the SPA contract.
    """
    leaf_entries = _per_leaf_entries(plans)

    eligible: list[dict] = []
    for entry in leaf_entries:
        vp_req = _build_viewpoint_request_for_leaf(entry, ctx, cfg)
        if vp_req is None:
            continue
        eligible.append({"entry": entry, "vp_req": vp_req})

    if not eligible:
        return []

    req_keys = [e["entry"]["req_key"] for e in eligible]
    reqs = [e["vp_req"] for e in eligible]
    entry_by_key = {e["entry"]["req_key"]: e["entry"] for e in eligible}

    try:
        from worlds.perception.viewpoint.planner import plan_collective_tour
    except Exception:  # noqa: BLE001 - import failure -> per-obs fallback
        log.warning(
            "dedup_and_aggregate_collective: planner import failed; "
            "falling back to per-leaf single-pose path for all %d leaves",
            len(eligible),
            exc_info=True,
        )
        return _per_leaf_fallback_stops(eligible, ctx, cfg)

    ordered_cands, summary = plan_collective_tour(
        reqs,
        start_xy,
        req_keys,
        solver=os.environ.get("WORLDS_TOUR_SOLVER") or str(cfg.viewpoint_collective_solver),
        solver_timeout_s=float(cfg.viewpoint_collective_solver_timeout_s),
    )

    stops: list[TourStop] = []
    covered_keys: set[str] = set()
    for cand_idx, cand in enumerate(ordered_cands):
        leaves_at_stop: list[dict] = []
        contributors: list[dict] = []
        per_leaf_diag: dict[str, dict[str, Any]] = {}
        for k in sorted(cand.coverage):
            entry = entry_by_key.get(k)
            if entry is None:
                continue
            leaves_at_stop.append(dict(entry))
            contributors.append(
                {
                    "h_index": int(entry["h_index"]),
                    "priority": float(entry["priority"]),
                    "target_fid": _entry_examiner_target_fid(entry),
                    "leaf_id": entry["leaf_id"],
                    "source": "tour_plan_leaf",
                }
            )
            pixels = (cand.diag.get("per_req_pixels") or {}).get(k, {})
            per_leaf_diag[k] = {
                "source": cand.diag.get("source"),
                "coverage_pixels": int(pixels.get("target_pixels", 0)),
                "view_from_pixels": int(pixels.get("view_from_pixels", 0)),
                "score": float(cand.score),
                "covered_by_pose_idx": cand_idx,
            }
            covered_keys.add(k)
        if not leaves_at_stop:
            continue
        leaves_at_stop.sort(
            key=lambda lf: (
                -float(lf.get("priority") or 0.0),
                str(lf.get("referent_fid") or ""),
                str(lf.get("leaf_id") or ""),
            )
        )
        observations = _leaves_to_synthetic_observations(leaves_at_stop)
        snapped_pose = _snap_to_lattice(
            (
                float(cand.pose_xy[0]),
                float(cand.pose_xy[1]),
                float(cand.altitude_m),
                float(cand.yaw_deg),
            ),
            forward_step_m=cfg.agent_forward_step_m,
            yaw_step_deg=cfg.agent_yaw_step_deg,
            alt_step_m=cfg.agent_altitude_step_m,
        )
        diag = {
            "schema": "collective_leaf_v1",
            "collective_summary": dict(summary),
            "pose_idx": cand_idx,
            "per_leaf": per_leaf_diag,
        }
        stops.append(
            TourStop(
                stop_id="",
                pose=snapped_pose,
                observe_radius_m=0.5 * float(cfg.fov_m),
                observations=observations,
                contributing_reasoners=contributors,
                leaves=leaves_at_stop,
                pose_picker_diag=diag,
            )
        )

    # Fallback: per-leaf single-pose stops for any leaf the planner
    # could not cover (empty candidate pool, INFEASIBLE, missed by
    # CP-SAT + greedy).
    uncovered = [e for e in eligible if e["entry"]["req_key"] not in covered_keys]
    if uncovered:
        stops.extend(_per_leaf_fallback_stops(uncovered, ctx, cfg, planner_summary=summary))

    stops.sort(
        key=lambda s: (
            -float(s.observations[0].priority) if s.observations else 0.0,
            str(s.observations[0].target_fid or "") if s.observations else "",
            s.observations[0].view_intent if s.observations else "",
            s.observations[0].view_face if s.observations else "",
        )
    )
    return stops


def _per_leaf_fallback_stops(
    eligible: list[dict],
    ctx: _ResolverContext,
    cfg: TourSynthesizerConfig,
    *,
    planner_summary: dict | None = None,
) -> list[TourStop]:
    """One TourStop per leaf via the single-pose path.

    Used by ``dedup_and_aggregate_collective`` for leaves the
    collective planner could not cover, and by the non-collective
    ``dedup_and_aggregate`` path as the whole-tour synthesizer.
    """
    stops: list[TourStop] = []
    try:
        from worlds.perception.viewpoint import pick_viewpoint
    except Exception:  # noqa: BLE001
        log.warning(
            "_per_leaf_fallback_stops: perception import failed; "
            "dropping %d leaves",
            len(eligible),
            exc_info=True,
        )
        return stops
    for bundle in eligible:
        entry = bundle["entry"]
        req = bundle["vp_req"]
        try:
            result = pick_viewpoint(req)
        except Exception:  # noqa: BLE001
            log.warning(
                "_per_leaf_fallback_stops: leaf=%s pick raised",
                entry.get("leaf_id"),
                exc_info=True,
            )
            continue
        if result is None:
            log.warning(
                "_per_leaf_fallback_stops: leaf=%s referent=%s "
                "pick_viewpoint returned None; dropping leaf",
                entry.get("leaf_id"),
                entry.get("referent_fid"),
            )
            continue
        snapped_pose = _snap_to_lattice(
            (
                float(result.pose_xy[0]),
                float(result.pose_xy[1]),
                float(result.altitude_m),
                float(result.yaw_deg),
            ),
            forward_step_m=cfg.agent_forward_step_m,
            yaw_step_deg=cfg.agent_yaw_step_deg,
            alt_step_m=cfg.agent_altitude_step_m,
        )
        leaves_at_stop = [dict(entry)]
        observations = _leaves_to_synthetic_observations(leaves_at_stop)
        diag = {
            "schema": "fallback_singleton_leaf",
            "originating_planner_summary": dict(planner_summary or {}),
            "leaf_id": entry.get("leaf_id"),
            "picker_diag": dict(result.diag),
        }
        stops.append(
            TourStop(
                stop_id="",
                pose=snapped_pose,
                observe_radius_m=0.5 * float(cfg.fov_m),
                observations=observations,
                contributing_reasoners=[
                    {
                        "h_index": int(entry["h_index"]),
                        "priority": float(entry["priority"]),
                        "target_fid": _entry_examiner_target_fid(entry),
                        "leaf_id": entry["leaf_id"],
                        "source": "tour_plan_leaf_fallback",
                    }
                ],
                leaves=leaves_at_stop,
                pose_picker_diag=diag,
            )
        )
    return stops


def dedup_and_aggregate(
    plans: list[ReasonerPlan],
    ctx: _ResolverContext,
    cfg: TourSynthesizerConfig,
    *,
    pose_cache: PoseCache | None = None,
) -> list[TourStop]:
    """Non-collective whole-tour synthesizer (leaf-grained).

    Walks every alive plan's pose-authoritative leaves; one ``TourStop``
    per leaf. Pose resolution runs through the per-leaf
    ``_per_leaf_fallback_stops`` helper, which dispatches the
    ``perception.viewpoint`` picker once per leaf. Used when
    ``cfg.viewpoint_collective`` is False or when the collective
    planner's import path fails.

    ``pose_cache`` is accepted for API compatibility with the existing
    compiler-side prewarming hook but is not consumed in the leaf-grained
    rewrite. The picker call itself amortises through the pose-resolution
    server when ``POSE_RESOLUTION_SERVER_URL`` is set.
    """
    del pose_cache  # leaf-grained path computes per-leaf; cache unused
    leaf_entries = _per_leaf_entries(plans)
    eligible: list[dict] = []
    for entry in leaf_entries:
        vp_req = _build_viewpoint_request_for_leaf(entry, ctx, cfg)
        if vp_req is None:
            continue
        eligible.append({"entry": entry, "vp_req": vp_req})
    stops = _per_leaf_fallback_stops(eligible, ctx, cfg)
    stops.sort(
        key=lambda s: (
            -float(s.observations[0].priority) if s.observations else 0.0,
            str(s.observations[0].target_fid or "") if s.observations else "",
            s.observations[0].view_intent if s.observations else "",
            s.observations[0].view_face if s.observations else "",
        )
    )
    for idx, stop in enumerate(stops):
        stop.stop_id = f"stop_{idx:03d}"
    return stops


def _build_time_matrix(
    *,
    stops: list[TourStop],
    start_xy: tuple[float, float],
) -> np.ndarray:
    """Build the ``(n+1) x (n+1)`` straight-line distance matrix over
    ``(start, *stops)``.

    The drone flies GCS-supplied waypoints directly via the flight
    controller in straight lines, so the honest pairwise ordering cost
    is Euclidean distance between stop XYs. Index 0 is the start;
    index ``i+1`` is ``stops[i]``.
    """
    n = len(stops)
    poses = [(float(start_xy[0]), float(start_xy[1]))] + [
        (float(s.pose[0]), float(s.pose[1])) for s in stops
    ]
    time_matrix = np.zeros((n + 1, n + 1), dtype=np.float64)
    for i in range(n + 1):
        for j in range(n + 1):
            if i == j:
                continue
            time_matrix[i, j] = math.hypot(
                poses[i][0] - poses[j][0], poses[i][1] - poses[j][1]
            )
    return time_matrix


def _brute_force_path(time_matrix: np.ndarray, n: int) -> list[int]:
    """Enumerate every permutation of stop indices ``[1, n+1)`` and pick
    the one with minimum total cost starting at 0. Open path (no
    return-to-start term). O(n! * n); fine for ``n <= 11``.
    """
    best_cost = math.inf
    best_perm: tuple[int, ...] | None = None
    indices = tuple(range(1, n + 1))
    for perm in itertools.permutations(indices):
        cost = float(time_matrix[0, perm[0]])
        for a, b in zip(perm, perm[1:]):
            cost += float(time_matrix[a, b])
            if cost >= best_cost:
                break
        else:
            if cost < best_cost:
                best_cost = cost
                best_perm = perm
    if best_perm is None:
        return list(range(1, n + 1))
    return list(best_perm)


def _held_karp_path(time_matrix: np.ndarray, n: int) -> list[int]:
    """Held-Karp DP over subset bitmasks. ``dp[mask][i]`` = minimum cost
    to start at the fixed start (index 0), visit every stop in ``mask``,
    and end at ``i`` (where ``i`` is encoded as the bit position in
    ``mask``). Open path (no return). O(2^n * n^2); fine for n <= 20.
    """
    INF = math.inf
    full_mask = (1 << n) - 1
    dp = np.full((1 << n, n), INF, dtype=np.float64)
    parent = np.full((1 << n, n), -1, dtype=np.int32)
    for i in range(n):
        dp[1 << i, i] = float(time_matrix[0, i + 1])
    for mask in range(1, 1 << n):
        for i in range(n):
            if not (mask & (1 << i)):
                continue
            cost_i = dp[mask, i]
            if cost_i == INF:
                continue
            for j in range(n):
                if mask & (1 << j):
                    continue
                new_mask = mask | (1 << j)
                cand = cost_i + float(time_matrix[i + 1, j + 1])
                if cand < dp[new_mask, j]:
                    dp[new_mask, j] = cand
                    parent[new_mask, j] = i
    last_i = int(np.argmin(dp[full_mask]))
    if dp[full_mask, last_i] == INF:
        return list(range(1, n + 1))
    path_rev: list[int] = []
    mask = full_mask
    cur = last_i
    while cur >= 0:
        path_rev.append(cur + 1)
        prev = int(parent[mask, cur])
        mask ^= 1 << cur
        cur = prev
    path_rev.reverse()
    return path_rev


def _two_opt_path(time_matrix: np.ndarray, n: int, *, max_iters: int) -> list[int]:
    """Nearest-neighbour seed followed by deterministic 2-opt.

    Falls back to natural order when the time matrix is fully zero
    (Euclidean degenerate case). Accepts an improving swap only when
    it strictly reduces the total path length; ties break on the
    lower swap-start index for determinism.
    """
    visited = [False] * n
    path: list[int] = []
    cur = 0  # start node
    for _ in range(n):
        best_j = -1
        best_cost = math.inf
        for j in range(n):
            if visited[j]:
                continue
            cost = float(time_matrix[cur, j + 1])
            if cost < best_cost:
                best_cost = cost
                best_j = j
        if best_j < 0:
            for j in range(n):
                if not visited[j]:
                    best_j = j
                    break
        visited[best_j] = True
        path.append(best_j + 1)
        cur = best_j + 1

    def _tour_length(p: list[int]) -> float:
        total = float(time_matrix[0, p[0]])
        for a, b in zip(p, p[1:]):
            total += float(time_matrix[a, b])
        return total

    cur_len = _tour_length(path)
    iters = 0
    improved = True
    while improved and iters < max_iters:
        improved = False
        iters += 1
        for i in range(n - 1):
            for k in range(i + 1, n):
                new_path = path[:i] + list(reversed(path[i : k + 1])) + path[k + 1 :]
                new_len = _tour_length(new_path)
                if new_len + 1e-9 < cur_len:
                    path = new_path
                    cur_len = new_len
                    improved = True
                    break
            if improved:
                break
    return path


def shortest_hamiltonian_path(
    stops: list[TourStop],
    *,
    start_xy: tuple[float, float],
) -> list[TourStop]:
    """Order ``stops`` so the open path from ``start_xy`` to the last
    stop has minimum total straight-line distance. Every stop is
    visited.

    Algorithm thresholds:
      - ``len(stops) <= 11``: enumerate every permutation (exact).
      - ``11 < len(stops) <= 20``: Held-Karp DP (exact).
      - ``len(stops) > 20``: nearest-neighbour seed + deterministic
        2-opt (heuristic).
    """
    if not stops:
        return []
    n = len(stops)
    time_matrix = _build_time_matrix(stops=stops, start_xy=start_xy)

    if n <= _HAMILTON_BRUTE_FORCE_CEILING:
        order = _brute_force_path(time_matrix, n)
    elif n <= _HAMILTON_DP_CEILING:
        order = _held_karp_path(time_matrix, n)
    else:
        log.warning(
            "tour: %d stops exceeds Held-Karp ceiling; 2-opt fallback",
            n,
        )
        order = _two_opt_path(time_matrix, n, max_iters=4 * n)

    return [stops[idx - 1] for idx in order]


def _validate_cell_size(
    cfg_cell_size_m: float,
    bounds: tuple[float, float, float, float],
    height_map: np.ndarray | None,
    *,
    tolerance: float = 1e-3,
) -> None:
    """Raise if ``cfg.cell_size_m`` disagrees with the value implied by
    ``bounds`` and the height map's shape.

    A wrong cell size silently scales every world coordinate, which
    points the pose resolver at the wrong cell on the grid. Catching
    the mismatch at the synthesizer entry forces the caller to thread
    the tile's actual cell size through (instead of relying on the
    config dataclass default). Skips the check when ``height_map`` is
    not supplied (offline callers that don't have a raster).
    """
    if height_map is None:
        return
    if cfg_cell_size_m <= 0.0:
        raise ValueError(
            f"TourSynthesizerConfig.cell_size_m must be positive, got "
            f"{cfg_cell_size_m!r}"
        )
    H, W = int(height_map.shape[0]), int(height_map.shape[1])
    x_min, y_min, x_max, y_max = (float(v) for v in bounds)
    implied_x = (x_max - x_min) / max(W, 1)
    implied_y = (y_max - y_min) / max(H, 1)
    if (
        abs(implied_x - float(cfg_cell_size_m)) > tolerance
        or abs(implied_y - float(cfg_cell_size_m)) > tolerance
    ):
        raise ValueError(
            "TourSynthesizerConfig.cell_size_m disagrees with the tile "
            f"geometry: cfg={cfg_cell_size_m:.4f} m vs bounds-implied "
            f"x={implied_x:.4f} y={implied_y:.4f} (bounds={bounds!r}, "
            f"height_map.shape={height_map.shape!r}). Thread the meta "
            f"cell_size_m through the synthesizer caller."
        )


def synthesize_tour(
    *,
    plans: list[ReasonerPlan],
    runtime_graph: Any,
    start_xy: tuple[float, float],
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    cfg: TourSynthesizerConfig,
    operator_text: str = "",
    intel_text: str = "",
    utility_text: str = "",
    turn: int = 0,
    # ``height_map`` + ``sensor_config`` drive the voxel-grid pose
    # picker, the gimbal-anchor attach, and the cell-size validation.
    height_map: np.ndarray | None = None,
    sensor_config: dict | str | None = None,
    pose_cache: PoseCache | None = None,
    observation_backend: str,
    start_altitude_m: float | None = None,
    ortho_ground_z_m: float | None = None,
) -> list[TourStop]:
    """Two-stage tour build: dedup then exhaustive shortest path.

    Stage 1 (dedup): :func:`dedup_and_aggregate` collapses the
    per-reasoner observation flood onto unique
    ``(target_fid, target_pose, view_intent, view_face, view_from_fid)``
    tuples. Broken reasoners (no observations or no grounded leaf
    referent) contribute no stops.

    Stage 2 (path): :func:`shortest_hamiltonian_path` orders the
    deduplicated stops by minimising total straight-line distance.
    Every stop is visited; the algorithm choice depends on stop count
    (brute-force for ``n <= 11``, Held-Karp DP for ``n <= 20``,
    deterministic 2-opt above 20).

    Returns ``[]`` only when no plan emits a pose-resolvable
    observation.
    """
    del operator_text, intel_text, utility_text, turn
    _validate_cell_size(cell_size_m, bounds, height_map)
    ctx = _ResolverContext(
        runtime_graph=runtime_graph,
        bounds=bounds,
        cell_size_m=cell_size_m,
        height_map=height_map,
        sensor_config=sensor_config,
        observation_backend=observation_backend,
        start_altitude_m=start_altitude_m,
        ortho_ground_z_m=ortho_ground_z_m,
    )
    if cfg.viewpoint_collective:
        aggregate = dedup_and_aggregate_collective(plans, ctx, cfg, start_xy=start_xy)
    else:
        aggregate = dedup_and_aggregate(plans, ctx, cfg, pose_cache=pose_cache)
    if not aggregate:
        broken = sum(1 for p in plans if is_reasoner_plan_broken(p))
        total = len(plans)
        log.warning(
            "synthesize_tour produced empty tour: "
            "%d/%d reasoners broken; %d alive emitted no pose-resolvable observation",
            broken,
            total,
            total - broken,
        )
        return []
    ordered = shortest_hamiltonian_path(aggregate, start_xy=start_xy)
    # Renumber stop_ids in final walk order so dashboard / runtime see
    # the executable sequence directly.
    for idx, stop in enumerate(ordered):
        stop.stop_id = f"stop_{idx:03d}"
    return ordered


def synthesize_extension(
    *,
    existing_tour: list[TourStop],
    viewpoints_to_add: list[dict],
    runtime_graph: Any,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    cfg: TourSynthesizerConfig,
    height_map: np.ndarray | None = None,
    sensor_config: dict | str | None = None,
    observation_backend: str,
    start_altitude_m: float | None = None,
    ortho_ground_z_m: float | None = None,
) -> list[TourStop]:
    """Append free-form viewpoints to a fully-walked tour.

    The judge emits free-form ``(target_fid, view_intent,
    view_face)`` tuples when it wants the drone to gather more evidence
    before committing. This function projects each tuple through the
    same :func:`_resolve_observation_pose` resolver Stage 2 uses, dedups
    against the tour's existing stops on the
    ``(target_fid, view_intent, view_face, view_from_fid)`` key, and
    appends new stops in judge-emit order (no re-routing of the
    walked prefix).

    Returns ``existing_tour + new_stops``. When every requested
    viewpoint dedups against an existing stop or cannot be resolved,
    the return value is ``existing_tour`` unchanged.

    ``viewpoints_to_add`` entries are dicts with at least
    ``target_fid``; ``view_intent`` defaults to ``"any"`` and
    ``view_face`` to ``"any"`` when absent.
    """
    if not viewpoints_to_add:
        return list(existing_tour)

    ctx = _ResolverContext(
        runtime_graph=runtime_graph,
        bounds=bounds,
        cell_size_m=cell_size_m,
        height_map=height_map,
        sensor_config=sensor_config,
        observation_backend=observation_backend,
        start_altitude_m=start_altitude_m,
        ortho_ground_z_m=ortho_ground_z_m,
    )

    existing_keys: set[tuple] = set()
    for stop in existing_tour:
        for obs in stop.observations:
            existing_keys.add(
                (
                    obs.target_fid,
                    obs.view_intent,
                    obs.view_face,
                    obs.view_from_fid,
                )
            )

    new_stops: list[TourStop] = []
    next_idx = len(existing_tour)
    seen_in_extension: set[tuple] = set()
    for vp in viewpoints_to_add:
        if not isinstance(vp, dict):
            continue
        target_fid = vp.get("target_fid")
        if not isinstance(target_fid, str) or not target_fid.strip():
            continue
        target_fid = target_fid.strip()
        view_intent = str(vp.get("view_intent") or "any")
        if view_intent not in ("top_down", "side", "any"):
            view_intent = "any"
        view_face = str(vp.get("view_face") or "any")
        if view_face not in ("north", "south", "east", "west", "principal", "any"):
            view_face = "any"
        view_from_fid_raw = vp.get("view_from_fid")
        view_from_fid = (
            view_from_fid_raw.strip()
            if isinstance(view_from_fid_raw, str) and view_from_fid_raw.strip()
            else None
        )
        key = (target_fid, view_intent, view_face, view_from_fid)
        if key in existing_keys or key in seen_in_extension:
            continue
        obs = Observation(
            target_fid=target_fid,
            target_pose=None,
            question_ids=[],
            priority=0.5,
            view_intent=cast(ViewIntent, view_intent),
            view_face=cast(ViewFace, view_face),
            view_from_fid=view_from_fid,
            intel_target=str(vp.get("rationale") or "judge_extension"),
        )
        pose = _resolve_observation_pose(obs, ctx, cfg)
        if pose is None:
            continue
        seen_in_extension.add(key)
        stop = TourStop(
            stop_id=f"stop_{next_idx:03d}",
            pose=pose,
            observe_radius_m=cfg.fov_m / 2.0,
            observations=[obs],
            contributing_reasoners=[],
            leaves=[],
        )
        new_stops.append(stop)
        next_idx += 1

    if not new_stops:
        return list(existing_tour)

    return list(existing_tour) + new_stops


def _observation_to_dict(obs: Observation) -> dict:
    return {
        "target_fid": obs.target_fid,
        "target_pose": (
            [float(obs.target_pose[0]), float(obs.target_pose[1])]
            if obs.target_pose is not None
            else None
        ),
        "question_ids": [str(qid) for qid in obs.question_ids if isinstance(qid, str)],
        "priority": float(obs.priority),
        "view_intent": obs.view_intent,
        "view_face": obs.view_face,
        "view_from_fid": obs.view_from_fid,
        "intel_target": obs.intel_target,
    }


def _dict_to_observation(payload: dict) -> Observation:
    tp = payload.get("target_pose")
    target_pose: tuple[float, float] | None = None
    if isinstance(tp, (list, tuple)) and len(tp) == 2:
        try:
            target_pose = (float(tp[0]), float(tp[1]))
        except (TypeError, ValueError):
            target_pose = None
    raw_ids = payload.get("question_ids") or []
    question_ids: list[str] = []
    if isinstance(raw_ids, list):
        seen: set[str] = set()
        for qid in raw_ids:
            if not isinstance(qid, str):
                continue
            qid = qid.strip()
            if not qid or qid in seen:
                continue
            seen.add(qid)
            question_ids.append(qid)
    return Observation(
        target_fid=payload.get("target_fid"),
        target_pose=target_pose,
        question_ids=question_ids,
        priority=float(payload.get("priority") or 0.0),
        view_intent=cast(ViewIntent, str(payload.get("view_intent", "any"))),
        view_face=cast(ViewFace, str(payload.get("view_face", "any"))),
        view_from_fid=payload.get("view_from_fid"),
        intel_target=str(payload.get("intel_target", "")),
    )


def _stop_to_dict(stop: TourStop) -> dict:
    x, y, alt_m, heading = stop.pose
    out: dict = {
        "stop_id": stop.stop_id,
        "pose": {
            "x": float(x),
            "y": float(y),
            "alt_m": float(alt_m),
            "heading_deg": float(heading),
        },
        "observe_radius_m": float(stop.observe_radius_m),
        "observations": [_observation_to_dict(o) for o in stop.observations],
        "contributing_reasoners": list(stop.contributing_reasoners),
        "leaves": [dict(leaf) for leaf in stop.leaves],
    }
    if stop.pose_picker_diag is not None:
        out["pose_picker_diag"] = dict(stop.pose_picker_diag)
    return out


def _dict_to_stop(payload: dict) -> TourStop:
    pose = payload["pose"]
    leaves_payload = payload.get("leaves") or []
    leaves: list[dict] = [
        dict(leaf) for leaf in leaves_payload if isinstance(leaf, dict)
    ]
    diag_payload = payload.get("pose_picker_diag")
    return TourStop(
        stop_id=str(payload["stop_id"]),
        pose=(
            float(pose["x"]),
            float(pose["y"]),
            float(pose["alt_m"]),
            float(pose["heading_deg"]),
        ),
        observe_radius_m=float(payload.get("observe_radius_m", 15.0)),
        observations=[
            _dict_to_observation(o) for o in payload.get("observations") or []
        ],
        contributing_reasoners=list(payload.get("contributing_reasoners") or []),
        leaves=leaves,
        pose_picker_diag=dict(diag_payload) if isinstance(diag_payload, dict) else None,
    )


def _pose_to_dict(pose: tuple[float, float, float, float]) -> dict:
    return {
        "x": float(pose[0]),
        "y": float(pose[1]),
        "alt_m": float(pose[2]),
        "heading_deg": float(pose[3]),
    }


def reasoner_plan_to_dict(
    plan: ReasonerPlan,
    target_noun: str | None = None,
    *,
    observation_backend: str,
    runtime_graph: Any | None = None,
    bounds: tuple[float, float, float, float] | None = None,
    cell_size_m: float | None = None,
    cfg: TourSynthesizerConfig | None = None,
    height_map: np.ndarray | None = None,
    sensor_config: dict | str | None = None,
) -> dict:
    """Serialise a ReasonerPlan (observations + resolved poses).

    ``target_noun`` is threaded in by the caller so the dashboard can
    label each per-reasoner tile; the ``ReasonerPlan`` dataclass
    does not carry it, but the Stage 1 plan does.

    Each per-reasoner observation is paired with the lattice-snapped
    pose the resolver picks for it (the same pose the synthesizer
    bakes onto the observation's tour stop). When the resolver cannot
    place an observation (no matching node and no ``target_pose``),
    ``resolved_pose`` is ``None`` and the observation is still listed
    so the dashboard can show what the reasoner proposed.
    """
    ctx: _ResolverContext | None = None
    if (
        cfg is not None
        and runtime_graph is not None
        and bounds is not None
        and cell_size_m is not None
    ):
        ctx = _ResolverContext(
            runtime_graph=runtime_graph,
            bounds=bounds,
            cell_size_m=cell_size_m,
            height_map=height_map,
            sensor_config=sensor_config,
            observation_backend=observation_backend,
        )
    observations_out: list[dict] = []
    for obs in plan.observations:
        resolved_pose: tuple[float, float, float, float] | None = None
        if ctx is not None and cfg is not None:
            resolved_pose = _resolve_observation_pose(obs, ctx, cfg)
        observations_out.append(
            {
                "observation": _observation_to_dict(obs),
                "resolved_pose": (
                    _pose_to_dict(resolved_pose) if resolved_pose is not None else None
                ),
            }
        )
    return {
        "h_index": int(plan.h_index),
        "target_noun": target_noun,
        "intel_text": plan.intel_text,
        "observations": observations_out,
        "questions": [dict(n) for n in plan.questions if isinstance(n, dict)],
    }


def write_tour_json(stops: list[TourStop], path: Path, header: dict) -> None:
    """Atomically write the per-turn tour artefact.

    ``header`` carries the schema-level metadata (turn, operator_text,
    intel_text, utility_text, spatial_scope, altitude_m, ordering_policy,
    fallback_mode). The function fills in ``schema_version`` and
    ``synthesizer_version`` for the caller.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": TOUR_SCHEMA_VERSION,
        "synthesizer_version": TOUR_SYNTHESIZER_VERSION,
        **header,
        "stops": [_stop_to_dict(s) for s in stops],
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    tmp.replace(path)


def read_tour_json(path: Path) -> tuple[list[TourStop], dict]:
    """Read a tour.json back into (stops, header).

    The returned header excludes the ``stops`` array but preserves every
    other top-level field, including ``schema_version`` and
    ``synthesizer_version``.
    """
    payload = json.loads(path.read_text())
    stops = [_dict_to_stop(s) for s in payload.get("stops") or []]
    header = {k: v for k, v in payload.items() if k != "stops"}
    return stops, header


__all__ = [
    "TOUR_SCHEMA_VERSION",
    "TOUR_SYNTHESIZER_VERSION",
    "ReasonerPlan",
    "Observation",
    "TourStop",
    "TourSynthesizerConfig",
    "dedup_and_aggregate",
    "dedup_and_aggregate_collective",
    "reasoner_plan_to_dict",
    "read_tour_json",
    "shortest_hamiltonian_path",
    "synthesize_tour",
    "write_tour_json",
]
