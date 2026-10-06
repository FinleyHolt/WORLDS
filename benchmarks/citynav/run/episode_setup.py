"""Episode setup: Algorithm 1's inputs, and the engine that runs on them.

Algorithm 1 requires the instruction q, the graph G, the pose ξ, the
contract κ, the budget B and the launch/retain counts (L, M). This module
assembles them for one CityNav episode, before the pre-flight compile:

- G, the Structured World State (§III-B): the block's baked prior graph
  with the mask cache a runtime upsert extends (:func:`load_block_graph`),
  wrapped in the ``WorldState`` the search loop reads;
- ξ: the episode's start pose at an altitude drawn from CityNav's
  100-150 m band (:func:`sample_start_altitude`), held on the harness's
  :class:`EpisodeState` (the replay flies it from upstream's start
  heading, ``CityNavEpisode.start_heading_deg``);
- the perception client (§III-B, "Updates from perception": an
  open-vocabulary segmenter prompted with the Reasoners' concepts),
  :func:`make_perception`;
- the search loop (:func:`start_engine`) that holds the Reasoners, the
  Examiner and the Judge over G, and the compiler the Reasoners run in
  (:func:`build_compiler`, its prompts patched with the sensor's
  description).

q is the split row's description; κ's observation geometry is the tile
frame and the north-up ortho crop (:mod:`benchmarks.citynav.run.perceive`),
and its movement contract and B are the replay's
(:mod:`benchmarks.citynav.run.replay`); L and M reach the compiler through
the config's env knobs.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

from benchmarks.citynav.dataset import CityNavEpisode
from benchmarks.citynav.paths import tile_stem
from benchmarks.citynav.run.block import BLOCK_ASSET_FAULTS, BlockAssets, load_block_assets
from benchmarks.citynav.run.config import RunConfig
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.perception.geolocate import TileFrame
from worlds.perception.sam.detect_client import SamDetectClient, set_color_palette
from worlds.perception.sensor_spec import SensorSpec, resolve_sensor
from worlds.search import SearchLoop, SearchLoopConfig, SearchSnapshot, WorldsCompiler
from worlds.search.reasoning.errors import BlockAssetError
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph import attach_mask_cache, load_graph
from worlds.sws.graph.mask_cache import load_mask_cache
from worlds.sws.graph.model import ObjectGraph

log = logging.getLogger(__name__)


@dataclass
class EpisodeState:
    """Episode-level harness state: pose, visit history, bookkeeping, and a
    reference to the prior graph.

    The Reasoners, the Examiner's archive, the Judge's commit and the rest of
    the method's state live on the ``SearchLoop``; the runner mirrors a frozen
    ``SearchSnapshot`` onto ``belief_snapshot`` so the post-episode scoring
    can read the commit through one indirection.
    """

    pose_xy: tuple[float, float]
    altitude_m: float
    graph: ObjectGraph  # frozen prior graph (prebaked OSM)
    visited_xy: list[tuple[float, float]] = field(default_factory=list)
    step_idx: int = 0
    # Degrees clockwise from north (+y). The method works north-up (0)
    # through the compile and the sweep; the replay starts it at the
    # episode's start heading and flies from there.
    heading_deg: float = 0.0
    # Camera spec resolved from cfg.sensor at episode start; its
    # ``description`` is patched into the reasoner/scout system prompts.
    sensor_spec: SensorSpec | None = None
    # Mirror of ``SearchLoop.snapshot()`` written each step. Scoring
    # reads autonomy state through this field.
    belief_snapshot: SearchSnapshot | None = None

    def record_visit(self) -> None:
        self.visited_xy.append(self.pose_xy)



def load_block_graph(map_name: str, cfg: RunConfig) -> tuple[BlockAssets, ObjectGraph]:
    """The block's baked assets and its SWS graph G, with the mask cache
    a runtime upsert extends attached.

    A block file that is missing or cut short raises ``BlockAssetError``:
    the episode never got a fair run, and is re-queued as infra.
    """
    graph_stem = tile_stem(map_name)
    log.info("tile_stem=%s map_name=%s", graph_stem, map_name)
    try:
        assets = load_block_assets(map_name, cfg.cell_size_m)
        # The bake ships every block's graph; a missing one fails loud
        # rather than rebuilding edges on a bench worker with no GPU.
        graph = load_graph(graph_stem)

        # Attach a mask cache so runtime upserts produce the same
        # contains/overlaps/adjacent/None edge semantics as the tile bake.
        # Seeded from the per-tile features.json so prebake masks use their
        # precise cell lists; detected nodes extend the stack row by row.
        #
        # Resume path: try a co-located ``_mask_cache.npz`` sidecar first;
        # skips the ~400ms rebuild when the prebake graph hasn't moved under
        # it. Hash mismatch just warns and falls back to the in-process
        # rebuild.
        loaded_cache = None
        if cfg.perception_resume_mask_cache:
            loaded_cache = load_mask_cache(
                graph_stem,
                graph,
                expected_grid_shape=tuple(assets.grid_shape),
            )
        if loaded_cache is None:
            attach_mask_cache(graph, assets.grid_shape, features=assets.base_features)
    except BLOCK_ASSET_FAULTS as exc:
        raise BlockAssetError(f"{map_name}: {exc}") from exc
    return assets, graph


def sample_start_altitude(cfg: RunConfig, episode: CityNavEpisode) -> tuple[float, float]:
    """The episode's start altitude and the block's ground datum.

    One function for every method the seam runs, so a baseline flies the
    same seeded 100-150 m band the headline arm does; the manifest's
    comparability class stands on it.
    """
    # Start altitude: CityNav's 100-150 m band (Lee et al., arXiv
    # 2406.14240, §3.2), sampled per episode, deterministic (seeded by
    # episode_id) so a run is reproducible and parallel-safe. The block's
    # upstream ground datum is threaded to the viewpoint picker so it sizes
    # the view square from the same scalar the crop uses
    # (``side = 2 * (alt - ground)``) instead of any per-object height prior.
    import hashlib as _hashlib

    from worlds.perception.ortho.ground_level import (
        GROUND_LEVEL as _GROUND_LEVEL,
    )

    lo_m, hi_m = (
        float(cfg.start_altitude_band_m[0]),
        float(cfg.start_altitude_band_m[1]),
    )
    _seed = int(
        _hashlib.sha256(str(episode.episode_id).encode()).hexdigest()[:16], 16
    )
    _frac = _seed / float(0xFFFFFFFFFFFFFFFF)
    start_alt_m = lo_m + _frac * (hi_m - lo_m)
    _ground = float(_GROUND_LEVEL.get(episode.map_name, 0.0))
    ortho_ground_z_m = _ground
    start_alt_m = float(
        min(max(start_alt_m, _ground + 1.0), float(cfg.altitude_cap_m))
    )
    log.info(
        "  ortho start altitude: %.2f m (band [%.0f, %.0f], "
        "ground=%.2f, cap=%.0f, episode=%s)",
        start_alt_m,
        lo_m,
        hi_m,
        _ground,
        float(cfg.altitude_cap_m),
        episode.episode_id,
    )
    # The sensor the episode flew, in one line: a log with no sensor line
    # is a run whose frames nobody can reconstruct.
    log.info(
        "  ortho sensor: model_input=%s px sensor=%s",
        cfg.rgb_upscale_px,
        cfg.sensor,
    )
    return start_alt_m, ortho_ground_z_m


def make_perception(cfg: RunConfig) -> SamDetectClient:
    """Build the SAM 3.1 detect client for this run.

    ``cfg.sam`` is the YAML block verbatim, minus ``color_palette``, which
    names a module-global calibration rather than a per-client field: the
    detection path and the prior-percept enrichment path both read the
    active palette, so it is activated here for the process.

    The reasoners drive SAM 3.1's class set: the runner pushes the
    canonicalized concept union of every reasoner into the client's
    ``ReasonerUnionConceptProvider`` after the pre-flight compile. The
    provider returns an empty list before then, and ``detect``
    short-circuits on empty concepts, so a frame in that cold-start window
    produces no detections.
    """
    sam_kwargs = dict(cfg.sam)
    set_color_palette(sam_kwargs.pop("color_palette", None))
    return SamDetectClient(
        concept_provider=ReasonerUnionConceptProvider(),
        **sam_kwargs,
    )


def build_compiler(cfg: RunConfig) -> WorldsCompiler | None:
    """Construct the WorldsCompiler (sensor-patched system prompts).

    Extracted verbatim from the inline ctor so the persistent
    episode-server path builds an identical compiler. The active sensor
    description is patched into the Reasoner system prompts so
    ``sam_concepts`` stays constrained to surfaces the rig can observe.
    """
    if cfg.policy != "worlds":
        # A baseline fills the seam itself; there is no compiler to build.
        return None
    _sensor = resolve_sensor(cfg.sensor) if cfg.sensor else None
    _sensor_description = _sensor.description if _sensor is not None else ""
    # A shell/.env LLM_MODEL is the wire id sent to the endpoint and wins over
    # the yaml served-model-name, matching the setdefault (env-wins) contract
    # every other knob uses (see _export_yaml_env) and the .env.example docs.
    # The yaml llm_model is the fallback served-model-name for a keyless
    # self-hosted serve when LLM_MODEL is unset.
    model = os.environ.get("LLM_MODEL") or cfg.llm_model
    if model:
        return WorldsCompiler(
            model=model, sensor_description=_sensor_description
        )
    return WorldsCompiler(sensor_description=_sensor_description)


@dataclass
class Engine:
    """The method's parts for one episode: the harness state at the start
    pose, the search loop over G (the Reasoners, the Examiner, the Judge),
    the perception client, and the frame that places the block's grid in
    the world."""

    state: EpisodeState
    search_loop: SearchLoop
    perception: SamDetectClient
    tile_frame: TileFrame


def start_engine(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    assets: BlockAssets,
    graph: ObjectGraph,
    compiler: WorldsCompiler | None,
    start_alt_m: float,
    ground_z_m: float,
) -> Engine:
    """The engine at the episode's start pose, its search loop started on G.

    Runtime observations accumulate in the SAME graph as the prior's nodes;
    ``provenance`` is the only tag separating them. The search loop mutates
    ``graph`` in place through ``worlds.sws.graph.upsert_*``, and a consumer
    that filters by provenance gets the detected subset.
    """
    state = EpisodeState(
        pose_xy=episode.start_xy,
        altitude_m=start_alt_m,
        graph=graph,
    )
    state.record_visit()

    grid_h, grid_w = assets.grid_shape
    world_state = WorldState(
        grid_domain=GridDomain(
            height=grid_h, width=grid_w, cell_size_m=float(assets.cell_size_m)
        ),
        scene=assets.scene,
        object_graph=graph,
    )

    perception = make_perception(cfg)

    # The SAM concept setter pushes the post-compile concept union into the
    # segmenter's concept provider; the pre-flight freezes it once the
    # compile finishes, so the catalogue cannot drift on a later in-flight
    # compile turn (the freeze rationale is on ``ReasonerUnionConceptProvider``).
    search_loop = SearchLoop(
        SearchLoopConfig.from_env(),
        world_state,
        tile_origin_xy=(assets.bounds.x_min, assets.bounds.y_min),
        tile_name=f"citynav::{assets.map_name}",
        base_features=assets.base_features,
        compiler=compiler,
        sam_concept_setter=perception.concept_provider.set_concepts,
        ortho_ground_z_m=ground_z_m,
    )
    search_loop.start(prebake_graph=graph, runtime_graph=graph)

    tile_frame = TileFrame(
        x_min=float(assets.bounds.x_min),
        y_min=float(assets.bounds.y_min),
        cell_size_m=float(assets.cell_size_m),
        grid_shape=tuple(assets.grid_shape),
    )
    # Resolve the per-episode SensorSpec. Its ``description`` is patched
    # into the Reasoner system prompts by ``build_compiler``; the
    # ortho observation itself is the nadir orthographic crop
    # and does not use the intrinsics.
    sensor = resolve_sensor(cfg.sensor) if cfg.sensor else None
    state.sensor_spec = sensor
    search_loop.state.sensor_spec = sensor
    return Engine(state=state, search_loop=search_loop, perception=perception, tile_frame=tile_frame)
