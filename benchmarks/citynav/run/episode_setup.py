"""Episode setup: Algorithm 1's inputs, and the engine that runs on them.

Algorithm 1 requires the instruction q, the graph G, the pose ξ, the
contract κ, the budget B and the launch/retain counts (L, M). This module
assembles them for one CityNav episode, before the pre-flight compile:

- G, the Structured World State (§III-B): the block's baked prior graph
  with the mask cache a runtime upsert extends (:func:`load_block_graph`),
  wrapped in the ``WorldState`` the search loop reads;
- ξ: upstream's start pose, the split row's ``trajectory[0]``, its z held
  to the flight envelope (:func:`start_altitude`), held on the harness's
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
from worlds.perception.sensor_spec import resolve_sensor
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
    # Degrees clockwise from north (+y). The method works north-up (0)
    # through the compile and the sweep; the replay starts it at the
    # episode's start heading and flies from there.
    heading_deg: float = 0.0
    # Mirror of ``SearchLoop.snapshot()`` written each step. Scoring
    # reads autonomy state through this field.
    belief_snapshot: SearchSnapshot | None = None

    def record_visit(self) -> None:
        self.visited_xy.append(self.pose_xy)



def load_block_graph(map_name: str) -> tuple[BlockAssets, ObjectGraph]:
    """The block's baked assets and its SWS graph G, with the mask cache
    a runtime upsert extends attached.

    A block file that is missing or cut short raises ``BlockAssetError``:
    the episode never got a fair run, and is re-queued as infra.
    """
    graph_stem = tile_stem(map_name)
    log.info("tile_stem=%s map_name=%s", graph_stem, map_name)
    try:
        assets = load_block_assets(map_name)
        # The bake ships every block's graph; a missing one fails loud
        # rather than rebuilding edges on a bench worker with no GPU.
        graph = load_graph(graph_stem)

        # Attach a mask cache so runtime upserts produce the same
        # contains/overlaps/adjacent/None edge semantics as the tile bake.
        # Seeded from the per-tile features.json so prebake masks use their
        # precise cell lists; detected nodes extend the stack row by row.
        #
        # The bake's ``_mask_cache.npz`` sidecar first: it skips the ~400 ms
        # rebuild when the prebake graph has not moved under it. A sidecar
        # that no longer matches warns and is rebuilt in-process.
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


def clamp_altitude(z: float, ground: float, cfg: RunConfig) -> float:
    """``z`` held to the flight envelope: at least a metre above ``ground``,
    at most ``cfg.altitude_cap_m``."""
    return min(max(float(z), float(ground) + 1.0), float(cfg.altitude_cap_m))


def start_altitude(cfg: RunConfig, episode: CityNavEpisode) -> tuple[float, float]:
    """The episode's start altitude and the block's ground datum.

    The altitude is upstream's start z, the split row's ``trajectory[0]``
    z, held to the flight envelope (:func:`clamp_altitude`). One function for every method
    the seam runs, so a baseline starts where the headline arm does. The
    ground datum sizes the view square from the scalar the crop uses
    (``side = 2 * (alt - ground)``).
    """
    from worlds.perception.ortho.ground_level import GROUND_LEVEL

    ground = float(GROUND_LEVEL.get(episode.map_name, 0.0))
    start_alt_m = clamp_altitude(episode.start_z, ground, cfg)
    log.info(
        "  ortho start altitude: %.2f m (row z=%.2f, ground=%.2f, cap=%.0f, episode=%s)",
        start_alt_m,
        float(episode.start_z),
        ground,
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
    return start_alt_m, ground


def make_perception(cfg: RunConfig) -> SamDetectClient:
    """Build the SAM 3.1 detect client for this run.

    ``cfg.sam`` is the YAML block verbatim, minus ``color_palette``, which
    names a module-global calibration rather than a per-client field: the
    segmenter's colour naming reads the active palette, so it is activated
    here for the process.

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


def sensor_description(cfg: RunConfig) -> str:
    """The config's sensor's description, which the Reasoner prompts are
    patched with: a prompt input, so the manifest's prompt hash covers it."""
    return resolve_sensor(cfg.sensor).description


def build_compiler(cfg: RunConfig) -> WorldsCompiler | None:
    """The WorldsCompiler, ``None`` for a baseline (which fills the seam
    itself). The sensor's description is patched into the Reasoner system
    prompts so ``sam_concepts`` stays constrained to surfaces the rig can
    observe; requests go out under ``LLM_MODEL``, the wire id discovery
    installs (a shell or ``.env`` value wins)."""
    if cfg.policy != "worlds":
        return None
    return WorldsCompiler(
        model=os.environ.get("LLM_MODEL"),
        sensor_description=sensor_description(cfg),
    )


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


def tile_frame(assets: BlockAssets) -> TileFrame:
    """The frame that places the block's grid in the world."""
    return TileFrame(
        x_min=float(assets.bounds.x_min),
        y_min=float(assets.bounds.y_min),
        cell_size_m=float(assets.cell_size_m),
        grid_shape=tuple(assets.grid_shape),
    )


def start_engine(
    *,
    cfg: RunConfig,
    start_xy: tuple[float, float],
    assets: BlockAssets,
    graph: ObjectGraph,
    compiler: WorldsCompiler | None,
    start_alt_m: float,
    ground_z_m: float,
    grow_concepts: bool = False,
) -> Engine:
    """The engine at the start pose, its search loop started on G.

    Runtime observations accumulate in the SAME graph as the prior's nodes;
    ``provenance`` is the only tag separating them. The search loop mutates
    ``graph`` in place through ``worlds.sws.graph.upsert_*``, and a consumer
    that filters by provenance gets the detected subset.

    Each compile pushes its concept union into the segmenter's concept
    provider. A bench episode's pre-flight then freezes it, so the
    catalogue cannot drift on a later compile turn (the freeze rationale is
    on ``ReasonerUnionConceptProvider``); a flight's union grows with each
    compile instead (``grow_concepts``), since a revised instruction can
    name an object the first did not.
    """
    state = EpisodeState(
        pose_xy=(float(start_xy[0]), float(start_xy[1])),
        altitude_m=start_alt_m,
        graph=graph,
    )
    state.record_visit()

    grid_h, grid_w = assets.grid_shape
    world_state = WorldState(
        grid_domain=GridDomain(
            height=grid_h, width=grid_w, cell_size_m=float(assets.cell_size_m)
        ),
    )

    perception = make_perception(cfg)
    concepts = perception.concept_provider

    def grow(union: list[str]) -> None:
        concepts.set_concepts([*concepts.concepts_for(), *union])

    search_loop = SearchLoop(
        SearchLoopConfig.from_env(),
        world_state,
        tile_origin_xy=(assets.bounds.x_min, assets.bounds.y_min),
        tile_name=f"citynav::{assets.map_name}",
        base_features=assets.base_features,
        compiler=compiler,
        sam_concept_setter=grow if grow_concepts else concepts.set_concepts,
        ortho_ground_z_m=ground_z_m,
    )
    search_loop.start(graph=graph)

    return Engine(state=state, search_loop=search_loop, perception=perception,
                  tile_frame=tile_frame(assets))
