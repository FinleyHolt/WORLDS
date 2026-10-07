"""Episode setup: Algorithm 1's inputs, and the engine that runs on them.

For one CityNav episode, before the pre-flight compile:

- G, the Structured World State (§III-B): the block's baked prior graph
  (:func:`load_block_graph`), placed by its ``TileFrame`` (:func:`tile_frame`);
- ξ: upstream's start pose, the split row's ``trajectory[0]``, its z held
  to the flight envelope (:func:`start_altitude`);
- the perception client (§III-B, "Updates from perception"),
  :func:`make_perception`;
- the search loop over G (:func:`start_engine`) and the compiler the
  Reasoners run in (:func:`build_compiler`).

q is the split row's description; κ's movement contract and B are the
replay's (:mod:`benchmarks.citynav.run.replay`); L and M reach the compiler
through the config's env knobs.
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
from worlds.perception.sam.detect_client import SamDetectClient
from worlds.perception.sensor_spec import resolve_sensor
from worlds.search import SearchLoop, SearchLoopConfig, SearchSnapshot, WorldsCompiler
from worlds.search.reasoning.errors import BlockAssetError
from worlds.sws.graph import attach_mask_cache, load_graph
from worlds.sws.graph.mask_cache import load_mask_cache
from worlds.sws.graph.model import ObjectGraph

log = logging.getLogger(__name__)


@dataclass
class EpisodeState:
    """Episode-level harness state: pose, visit history and the graph. The
    method's own state lives on the ``SearchLoop``; ``belief_snapshot``
    mirrors its frozen ``SearchSnapshot`` for scoring."""

    pose_xy: tuple[float, float]
    altitude_m: float
    graph: ObjectGraph  # frozen prior graph (prebaked OSM)
    visited_xy: list[tuple[float, float]] = field(default_factory=list)
    # Degrees clockwise from north (+y): north-up (0) through the compile and
    # the sweep; the replay starts it at the episode's start heading.
    heading_deg: float = 0.0
    belief_snapshot: SearchSnapshot | None = None

    def record_visit(self) -> None:
        self.visited_xy.append(self.pose_xy)



def load_block_graph(map_name: str) -> tuple[BlockAssets, ObjectGraph]:
    """The block's baked assets and its SWS graph G, with the mask cache
    a runtime upsert extends attached. A block file that is missing or cut
    short raises ``BlockAssetError`` (infra)."""
    graph_stem = tile_stem(map_name)
    log.info("tile_stem=%s map_name=%s", graph_stem, map_name)
    try:
        assets = load_block_assets(map_name)
        graph = load_graph(graph_stem)
        # The mask cache gives runtime upserts the bake's edge semantics. The
        # bake's ``_mask_cache.npz`` sidecar first; one that no longer
        # matches the graph is rebuilt from the features.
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
    """The episode's start altitude (upstream's ``trajectory[0]`` z, held by
    :func:`clamp_altitude`) and the block's ground datum, in metres. Every
    method the seam runs starts here; the view square's side is
    ``2 * (alt - ground)``.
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
    log.info(
        "  ortho sensor: model_input=%s px sensor=%s",
        cfg.rgb_upscale_px,
        cfg.sensor,
    )
    return start_alt_m, ground


def make_perception(cfg: RunConfig) -> SamDetectClient:
    """The SAM 3.1 detect client (``cfg.sam`` verbatim), its classes the
    Reasoners' concept union, which the compile pushes into its
    ``ReasonerUnionConceptProvider``; before then a frame detects nothing."""
    return SamDetectClient(
        concept_provider=ReasonerUnionConceptProvider(),
        **cfg.sam,
    )


def sensor_description(cfg: RunConfig) -> str:
    """The config's sensor's description, a Reasoner prompt input."""
    return resolve_sensor(cfg.sensor).description


def build_compiler(cfg: RunConfig) -> WorldsCompiler | None:
    """The WorldsCompiler, ``None`` for a baseline. Its Reasoner prompts
    carry the sensor's description; requests go out under ``LLM_MODEL``,
    the wire id discovery installs."""
    if cfg.policy != "worlds":
        return None
    return WorldsCompiler(
        model=os.environ.get("LLM_MODEL"),
        sensor_description=sensor_description(cfg),
    )


@dataclass
class Engine:
    """The method's parts for one episode."""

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

    Detections accumulate in ``graph`` itself, told from the prior's nodes
    by ``provenance``. Each compile pushes its concept union into the
    segmenter; a bench episode's pre-flight then freezes it, while a
    flight's union grows with each compile (``grow_concepts``).
    """
    state = EpisodeState(
        pose_xy=(float(start_xy[0]), float(start_xy[1])),
        altitude_m=start_alt_m,
        graph=graph,
    )
    state.record_visit()

    perception = make_perception(cfg)
    concepts = perception.concept_provider

    def grow(union: list[str]) -> None:
        concepts.set_concepts([*concepts.concepts_for(), *union])

    frame = tile_frame(assets)
    search_loop = SearchLoop(
        SearchLoopConfig.from_env(),
        frame,
        tile_name=f"citynav::{assets.map_name}",
        base_features=assets.base_features,
        compiler=compiler,
        sam_concept_setter=grow if grow_concepts else concepts.set_concepts,
        ortho_ground_z_m=ground_z_m,
    )
    search_loop.start(graph=graph)

    return Engine(state=state, search_loop=search_loop, perception=perception,
                  tile_frame=frame)
