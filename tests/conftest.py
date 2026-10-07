"""What the suite shares: the process environment, the run config, a CityNav
row, the stand-ins for a block and a tour, the served endpoint, and a search
loop flying against it.

Every fixture here replaces a construction that more than one test file built
for itself. A test asks for what it needs by name; nothing here is a test,
and no test module imports another.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.citynav.paths import REPO_ROOT

#: The control config every run config here is read from.
CONTROL_CONFIG = REPO_ROOT / "configs" / "citynav.yaml"

#: The shipped prior the tiny bake is baked from.
PRIOR_DIR = REPO_ROOT / "tiles" / "citynav_2m_osmv3"
#: The blocks the tiny bake holds: two of the shipped prior's smallest, each
#: about a second of CPU through the real baker.
TINY_BLOCKS = ("birmingham_block_11", "birmingham_block_13")


def run_tool(ctx, name: str, args: dict) -> str:
    """One Find or Inspect call as the reader's next, rendered as the model
    reads it (``tool_answer``, then ``render_tool_answer``)."""
    from worlds.search.llm.tools.dispatch import render_tool_answer, tool_answer

    ctx.dispatch_state["call"] += 1
    return render_tool_answer(ctx, name, args, tool_answer(ctx, name, args),
                              call_no=ctx.dispatch_state["call"])


@pytest.fixture(autouse=True)
def _the_environment_is_restored():
    """Whatever a test sets in ``os.environ`` is undone after it.

    The runner points ``SEARCH_COMPILE_WORKDIR`` at each attempt it flies and
    a config's load exports its keys with ``setdefault``, both straight into
    the process environment; without this, one test's episode would decide
    where the next test's calls are recorded, and the order the suite runs in
    would decide what it checks.
    """
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture(autouse=True)
def _the_segmenter_palette_is_restored(monkeypatch):
    """A flown episode selects the segmenter's colour palette for the process
    (``detect_client.set_color_palette``); each test starts on the palette
    the one before it started on."""
    from worlds.perception.sam import detect_client

    monkeypatch.setattr(detect_client, "_ACTIVE_PALETTE_NAME", detect_client._ACTIVE_PALETTE_NAME)


@pytest.fixture
def replay_cfg():
    """The control's run config, ``configs/citynav.yaml`` read through the
    runner's own loader (its env exports undone after the test), so a test
    flies the shipped flight model, budget and ring rather than a hand-built
    approximation of them."""
    from benchmarks.citynav.run.config import load_config

    return load_config(CONTROL_CONFIG)


@pytest.fixture
def citynav_row():
    """A CityNav split row, as ``scripts/fetch_upstream.sh`` delivers them:
    ``citynav_row(description, target=(x, y), start=(x, y))``."""

    def make(
        description: str = "the red car",
        *,
        target: tuple[float, float] = (0.0, 10.0),
        start: tuple[float, float] = (0.0, 0.0),
        area: str = "birmingham",
        block: str = "1",
        ann_id: int = 7,
    ) -> dict:
        return {
            "area": area, "block": block, "descriptions": [description], "ann_ids": [ann_id],
            "target_positions": [[float(target[0]), float(target[1]), 0.0]],
            # Upstream's start pose, [x, y, z, yaw, pitch]: yaw pi/2 faces north.
            "trajectory": [[float(start[0]), float(start[1]), 120.0, math.pi / 2, 0.0]],
        }

    return make


@pytest.fixture
def write_tour():
    """``write_tour(workdir, stops)``: the ``compile/turn_0000/tour.json`` the
    compiler would have written into an attempt directory, each stop
    ``(x, y)`` or ``(x, y, observations)``. Returns the workdir."""

    def write(workdir: Path, stops, *, alt_m: float = 120.0, **header) -> Path:
        turn = Path(workdir) / "compile" / "turn_0000"
        turn.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, stop in enumerate(stops):
            x, y, *rest = stop
            rows.append({"stop_id": f"stop_{i:03d}",
                         "pose": {"x": float(x), "y": float(y), "alt_m": alt_m, "heading_deg": 0.0},
                         "observations": list(rest[0]) if rest else []})
        (turn / "tour.json").write_text(json.dumps({**header, "stops": rows}))
        return Path(workdir)

    return write


def blank_observation(*_args, **_kwargs) -> SimpleNamespace:
    """An ortho crop that shows nothing: a black frame whose view square lies
    far off every block, so no map object is in view."""
    far = 1.0e6
    return SimpleNamespace(
        rgb=np.zeros((8, 8, 3), dtype=np.uint8),
        ortho_view_corners_xy=((far, far + 1), (far + 1, far + 1), (far + 1, far), (far, far)),
        tile=None,
    )


@pytest.fixture
def stub_block(monkeypatch):
    """The block-asset stub set: the runner loads a 200 m block centred on the
    origin (``birmingham_block_1``, 100 x 100 cells of 2 m) holding ``nodes``,
    crops a blank frame (``blank_observation``), and segments nothing, unless
    told otherwise.

    ``stub_block(nodes=(), perception=None, crop=True)`` installs it and
    returns the ``BlockAssets``. ``perception`` replaces the segmenter;
    ``crop=False`` leaves the real ortho crop in place.
    """
    from benchmarks.citynav.run import episode_setup, perceive
    from benchmarks.citynav.run.block import BlockAssets, WorldBounds
    from worlds.perception.concepts import ReasonerUnionConceptProvider
    from worlds.sws.graph.model import ObjectGraph

    def install(*, nodes=(), perception=None, crop: bool = True, **perception_attrs):
        assets = BlockAssets(
            map_name="birmingham_block_1",
            bounds=WorldBounds(x_min=-100.0, y_min=-100.0, x_max=100.0, y_max=100.0),
            cell_size_m=2.0, grid_shape=(100, 100), base_features={},
        )
        graph_nodes = {n.id: n for n in nodes}
        monkeypatch.setattr(episode_setup, "load_block_assets", lambda map_name: assets)
        monkeypatch.setattr(episode_setup, "load_graph", lambda stem: ObjectGraph(
            nodes=dict(graph_nodes), edges={}, cell_size_m=2.0))
        monkeypatch.setattr(episode_setup, "attach_mask_cache", lambda *a, **k: None)
        if crop:
            monkeypatch.setattr(perceive, "crop_observation", blank_observation)
        if perception is None:
            perception = SimpleNamespace(
                concept_provider=ReasonerUnionConceptProvider(),
                detect=lambda obs: [],
                **{"sahi_tiles_failed": 0, **perception_attrs},
            )
        monkeypatch.setattr(episode_setup, "make_perception", lambda cfg: perception)
        return assets

    return install


@pytest.fixture
def finish_in_order():
    """``finish_in_order(order)`` returns ``finish_in(i)``, for a race's
    workers to call first thing: worker ``i`` returns from it once the worker
    before it in ``order`` has ended, its thread joined. The race then stamps
    their finishes in ``order`` whatever the scheduler does, with no sleep
    spacing them apart."""

    def make(order: list[int]):
        threads: dict[int, threading.Thread] = {}
        started = {i: threading.Event() for i in order}

        def finish_in(i: int) -> None:
            threads[i] = threading.current_thread()
            started[i].set()
            k = order.index(i)
            if k:
                before = order[k - 1]
                assert started[before].wait(5.0)
                threads[before].join(5.0)
                assert not threads[before].is_alive()

        return finish_in

    return make


_ABSENT = object()


def write_sha256sums(rgbd: Path) -> None:
    """``SHA256SUMS`` over the rasters in ``rgbd``, as ``scripts/bake_data.sh``
    step 1 writes it (``sha256sum *.png *.tif``)."""
    import hashlib

    rasters = sorted(f for f in rgbd.iterdir() if f.suffix in (".png", ".tif"))
    (rgbd / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in rasters))


def _write_ortho(rgbd: Path, block: str, bounds: tuple[float, float, float, float]) -> None:
    """``<block>.png`` + ``<block>.tif`` at 0.1 m/px over ``bounds``, as
    ``scripts/bake_data.sh`` step 1 lays them out: a grey ground, a darker
    square in the middle (something a frame can show), and a flat height."""
    import rasterio
    from PIL import Image
    from rasterio.transform import Affine

    x0, y0, x1, y1 = bounds
    w, h = int(round((x1 - x0) * 10)), int(round((y1 - y0) * 10))
    rgb = np.full((h, w, 3), 120, np.uint8)
    rgb[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (180, 40, 40)
    Image.fromarray(rgb).save(rgbd / f"{block}.png")
    with rasterio.open(
        rgbd / f"{block}.tif", "w", driver="GTiff", height=h, width=w, count=1, dtype="float32",
        transform=Affine(0.1, 0.0, x0, 0.0, -0.1, y1),
    ) as dst:
        dst.write(np.full((1, h, w), 12.0, np.float32))


@pytest.fixture(scope="session")
def tiny_bake(tmp_path_factory):
    """A bake of ``TINY_BLOCKS`` from the shipped prior through the repo's own
    bake entry point (``python -m benchmarks.citynav.bake_osm_tiles``, its CPU
    path), and a synthetic ortho raster set beside it: a ``<map>.png`` +
    GeoTIFF over each baked block's extent and over the two blocks the
    view-square pins in ``tests/perception/test_ortho_observation_geometry.py``
    crop, and
    their ``SHA256SUMS``.

    Returns ``tiles`` (the bake), ``rgbd`` (the rasters) and ``blocks``. The
    directories are the session's; a test that changes a file copies first.
    """
    from benchmarks.citynav import bake_osm_tiles

    root = tmp_path_factory.mktemp("tiny_bake")
    tiles, rgbd = root / "citynav_2m_osmv3_v1", root / "rgbd_upstream"
    rgbd.mkdir()
    # The CPU path, whatever the host has: an absent cupy is the numpy matmul.
    # Only the one key is swapped, so every module the bake imports stays.
    hidden = sys.modules.get("cupy", _ABSENT)
    sys.modules["cupy"] = None
    try:
        for block in TINY_BLOCKS:
            assert bake_osm_tiles.main(
                ["--src", str(PRIOR_DIR), "--out", str(tiles), "--filter", block]
            ) == 0
    finally:
        if hidden is _ABSENT:
            del sys.modules["cupy"]
        else:
            sys.modules["cupy"] = hidden
    for block in TINY_BLOCKS:
        b = json.loads((tiles / f"{block}_meta.json").read_text())["bounds"]
        _write_ortho(rgbd, block, (b["x_min"], b["y_min"], b["x_max"], b["y_max"]))
    _write_ortho(rgbd, "birmingham_block_1", (150.0, 550.0, 260.0, 650.0))
    _write_ortho(rgbd, "cambridge_block_4", (200.0, 1650.0, 300.0, 1750.0))
    write_sha256sums(rgbd)
    return SimpleNamespace(tiles=tiles, rgbd=rgbd, blocks=TINY_BLOCKS)


@pytest.fixture
def on_tiny_bake(tiny_bake, monkeypatch):
    """The runner reads the tiny bake and its rasters: ``SEARCH_CITYNAV_TILES``
    and ``SEARCH_CITYNAV_RGBD_DIR`` point at them for this test."""
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tiny_bake.tiles))
    monkeypatch.setenv("SEARCH_CITYNAV_RGBD_DIR", str(tiny_bake.rgbd))
    return tiny_bake


# ---------------------------------------------------------------------------
# The served endpoint, and a search loop flying against it
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def tiny_tokenizer(tmp_path_factory) -> Path:
    """A local word-level tokenizer with a chat template
    (``tests.wire.write_tiny_tokenizer``), loadable with no download."""
    from tests.wire import write_tiny_tokenizer

    directory = tmp_path_factory.mktemp("tokenizer")
    write_tiny_tokenizer(directory)
    return directory


@pytest.fixture
def served(tiny_tokenizer, monkeypatch):
    """``served(base_url="", window=262_144)``: the endpoint spec a run
    installs at startup, installed through ``endpoint_spec.install_spec``
    for the loopback serve's model, its ``window`` and its OpenAI root
    (``/v1`` appended as discovery appends it), the tokenizer the local
    one, loaded as discovery loads it. Every prompt
    sizer (the Judge's bound to the window, the compactor) then runs as it
    runs against the paper's serve; nothing is stubbed. ``served(None)`` is a
    process no discovery ran in. The process holds one spec, so the installed
    one is cleared first and restored after the test; this fixture is the
    suite's one hand on it."""
    from tests.wire import MAX_MODEL_LEN, MODEL_ID
    from worlds.llm import endpoint_spec

    def install(base_url: str | None = "", *, window: int = MAX_MODEL_LEN):
        monkeypatch.setenv("SEARCH_COMPACT_TOKENIZER_NAME", str(tiny_tokenizer))
        monkeypatch.setattr(endpoint_spec, "_SPEC", None)
        if base_url is None:
            return None
        url = base_url.rstrip("/")
        url = f"{url}/v1" if url and not url.endswith("/v1") else url
        name, sha = endpoint_spec._require_tokenizer(MODEL_ID)
        return endpoint_spec.install_spec(endpoint_spec.EndpointSpec(
            base_url=url, model_id=MODEL_ID, max_model_len=window,
            tokenizer_name=name, tokenizer_sha256=sha))

    return install


@pytest.fixture
def served_spec(served):
    """The spec installed for a 262,144-token window (:func:`served`)."""
    return served()


@pytest.fixture
def chat_serve(served_spec, monkeypatch):
    """A scripted chat serve on loopback (``tests.wire.ScriptedServe``), with
    the spec installed and the arm's reasoning effort set as a config load
    exports it. Closed after the test."""
    from tests.wire import ScriptedServe

    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.9")
    serve = ScriptedServe()
    yield serve
    serve.close()


@pytest.fixture
def engine(tmp_path, chat_serve):
    """``engine(nodes, reasoners=[...], instruction=..., cfg=..., features=...)``:
    a started ``SearchLoop`` over a block whose graph holds ``nodes`` (or is
    baked from ``features`` by the bake's own builder, written and read back
    as a run loads it), with a mask cache as
    the runner attaches one, calling ``chat_serve`` for every Examiner,
    Reasoner and Judge call. ``reasoners`` (``tests.wire.reasoner_record``)
    are armed from a compile on disk through ``restore_from_workdir``;
    ``compiler`` replaces the endpoint stand-in with one that compiles.

    ``engine.serve`` is the serve; ``engine.tile`` the last block's
    ``TileFrame`` (``tests.wire.perceive_stop`` folds a frame onto it);
    ``engine.workdir`` an attempt directory for the records."""
    from tests.wire import MODEL_ID, write_compile
    from worlds.perception.geolocate import TileFrame
    from worlds.search import SearchLoop, SearchLoopConfig
    from worlds.sws import GridDomain, WorldState
    from worlds.sws.graph import attach_mask_cache, build_object_graph, load_graph, save_graph
    from worlds.sws.graph.model import ObjectGraph

    def make(nodes=(), *, reasoners=(), instruction: str = "the building", cfg=None,
             origin=(0.0, 0.0), grid_shape=(100, 100), cell_size_m: float = 2.0, features=None,
             compiler=None):
        if features is not None:
            # The bake as a run reads it: built, written, loaded back.
            stem = str(tmp_path / "bake" / "block")
            Path(stem).parent.mkdir(parents=True, exist_ok=True)
            save_graph(build_object_graph(features, cell_size_m=cell_size_m,
                                          grid_shape=tuple(grid_shape)), stem)
            graph = load_graph(stem)
        else:
            graph = ObjectGraph(nodes={n.id: n for n in nodes}, edges={}, cell_size_m=cell_size_m)
        attach_mask_cache(graph, tuple(grid_shape), features=features)
        world = WorldState(grid_domain=GridDomain(height=grid_shape[0], width=grid_shape[1],
                                                  cell_size_m=cell_size_m))
        loop = SearchLoop(cfg or SearchLoopConfig(), world, ortho_ground_z_m=0.0, tile_origin_xy=tuple(origin),
                          tile_name=f"t::engine::{uuid.uuid4().hex}", base_features=features or {},
                          compiler=compiler or SimpleNamespace(vllm_url=chat_serve.url, api_key="",
                                                               model=MODEL_ID, sensor_description=""))
        loop.start(graph=graph)
        if reasoners:
            compiled = write_compile(tmp_path / "compiled", instruction, list(reasoners))
            loop.restore_from_workdir(compiled, instruction=instruction)
        make.tile = TileFrame(x_min=float(origin[0]), y_min=float(origin[1]),
                              cell_size_m=cell_size_m, grid_shape=tuple(grid_shape))
        return loop

    make.serve = chat_serve
    make.workdir = tmp_path / "run"
    return make
