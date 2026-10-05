#!/usr/bin/env python3
"""Per-episode CityNav engine (the machinery behind ``worlds-bench``).

This is NOT the CLI: ``cli.py`` is the ``worlds-bench`` split loop and calls
into here once per episode. Everything below is the single-episode pipeline.

Per episode:
  1. Pre-flight compile: the reasoner ensemble grounds the instruction
     against the prebaked world-state graph and synthesizes one sensing
     tour (``tour.json``).
  2. Compliant-parallel sweep: Phase A renders the ortho nadir
     crop + runs SAM per tour stop and paints belief; Phase B fans out
     the per-leaf MLLM examiner; Phase C runs per-stop reasoner rounds;
     Phase D calls the tour-end judge to commit a target.
  3. ``_synthesize_compliant_trajectory`` replays the immutable tour +
     committed transit as a discrete 6-action flight under the CityNav
     ~100-action budget, yielding the submittable trajectory (the drone's
     stop pose ``final_pos_xy``, scored as the ``pos_to_goal`` family) and
     the committed predicted goal ``pred_xy`` (``snap.confirmed_target_xy``,
     scored as the ``pred_to_goal`` family) that eval.py scores.

Prereqs: CityNav data fetched + baked (scripts/fetch_upstream.sh +
scripts/bake_data.sh), an OpenAI-compatible vision LLM endpoint, and the
SAM service (serving/sam).
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import time
import traceback
import dataclasses
from dataclasses import dataclass, field
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from worlds.bench.episode import EpisodeState
from worlds.bench.flight_model import DiscreteFlightSimulator, FlightModelConfig
from worlds.bench.eval import classify_referent, score_goal_prediction
from worlds.bench.paths import CITYNAV_NATIVE_RGBD_DIR, rgbd_png, rgbd_tiff, tile_stem
from worlds.bench.feature_tour import (
    FeatureTour,
    TourViewpoint,
    from_env_workdir as _build_feature_tour,
)
from worlds.perception.detection import PerceptionAdapter
from worlds.perception.observation import (
    BlockObservation,
    crop_observation,
    load_block_rasters,
)
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.perception.ortho.detection_stamping import (
    project_and_stamp_ortho_detections,
)
from worlds.perception.sam.detect_client import SamDetectClient, set_color_palette
from worlds.perception.sensor_spec import resolve_sensor

from worlds.search import (
    WorldsCompiler,
    SearchLoop,
    SearchLoopConfig,
    SearchSnapshot,
    CompileTurnResult,
)
from worlds.search.reasoning.errors import CompileInfraError, is_cuda_oom
from worlds.bench.action_snap import Pose
from worlds.bench.adapter import CityNavEpisode, load_scene, parse_episode
from worlds.bench.eval import WorldBounds
from worlds.sws import GridDomain, LabelMask, WorldState
from worlds.sws.graph import attach_mask_cache, load_graph
from worlds.sws.graph.mask_cache import load_mask_cache
from worlds.llm.http import episode_usage as _episode_usage
from worlds.perception.geolocate import TileFrame

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("run_citynav")


class _ColdStartProfile:
    """Per-process startup phase timer.

    Records named phases via ``phase`` (context manager). ``dump(name,
    workdir)`` flushes all records collected since the last dump to
    ``<workdir>/<name>.txt`` and emits one labelled block to the log,
    then clears the per-segment buffer so the next dump captures only
    new work. ``t0`` stays anchored to process start so each block also
    reports cumulative wall.

    Used for two windows today: ``cold_start_budget`` (process start to
    step-loop entry) and ``step0_budget`` (step-loop entry to end of
    step 0, including first FlightSim render, first SAM call, and first
    scout fanout).
    """

    def __init__(self) -> None:
        self._records: list[tuple[str, float]] = []
        self._t0 = time.perf_counter()
        self._dumped: set[str] = set()

    @contextlib.contextmanager
    def phase(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self._records.append((name, time.perf_counter() - t))

    def mark(self, name: str, dt: float) -> None:
        """Record an externally-timed interval (e.g. generator latency)."""
        self._records.append((name, dt))

    def dump(self, name: str, workdir: Path | None) -> None:
        if name in self._dumped:
            return
        self._dumped.add(name)
        total = time.perf_counter() - self._t0
        width = max((len(n) for n, _ in self._records), default=20)
        lines = [f"{name} (s):"]
        for phase_name, dt in self._records:
            lines.append(f"  {phase_name.ljust(width)}  {dt:7.3f}")
        accounted = sum(dt for _, dt in self._records)
        lines.append(f"  {'(sum accounted)'.ljust(width)}  {accounted:7.3f}")
        lines.append(f"  {'(t0 -> dump)'.ljust(width)}  {total:7.3f}")
        msg = "\n".join(lines)
        log.info(msg)
        if workdir is not None:
            try:
                Path(workdir).mkdir(parents=True, exist_ok=True)
                (Path(workdir) / f"{name}.txt").write_text(msg + "\n")
            except OSError as exc:
                log.warning("%s write failed: %s", name, exc)
        self._records.clear()


_COLD_PROFILE = _ColdStartProfile()


class VllmUnreachableError(RuntimeError):
    """Raised when the vLLM warmup probe exhausts its retry budget."""


def _write_pre_flight_health(workdir: Path | None, payload: dict) -> None:
    if workdir is None:
        return
    try:
        workdir.mkdir(parents=True, exist_ok=True)
        target = workdir / "pre_flight_health.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        os.replace(tmp, target)
    except Exception as exc:
        log.warning("pre_flight_health.json write failed: %s", exc)


def _vllm_warmup_grammar(
    *,
    base_url: str,
    model: str,
    api_key: str,
    timeout_s: float = float(os.environ.get("SEARCH_VLLM_WARMUP_TIMEOUT_S", "600")),
) -> None:
    """Pre-pay the stage-1 cold-start: xgrammar grammar + decode CUDA graphs.

    The connectivity ping (``max_tokens=1``, no schema) wakes the model
    but exercises neither of the two costs that dominate the *first*
    real compile: xgrammar compiling ``STAGE1_PLAN_SCHEMA``'s strict
    grammar, and vLLM capturing decode CUDA graphs for the
    multi-sequence batch the ``n_launch`` reasoner fan-out runs at.
    The QUICK config's 120 s stage-1 deadline is tuned for a warm
    server, so paying both on the first timed compile blows it
    (observed: 0/5 reasoners, all cancelled mid-stream on a cold
    server).

    This fires ``n_launch`` concurrent requests that mirror the exact
    stage-1 structured call: the same ``STAGE1_PLAN_SCHEMA`` object
    (xgrammar keys its cache by the schema, so an identical object is a
    guaranteed cache hit on the real call), the same thinking-sampling
    envelope, and the same fan-out width (so the relevant batched-decode
    graph shapes are captured), on a throwaway non-episode prompt
    (never warm on the tested instruction).
    Best-effort: connectivity was already proven by the ping, so any
    failure here is logged and swallowed rather than aborting the run.
    """
    import concurrent.futures

    import httpx

    try:
        from worlds.llm.sampling import thinking_sampling_kwargs
        from worlds.search.reasoning.stage_prompts import STAGE1_PLAN_SCHEMA
    except Exception as exc:
        log.warning("grammar/cudagraph warmup skipped (import failed: %s)", exc)
        return

    n = int(
        os.environ.get("SEARCH_N_LAUNCH") or os.environ.get("REASONER_COUNT") or 5
    )
    samp = thinking_sampling_kwargs(temperature=1.0)
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key and api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {api_key}"
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Warmup only. Think one short step, then emit a minimal "
                    "object satisfying the response schema."
                ),
            }
        ],
        **samp,
        # No max_tokens: a Qwen thinking call must be free to finish
        # ``<think>`` and the post-``</think>`` JSON span where xgrammar
        # engages; a cap can be spent inside ``<think>`` so the grammar
        # is never exercised and the warm is wasted (and Qwen cuts off).
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "stage1_plan",
                "schema": STAGE1_PLAN_SCHEMA,
                "strict": True,
            },
        },
    }

    def _one(_i: int) -> str:
        try:
            r = httpx.post(url, headers=headers, json=body, timeout=timeout_s)
            r.raise_for_status()
            return "ok"
        except (httpx.HTTPError, OSError) as exc:
            return f"{type(exc).__name__}: {exc}"

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(_one, range(n)))
    elapsed = time.perf_counter() - t0
    ok = sum(1 for r in results if r == "ok")
    if ok == n:
        log.info(
            "grammar/cudagraph warmup ok: %d/%d concurrent stage1-shaped "
            "calls in %.1fs (schema=stage1_plan, n_launch=%d)",
            ok,
            n,
            elapsed,
            n,
        )
    else:
        log.warning(
            "grammar/cudagraph warmup partial: %d/%d ok in %.1fs; errors=%s "
            "(run continues; first compile may pay the cold cost)",
            ok,
            n,
            elapsed,
            [r for r in results if r != "ok"][:3],
        )

    # Vision-path warm: mirror the per-leaf examiner call so the
    # vision encoder and the image-bearing decode CUDA graph are paid
    # before the first per-stop examiner. The per-leaf examiner emits
    # free-text prose (no response_format), so this warmup also sends
    # plain text, so no schema-grammar warm is needed.
    try:
        import base64 as _b64
        import io as _io

        from PIL import Image as _Image
    except Exception as exc:
        log.warning("vision warmup skipped (import failed: %s)", exc)
        return
    _buf = _io.BytesIO()
    _Image.new("RGB", (1024, 1024), (127, 127, 127)).save(_buf, "JPEG", quality=85)
    _img_b64 = _b64.b64encode(_buf.getvalue()).decode("ascii")
    vbody = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Warmup only. Think one short step then emit a "
                            "single sentence in prose after </think>."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{_img_b64}"},
                    },
                ],
            }
        ],
        **samp,
    }
    vt0 = time.perf_counter()
    try:
        vr = httpx.post(url, headers=headers, json=vbody, timeout=timeout_s)
        vr.raise_for_status()
        log.info(
            "vision/cudagraph warmup ok: 1 examiner-shaped image call "
            "in %.1fs (free-text prose, no schema)",
            time.perf_counter() - vt0,
        )
    except (httpx.HTTPError, OSError) as exc:
        log.warning(
            "vision warmup failed in %.1fs (%s); run continues, first "
            "examiner may pay the cold vision cost",
            time.perf_counter() - vt0,
            exc,
        )


def _vllm_warmup_ping(
    *,
    base_url: str,
    model: str,
    api_key: str,
    timeout_s: float = 30.0,
    poll_every_s: float = 15.0,
    total_wait_s: float = 0.0,
    workdir: Path | None = None,
) -> None:
    """Probe vLLM until it answers; stand by while the tunnel is down.

    A single 1-token chat-completion both wakes a cold server (model load,
    prefix-cache bootstrap, first CUDA-graph capture) and confirms the SSH
    tunnel to the HPC endpoint is live. Pre-flight compiles before this
    probe succeeds have no chance of finalising, so the warmup blocks
    rather than letting the drone race past it.

    ``total_wait_s <= 0`` means wait indefinitely (operator can SIGINT
    when they give up). A positive value caps the wait and raises
    ``VllmUnreachableError`` on exhaustion. The outcome is stamped into
    ``pre_flight_health.json`` so sweep post-mortem can attribute the
    abort without grepping logs.
    """
    import httpx

    # Dual-endpoint compute profile: LLM_BASE_URL is a comma-list.
    # Warm each instance fully (connectivity + grammar + CUDA-graph
    # capture) so neither pays a cold first-call mid-sweep. Each
    # recursion sees a single URL, so the logic below is unchanged for
    # the single-endpoint profile.
    endpoints = [u.strip() for u in base_url.split(",") if u.strip()]
    if len(endpoints) > 1:
        for _ep in endpoints:
            _vllm_warmup_ping(
                base_url=_ep,
                model=model,
                api_key=api_key,
                timeout_s=timeout_s,
                poll_every_s=poll_every_s,
                total_wait_s=total_wait_s,
                workdir=workdir,
            )
        return

    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "temperature": 0.0,
    }
    headers = {"Content-Type": "application/json"}
    if api_key and api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {api_key}"
    bounded = float(total_wait_s) > 0.0
    started_at = time.time()
    t0 = time.perf_counter()
    attempts = 0
    last_error: BaseException | None = None
    last_heartbeat_at = 0.0
    while True:
        attempts += 1
        try:
            r = httpx.post(url, headers=headers, json=body, timeout=timeout_s)
            r.raise_for_status()
        except (httpx.HTTPError, OSError) as exc:
            last_error = exc
            elapsed = time.perf_counter() - t0
            if bounded and elapsed + poll_every_s > total_wait_s:
                log.error(
                    "vllm warmup unreachable after %.0fs / %d attempts; "
                    "aborting pre-flight (last_error=%s)",
                    elapsed,
                    attempts,
                    exc,
                )
                _write_pre_flight_health(
                    workdir,
                    {
                        "kind": "vllm_warmup",
                        "status": "down",
                        "base_url": base_url,
                        "model": model,
                        "started_ts": started_at,
                        "finished_ts": time.time(),
                        "elapsed_s": round(elapsed, 3),
                        "attempts": attempts,
                        "poll_every_s": poll_every_s,
                        "total_wait_s": total_wait_s,
                        "last_error": f"{type(exc).__name__}: {exc}",
                    },
                )
                raise VllmUnreachableError(
                    f"vLLM warmup failed after {elapsed:.0f}s "
                    f"({attempts} attempts); last_error={type(exc).__name__}: {exc}"
                ) from exc
            heartbeat_due = elapsed - last_heartbeat_at >= 60.0
            if attempts <= 3 or heartbeat_due:
                log.warning(
                    "vllm warmup attempt %d failed (%s); retrying in %.0fs "
                    "(elapsed=%.0fs%s; standing by for tunnel)",
                    attempts,
                    exc,
                    poll_every_s,
                    elapsed,
                    f"/{total_wait_s:.0f}s" if bounded else "",
                )
                last_heartbeat_at = elapsed
            time.sleep(poll_every_s)
            continue
        elapsed = time.perf_counter() - t0
        log.info("vllm warmup ok in %.2fs (attempts=%d)", elapsed, attempts)
        # Connectivity is proven; now pre-pay the stage-1 cold-start
        # (xgrammar grammar compile + multi-seq decode CUDA-graph capture)
        # so the first timed compile does not blow the QUICK stage-1
        # deadline on a cold server.
        _vllm_warmup_grammar(base_url=base_url, model=model, api_key=api_key)
        payload = {
            "kind": "vllm_warmup",
            "status": "up",
            "base_url": base_url,
            "model": model,
            "started_ts": started_at,
            "finished_ts": time.time(),
            "elapsed_s": round(elapsed, 3),
            "attempts": attempts,
            "poll_every_s": poll_every_s,
            "total_wait_s": total_wait_s,
        }
        if last_error is not None:
            payload["last_error"] = f"{type(last_error).__name__}: {last_error}"
        _write_pre_flight_health(workdir, payload)
        return






# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class _Required:
    """Sentinel for a sim-setup knob that the named YAML must supply.

    Fields defaulted to ``_REQUIRED`` carry no usable value out of the
    dataclass; ``_load_config`` raises and names every still-sentinel key
    plus the config-file path. The YAML is the single source of truth for
    sim setup, so a missing key fails loudly instead of falling back to a
    silent dataclass default.
    """

    def __repr__(self) -> str:  # pragma: no cover - debug aid only
        return "<REQUIRED-from-YAML>"


_REQUIRED = _Required()


@dataclass
class RunConfig:
    # "sam" is the sensor; "gt_perfect" is the diagnostic perfect sensor
    # (configs/citynav_gtperfect.yaml), never a headline; "none" flies blind.
    perception: str = "none"  # "none" | "sam" | "gt_perfect"
    # The method that fills the seam between "episode loaded" and "stops
    # flown, target committed" (worlds/README.md §7). "worlds" is the paper's
    # engine; a baseline name routes the episode to ``baselines/<name>``.
    policy: str = "worlds"
    # "tour" | "static". YAML-authoritative (see _REQUIRED).
    planner: str = _REQUIRED  # type: ignore[assignment]
    # Step budget per episode. Under the strict CityNav action space
    # (5m forward / 30deg turn / 2m altitude) an episode needs many
    # discrete steps to walk to several tour stops and descend. The
    # shipped configs/citynav.yaml supplies 100 (the paper-comparable
    # budget); this dataclass default mirrors that published value so a
    # config that omits the key still runs at the shipped budget.
    max_steps: int = 100
    fov_m: float = _REQUIRED  # type: ignore[assignment]  # YAML-authoritative
    altitude_m: float = 50.0
    # Feature-tour planner knob. ``tour_dedup_radius_m`` collapses any
    # viewpoint within this distance of an earlier one (one observation
    # pass covers a tight cluster from altitude).
    tour_dedup_radius_m: float = 15.0
    # SAM 3.1 detect-client knobs, forwarded verbatim to
    # ``SamDetectClient`` (see ``_make_perception``). ``color_palette`` is
    # the exception: it selects a module-global colour calibration.
    sam: dict = field(default_factory=dict)
    # gt_perfect knobs: color_table_path (the offline GT colour table,
    # worlds/bench/build_gt_color_table.py), mask_px, min_blob_px.
    gt_perfect: dict = field(default_factory=dict)
    # Sensor identity. String = registered sensor (see
    # ``perception.sensor_spec.list_sensors``); dict = inline override.
    # YAML-authoritative (see _REQUIRED). CityNav runs use
    # ``nadir_1008_90``; its ``description`` is patched into the
    # reasoner/scout system prompts by ``_build_compiler`` (LIVE; it
    # shapes the prompts even though the ortho observation
    # ignores the intrinsics).
    sensor: str | dict = _REQUIRED  # type: ignore[assignment]
    # When True, load_graph attaches any co-located ``_mask_cache.npz``
    # sidecar that passes schema + fid hash validation. Skipped sidecars
    # warn and rebuild in-process.
    perception_resume_mask_cache: bool = True
    llm_model: str | None = None
    cell_size_m: float = 2.0
    # Which tile bundle to load. YAML-authoritative (see _REQUIRED).
    # ``per_block`` (canonical for CityNav evaluation) loads
    # ``<TILES_DIR>/<city>_block_<N>_*.{npz,json}``
    # for the episode's own block; ``<category>_<i>`` ids
    # (``roads_3``), ~250 nodes for a typical block. ``city`` loads the
    # city-wide aggregate (``<TILES_DIR>/<city>_*.{npz,json}``) so the drone
    # can fly across block boundaries; useful for cross-block scout /
    # debugging. Episode start_xy / target_xy live in the same
    # world-meter frame either way (the loaded ``_meta.json`` carries
    # the canonical bounds).
    tile_scope: Literal["per_block", "city"] = _REQUIRED  # type: ignore[assignment]
    success_radius_m: float = 20.0
    # Observation backend. "ortho" crops the hole-free 2 D ortho over
    # upstream's own view square (orthographic, yaw-rotated,
    # altitude-dependent; side = 2*(altitude - GROUND_LEVEL[map])) at the
    # ortho's native 0.1 m/px, from the rgbd rasters. The view-square
    # geometry is upstream's, so the eval math, the action budget and the
    # 100-150 m start band stay paper-comparable; only the pixels change.
    # The only backend this build ships (the validator rejects any other
    # value). YAML-authoritative (see _REQUIRED_SETUP_FIELDS).
    observation_backend: str = _REQUIRED  # type: ignore[assignment]
    # Upstream start-altitude band [lo, hi] (paper SS3.2: random 100-150 m).
    # Sampled per episode deterministically (seeded by episode_id) on the
    # ortho backend.
    start_altitude_band_m: tuple[float, float] = (100.0, 150.0)
    # Hard physical flight ceiling (paper caps at 200 m). The ortho
    # altitude executor clamps GO_UP / per-target altitude into
    # [GROUND_LEVEL[map] + eps, altitude_cap_m].
    altitude_cap_m: float = 200.0
    # Model-input size for the ortho crop. The native crop spans
    # ``10 * side_m`` pixels at 0.1 m/px (1799 px at 100 m over
    # birmingham_block_1, capped at 2048), then resamples to this square
    # size before SAM / overlays / VLM. 2016 is 2 x SAM 3.1's 1008 encoder
    # input, so the SAHI tiler feeds a 3x3 grid of native 1008 tiles 1:1.
    # Geometry is untouched (pixel->world keys off normalised coords).
    # ``None`` = the native crop at whatever size the altitude gives.
    rgb_upscale_px: int | None = None
    # Heading the segmenter's frame is rendered at. ``north_up`` renders
    # every stop at yaw 0 so a row's orientation is the world's, not the
    # tour's; ``heading`` renders at the stop's own heading, the paper-era
    # crop. The POSE keeps its heading either way -- this turns the frame,
    # not the drone. Stamped in the run manifest.
    render_yaw: Literal["north_up", "heading"] = "north_up"
    # Kinematics for the discrete 6-action simulator that produces the
    # submittable trajectory. See worlds/bench/flight_model.py.
    flight_model: FlightModelConfig | None = None
    # Follow-on operator intel (failure-targeted eval). When set, a second
    # operator instruction is fed to the compile gate after the pre-flight
    # compile; ``should_compile`` sees changed intel and fires one more
    # compile, producing the tour the executor flies. ``None`` (default)
    # is the single-turn path.
    follow_on_text: str | None = None
    # Examiner knobs, exported to the ``SEARCH_EXAMINER*`` /
    # ``SEARCH_MLLM_*`` env vars ``SearchLoopConfig.from_env`` reads
    # (see ``_export_yaml_env``).
    examiner_enabled: bool = True
    examiner_jpeg_quality: int = 85
    examiner_detail: str = "high"
    examiner_timeout_s: float = 120.0
    # Tool-turn ceiling per reasoner-agent stop round. Forwarded as
    # ``SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP``.
    agent_max_tool_turns_per_stop: int = 6
    # Runtime examiner LLM calls per tour stop. Forwarded as
    # ``SEARCH_VERIFIER_MAX_CONCURRENT``; shell / .env overrides win.
    runtime_examiner_max_concurrent: int = 1
    #: The bake's rows grow with northing (tiles/stanford_v1), so the grid
    #: compass reads a larger row as north; the image convention otherwise.
    rows_northward: bool = False
    # End-of-tour judge: max ``request_second_pass`` returns
    # tolerated before the next call uses the forced-commit tool
    # surface (``submit_final_target`` only). Forwarded as
    # ``SEARCH_ADJUDICATOR_MAX_EXTENSIONS``.
    judge_max_extensions: int = 2
    # Landing altitude used by the ``descend_to_land`` trajectory
    # synthesis variant (below).
    landing_altitude_m: float = 5.0
    # CityNav SR is 2D (NE over x,y only), so descending the committed
    # centroid to landing_altitude never changes pred_xy's xy -- it only
    # burns step budget (~22 steps at 50 m, ~60 at 125 m). Default False:
    # traverse to the committed centroid AT cruise altitude, leaving the
    # whole budget for navigation. Set True for a benchmark variant that
    # needs the drone to actually descend.
    descend_to_land: bool = False
    # Executor mode. YAML-authoritative (see _REQUIRED). ``True`` (the
    # benchmark path): the Phase A-D parallel sweep runs the per-stop
    # LLM/perception for COMPUTE, then ``_synthesize_compliant_trajectory``
    # replays the determined immutable tour + committed descent as a
    # pure-kinematics discrete 6-action flight, producing a genuine
    # submittable ``state.visited_xy`` / ``pred_xy`` so eval.py derives
    # fully CityNav-compliant OSR/SPL/NE. Requires ``planner == 'tour'``.
    compliant_parallel: bool = _REQUIRED  # type: ignore[assignment]
    # ``stop_round_deadline_s`` is a 3 h whole-Phase-C ceiling so a
    # legitimately long run isn't truncated; the per-call MLLM timeout
    # is the inner-call gate.
    stop_round_deadline_s: float = 10800.0
    # Autocompact (LLM-summary context compaction). Per-stage budgets are
    # input-token caps; calls under budget pass through identity. ``enable``
    # toggles the whole subsystem. Values get exported as ``SEARCH_COMPACT_*``
    # env vars at startup so every LLM call site sees them; CLI / shell
    # overrides win because env vars are not overwritten when already set.
    compact: dict = field(default_factory=dict)
    # Reasoner-wait knobs. The compiler reads ``REASONER_COUNT`` /
    # ``SEARCH_N_LAUNCH`` / ``SEARCH_STAGE{1,123}_DEADLINE_S`` directly from
    # env, so the YAML keys translate to those env names via
    # ``_export_yaml_env`` when the config is loaded. Shell overrides win.
    ensemble: dict = field(default_factory=dict)
    # Ablation A3: when True, sets SEARCH_DISABLE_WORLD_STATE=1 for the
    # compiler workers so the Stage-2 reasoner's catalogue-exposing tools
    # (``search_features`` / ``get_feature_context``) early-return empty.
    # The Stage-2 broken-filter then drops most reasoners, the
    # synthesizer produces an empty tour, and the episode lands on the
    # graceful-degradation path. Default False (production).
    disable_world_state: bool = False


_COMPACT_YAML_TO_ENV: dict[str, str] = {
    "enable": "SEARCH_COMPACT_ENABLE",
    "mode": "SEARCH_COMPACT_MODE",
    "stage1_budget": "SEARCH_COMPACT_STAGE1_BUDGET",
    "stage2_3_budget": "SEARCH_COMPACT_STAGE2_3_BUDGET",
    "critic_budget": "SEARCH_COMPACT_CRITIC_BUDGET",
    "grader_budget": "SEARCH_COMPACT_GRADER_BUDGET",
    "concept_union_budget": "SEARCH_COMPACT_CONCEPT_UNION_BUDGET",
    "subagent_budget": "SEARCH_COMPACT_SUBAGENT_BUDGET",
    "examiner_budget": "SEARCH_COMPACT_VERIFIER_BUDGET",
    "tokenizer_name": "SEARCH_COMPACT_TOKENIZER_NAME",
}


_ENSEMBLE_YAML_TO_ENV: dict[str, str] = {
    "n_reasoners": "REASONER_COUNT",
    "n_launch": "SEARCH_N_LAUNCH",
    "stage1_deadline_s": "SEARCH_STAGE1_DEADLINE_S",
    "stage123_deadline_s": "SEARCH_STAGE123_DEADLINE_S",
    "stage2_keep_m": "SEARCH_STAGE2_KEEP_M",
}


# Top-level YAML knobs whose consumers read env vars (the compiler and
# ``SearchLoopConfig.from_env``), mapped to those env names.
_SCALAR_YAML_TO_ENV: dict[str, str] = {
    "examiner_enabled": "SEARCH_EXAMINER",
    "examiner_jpeg_quality": "SEARCH_MLLM_JPEG_QUALITY",
    "examiner_detail": "SEARCH_MLLM_DETAIL",
    "examiner_timeout_s": "SEARCH_EXAMINER_TIMEOUT_S",
    "judge_max_extensions": "SEARCH_ADJUDICATOR_MAX_EXTENSIONS",
    "agent_max_tool_turns_per_stop": "SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP",
    "runtime_examiner_max_concurrent": "SEARCH_VERIFIER_MAX_CONCURRENT",
    "rows_northward": "SEARCH_ROWS_NORTHWARD",
}


def _fmt_env(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _export_yaml_env(data: dict) -> None:
    """Export YAML-set knobs to the env vars their consumers read.

    The compiler (``REASONER_COUNT`` / ``SEARCH_STAGE*``), the compactor
    (``SEARCH_COMPACT_*``) and ``SearchLoopConfig.from_env`` read env
    vars directly, so the YAML values must land in the environment
    before the compiler / loop are built. ``setdefault`` preserves the
    shell-overrides-win contract. Only keys explicitly present in the
    YAML are exported; absent keys keep their consumers' own defaults.
    """
    blocks: tuple[tuple[dict, dict[str, str]], ...] = (
        (data.get("ensemble") or {}, _ENSEMBLE_YAML_TO_ENV),
        (data.get("compact") or {}, _COMPACT_YAML_TO_ENV),
        (data, _SCALAR_YAML_TO_ENV),
    )
    for src, mapping in blocks:
        if not isinstance(src, dict):
            continue
        for key, env_name in mapping.items():
            val = src.get(key)
            if val is not None:
                os.environ.setdefault(env_name, _fmt_env(val))


# Sim-setup knobs the named YAML must supply. Each defaults to ``_REQUIRED``
# on ``RunConfig``; the YAML is the single source of truth for sim setup.
_REQUIRED_SETUP_FIELDS: tuple[str, ...] = (
    "planner",
    "fov_m",
    "sensor",
    "tile_scope",
    "compliant_parallel",
    "observation_backend",
)
# Reasoner/deadline block. The compiler reads the ``SEARCH_*`` env vars
# these map to (see ``_ENSEMBLE_YAML_TO_ENV``); the ``ensemble:`` YAML block
# is the single source of truth, so every key must be present.
_REQUIRED_ENSEMBLE_KEYS: tuple[str, ...] = (
    "n_reasoners",
    "n_launch",
    "stage2_keep_m",
    "stage1_deadline_s",
    "stage123_deadline_s",
)


#: The one escape for a run that lets ground truth reach the model.
_GT_DIAGNOSTIC_ACK_ENV = "SEARCH_ALLOW_GT_DIAGNOSTIC"


# Every method the seam accepts. A name outside this tuple is a typo caught at
# config load, never a policy discovered missing mid-run.
_POLICIES = ("worlds", "geonav", "geonav_released", "visa")


def _validate_required(cfg: RunConfig, src: str) -> None:
    """Fail loudly if the named config omits any required sim-setup knob.

    Names every missing key and the config path so the operator knows
    exactly what to add and where. No silent dataclass fallback.
    """
    missing: list[str] = [
        name for name in _REQUIRED_SETUP_FIELDS if getattr(cfg, name) is _REQUIRED
    ]
    ens = cfg.ensemble if isinstance(cfg.ensemble, dict) else {}
    missing += [f"ensemble.{k}" for k in _REQUIRED_ENSEMBLE_KEYS if k not in ens]
    if missing:
        raise RuntimeError(
            f"{src}: missing required sim-setup keys: {sorted(missing)}. "
            f"Sim setup is YAML-authoritative; add the listed key(s) to "
            f"{src} (no dataclass fallback)."
        )
    # Only the ortho backend ships; reject anything else at load time
    # instead of failing minutes later mid-episode.
    if cfg.observation_backend is not _REQUIRED and cfg.observation_backend != "ortho":
        raise RuntimeError(
            f"{src}: observation_backend={cfg.observation_backend!r} is not "
            "supported; this build ships 'ortho' only."
        )
    if cfg.perception not in ("none", "sam", "gt_perfect"):
        raise RuntimeError(
            f"{src}: perception={cfg.perception!r} is not supported; this "
            "build ships 'sam' (plus 'gt_perfect' as a diagnostic, and 'none')."
        )
    if cfg.policy not in _POLICIES:
        raise RuntimeError(
            f"{src}: policy={cfg.policy!r} is not one of {list(_POLICIES)}."
        )
    # GT isolation: the perfect sensor hands the model every ground-truth
    # footprint, so a run on it is a deliberate diagnostic and says so.
    # SEARCH_ALLOW_GT_DIAGNOSTIC=1 is the only escape; the run manifest is
    # where it should be read back from.
    if cfg.perception == "gt_perfect" and os.environ.get(_GT_DIAGNOSTIC_ACK_ENV) != "1":
        raise RuntimeError(
            f"{src}: perception: gt_perfect is a diagnostic upper bound, never "
            f"a headline; set {_GT_DIAGNOSTIC_ACK_ENV}=1 to fly it deliberately."
        )
    if cfg.planner is not _REQUIRED and cfg.planner != "tour":
        raise RuntimeError(
            f"{src}: planner={cfg.planner!r} is not supported; this release "
            "ships the 'tour' planner only."
        )
    if cfg.compliant_parallel is not _REQUIRED and not cfg.compliant_parallel:
        raise RuntimeError(
            f"{src}: compliant_parallel=false is not supported; the "
            "sequential executor is not shipped in this release."
        )


def _load_config(path: str | None) -> RunConfig:
    if not path:
        raise RuntimeError(
            "a --config YAML is required; sim setup is YAML-authoritative. "
            "Pass --config configs/citynav.yaml (the shipped benchmark "
            "profile: original-altitude 100-150 m + ~100-action budget over "
            "the upstream observation, reproduces the paper number)."
        )
    candidates = [Path(path)]
    if not candidates[0].is_absolute():
        # Resolve against cwd first, then against this module's directory
        # so ``--config configs/citynav.yaml`` works from the repo root
        # and from elsewhere.
        candidates.append(Path(__file__).resolve().parent / path)
    for p in candidates:
        if p.exists():
            import yaml  # lazy; only required for config runs

            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            # Name unknown keys explicitly (with the config path) so the
            # dataclass splat does not raise a bare TypeError; the
            # usual cause is a key from an older release of this repo.
            fm_block = data.pop("flight_model", None)
            if fm_block is not None:
                _fm_unknown = set(fm_block) - {
                    f.name for f in dataclasses.fields(FlightModelConfig)
                }
                if _fm_unknown:
                    raise RuntimeError(
                        f"{p}: unknown flight_model key(s) "
                        f"{sorted(_fm_unknown)}; this release's "
                        "FlightModelConfig accepts only "
                        f"{sorted(f.name for f in dataclasses.fields(FlightModelConfig))}."
                    )
                data["flight_model"] = FlightModelConfig(**fm_block)
            _unknown = set(data) - {f.name for f in dataclasses.fields(RunConfig)}
            if _unknown:
                raise RuntimeError(
                    f"{p}: unknown config key(s) {sorted(_unknown)}; likely "
                    "from an older release; remove them (this release ships "
                    "one profile, configs/citynav.yaml)."
                )
            cfg = RunConfig(**data)
            _validate_required(cfg, str(p))
            _export_yaml_env(data)
            # Ablation env exports. Each is a thin loud-fail toggle the
            # production path never sets. Shell overrides win, matching
            # the existing ensemble / compact env-export pattern.
            if cfg.disable_world_state and not os.environ.get(
                "SEARCH_DISABLE_WORLD_STATE"
            ):
                os.environ["SEARCH_DISABLE_WORLD_STATE"] = "1"
            return cfg
    raise FileNotFoundError(f"Config not found: tried {[str(p) for p in candidates]}")




def _teleport_to(
    flight_sim: "DiscreteFlightSimulator | None",
    *,
    x: float,
    y: float,
    heading_deg: float,
    altitude_m: float,
) -> None:
    """Jump the simulator's current pose without lattice decomposition.

    Mirrors the seed path the constructor uses for ``start_pose`` /
    ``start_altitude_m`` but works on a live simulator: drops any queued
    actions and writes the destination pose directly. The next
    ``__next__()`` yields a ``FlightPose`` at the new pose because the
    queue is empty (``DiscreteFlightSimulator`` falls back to
    ``CityNavAction.STOP`` which is identity). ``flight_sim is None`` is
    a no-op (no-flight mode skips the iterator entirely).
    """
    if flight_sim is None:
        return
    flight_sim._action_queue = []
    flight_sim._pose = Pose(
        x=float(x),
        y=float(y),
        altitude_m=float(altitude_m),
        heading_deg=float(heading_deg) % 360.0,
    )
    flight_sim._dynamic_mode = True
    flight_sim._done = False






# ---------------------------------------------------------------------------
# Block state caching
# ---------------------------------------------------------------------------


@dataclass
class BlockAssets:
    """Prebaked + rasterized state shared across episodes on the same block."""

    map_name: str
    bounds: WorldBounds
    cell_size_m: float
    scene: list[LabelMask]
    grid_shape: tuple[int, int]
    base_features: dict  # Prebaked features dict, loaded once per block.
    raster: BlockObservation
    satellite_view: object | None = None
    # Opaque top-down view handle for the compiler's union pre-segment.
    # The shipped bake produces none, so this is always ``None`` (which
    # disables the pre-segment for the tile).
    # Per-block ground elevation lookup for AGL-aware FPV LOD selection.
    # Subtile mode wires a constant; full mode uses a (city, bbox) → z
    # lookup that walks the per-block roster. ``None`` falls back to the
    # FPV path's default constant.
    ground_z_for_pose: object = (
        None  # Optional[Callable[[tuple[float, float]], float | None]]
    )


def _assert_descriptions_wall(features: object, source_path: str) -> None:
    """CityRefer descriptions-wall regression guard. Walks the loaded
    features dict (the LLM-bound catalogue) and aborts loudly if any
    nested entry carries a ``description`` or ``descriptions`` field.

    The per-episode operator instruction is one item of the CityRefer
    object's NL description list. If the bake (or any upstream change)
    ever surfaces ``descriptions`` into the LLM-bound catalogue, the
    ranker can string-match the instruction back to the catalogue node
    that contains it and recover ground-truth position at rank 0 --
    silently flipping SR toward ~100% via label leak. The load-bearing
    wall is the bake (``worlds/bench/bake_osm_tiles.py`` writes OSM rows,
    which carry no description); this is a defence-in-depth assertion that
    catches a regression at load time, before any LLM call. Ground-truth
    labels stay out of the agent loop.
    """

    def _walk(obj: object, path: str) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                if key in ("description", "descriptions"):
                    raise RuntimeError(
                        f"CityRefer descriptions-wall REGRESSION at "
                        f"{source_path}{path}: field {key!r} reached the "
                        f"LLM-bound features catalogue. This is a "
                        f"ground-truth label leak (the agent's per-episode "
                        f"instruction is one item of this list; the ranker "
                        f"would recover GT position by string-match). "
                        f"Re-bake with bake_osm_tiles.py; do NOT rely on "
                        f"the runtime denylist alone."
                    )
                _walk(val, f"{path}/{key}")
        elif isinstance(obj, list):
            for i, val in enumerate(obj):
                _walk(val, f"{path}[{i}]")

    _walk(features, "")


def _load_block_assets(
    map_name: str, objects_for_map: list, cell_size_m: float
) -> BlockAssets:
    stem = tile_stem(map_name)
    meta_path = Path(f"{stem}_meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run worlds.bench.bake_osm_tiles for this block first."
        )
    meta = json.loads(meta_path.read_text())
    bounds = WorldBounds(
        x_min=meta["bounds"]["x_min"],
        y_min=meta["bounds"]["y_min"],
        x_max=meta["bounds"]["x_max"],
        y_max=meta["bounds"]["y_max"],
    )
    H, W = meta["grid_shape"]
    grid_shape = (int(H), int(W))

    # The tile's baked cell_size_m is authoritative; bounds + grid_shape
    # in the meta are computed against it, so any cfg-supplied value that
    # disagrees is a bug (would scale cell→world by the wrong factor and
    # send the planner off-tile). Prefer meta; fall back to the cfg arg
    # only when meta is missing the field (older bakes).
    meta_cell_size = meta.get("cell_size_m")
    if meta_cell_size is not None:
        meta_cell_size = float(meta_cell_size)
        if abs(meta_cell_size - cell_size_m) > 1e-6:
            log.warning(
                "  %s: meta cell_size_m=%.3f overrides cfg cell_size_m=%.3f",
                map_name,
                meta_cell_size,
                cell_size_m,
            )
        cell_size_m = meta_cell_size

    scene_path = Path(f"{stem}_scene.npz")
    if not scene_path.exists():
        raise FileNotFoundError(
            f"Missing {scene_path}. Run worlds.bench.bake_osm_tiles for this block first."
        )
    scene, loaded_shape = load_scene(scene_path)
    if loaded_shape != grid_shape:
        grid_shape = loaded_shape

    feat_path = Path(f"{stem}_features.json")
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Missing {feat_path}. Run worlds.bench.bake_osm_tiles for this block first."
        )
    base_features = json.loads(feat_path.read_text())
    _assert_descriptions_wall(base_features, str(feat_path))

    png_path = rgbd_png(map_name)
    tiff_path = rgbd_tiff(map_name)
    # Infer the raster's geotransform from the height TIFF when possible.
    # CityNav's rasterize.py writes at 10 px/m centred on the point cloud's
    # extent, which can be offset from (and smaller than) the block's
    # nominal bounds. Falling back to 1 px/m + bounds corner is fine for
    # the synthetic-only path (no real PNG present).
    raster_x_min = bounds.x_min
    raster_y_min = bounds.y_min
    raster_px_per_m = 1.0
    if png_path.exists():
        try:
            import rasterio  # type: ignore[import-not-found]

            with rasterio.open(str(tiff_path)) as ds:
                t = ds.transform
                raster_px_per_m = 1.0 / float(t.a)  # a = pixel x-size (m/px)
                raster_x_min = float(t.c)  # c = upper-left x
                # upper-left y − height × pixel_size_y (a.e is negative)
                raster_y_min = float(t.f + ds.height * t.e)
        except Exception as e:
            # The real upstream raster is present (png_path.exists()), so the
            # 1 px/m + bounds-corner default set above is the WRONG georef:
            # rasterize.py writes 10 px/m at an offset origin, so the default
            # mislocates every crop ~10x and the cropclient observation is
            # garbage (detections never land on targets -> every episode
            # no-commits). That default is only valid for the synthetic path
            # (no PNG, which never enters this branch). Fail loud here to
            # avoid silently producing broken observations.
            raise RuntimeError(
                f"{map_name}: upstream raster {png_path.name} is present but "
                f"its TIFF geotransform could not be read ({e}). The "
                f"ortho backend needs the true georef; install rasterio>=1.3."
            ) from e

    raster = load_block_rasters(
        map_name=map_name,
        png_path=png_path,
        tiff_path=tiff_path,
        x_min=raster_x_min,
        y_min=raster_y_min,
        px_per_m=raster_px_per_m,
        grid_shape=grid_shape,
    )
    satellite_view: object | None = None

    from worlds.bench.ground_levels import ground_level_for_block

    block_ground_z = ground_level_for_block(map_name)

    def _ground_z_subtile(_pose_xy: tuple[float, float]) -> float | None:
        return block_ground_z

    return BlockAssets(
        map_name=map_name,
        bounds=bounds,
        cell_size_m=cell_size_m,
        scene=scene,
        grid_shape=grid_shape,
        base_features=base_features,
        raster=raster,
        satellite_view=satellite_view,
        ground_z_for_pose=_ground_z_subtile,
    )


def _city_root_from_map_name(map_name: str) -> str:
    """``"birmingham_block_3"`` -> ``"birmingham"``.

    Episode JSONs name the block; the city-wide bake stems are the bare
    city. A map_name that is already a city stem (no ``_block_``) returns
    unchanged.
    """
    if "_block_" in map_name:
        return map_name.split("_block_")[0]
    return map_name


def _scene_to_semantic_grid(
    scene: list[LabelMask], grid_shape: tuple[int, int]
) -> np.ndarray:
    """Composite a scene's label masks into a single int (H, W) grid.

    Used to populate ``BlockObservation.semantic`` for the city-wide
    raster. Codes are assigned in label-discovery order, starting at 1
    (0 means unlabelled). Unlabelled cells stay 0; the perception adapter
    treats them as nodata for crops near the grid edge.
    """
    from worlds.sws import scene_to_label_code_grid

    labels = sorted({m.label for m in scene})
    label_code_map = {label: i + 1 for i, label in enumerate(labels)}
    return scene_to_label_code_grid(scene, label_code_map, grid_shape)


def _load_city_assets(
    map_name: str,
    objects_for_map: list,
    cell_size_m: float,
    observation_backend: str,
) -> BlockAssets:
    """Load city-wide bakes from ``<TILES_DIR>/<city>_*.{npz,json}``.

    Returned ``BlockAssets`` covers the full city in a single grid; the
    drone is free to fly across former block boundaries. The raster is a
    cell-size-resolution semantic grid built from the city scene so the
    perception adapter's crop window stays valid no matter where the
    drone is.
    """
    city = _city_root_from_map_name(map_name)
    stem = tile_stem(city)
    meta_path = Path(f"{stem}_meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}. Bake the city first or set tile_scope='per_block'."
        )
    meta = json.loads(meta_path.read_text())
    bounds = WorldBounds(
        x_min=meta["bounds"]["x_min"],
        y_min=meta["bounds"]["y_min"],
        x_max=meta["bounds"]["x_max"],
        y_max=meta["bounds"]["y_max"],
    )
    H, W = meta["grid_shape"]
    grid_shape = (int(H), int(W))

    # Meta's cell_size_m is authoritative (matches the bake's
    # bounds + grid_shape). cfg arg is a fallback for older bakes.
    meta_cell_size = meta.get("cell_size_m")
    if meta_cell_size is not None:
        meta_cell_size = float(meta_cell_size)
        if abs(meta_cell_size - cell_size_m) > 1e-6:
            log.warning(
                "  %s: meta cell_size_m=%.3f overrides cfg cell_size_m=%.3f",
                city,
                meta_cell_size,
                cell_size_m,
            )
        cell_size_m = meta_cell_size

    scene_path = Path(f"{stem}_scene.npz")
    if not scene_path.exists():
        raise FileNotFoundError(f"Missing {scene_path}. Bake the city scene first.")
    scene, loaded_shape = load_scene(scene_path)
    if loaded_shape != grid_shape:
        grid_shape = loaded_shape

    feat_path = Path(f"{stem}_features.json")
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing {feat_path}. Bake the city features first.")
    base_features = json.loads(feat_path.read_text())
    _assert_descriptions_wall(base_features, str(feat_path))

    # Prefer the prebaked 1 m/px city rgbd raster (built by
    # ``bake_city_rgbd.py``) so the FPV underlay path has rgb + height
    # spanning every block. The semantic grid stays at the scene's
    # cell-size resolution and lives next to the rgb/height layers via
    # nearest-neighbour resample so ``BlockObservation``'s shape contract
    # holds. Falls back to the coarse scene-only raster when no prebake
    # exists (older checkouts, custom cells).
    rgbd_path = Path(f"{stem}_rgbd.npz")
    if rgbd_path.exists():
        rgbd = np.load(rgbd_path)
        rgb_layer = np.asarray(rgbd["rgb"], dtype=np.uint8)
        height_layer = np.asarray(rgbd["height"], dtype=np.float32)
        alpha_layer = np.asarray(rgbd["alpha"], dtype=np.uint8)
        rgbd_x_min = float(rgbd["x_min"])
        rgbd_y_min = float(rgbd["y_min"])
        rgbd_px_per_m = float(rgbd["px_per_m"])
        # Resample the cell-size semantic onto the 1 m/px grid so all
        # layers share a shape (BlockObservation requires it).
        from PIL import Image as _PILImage

        sem_at_cells = _scene_to_semantic_grid(scene, grid_shape)
        H_rgb, W_rgb = rgb_layer.shape[:2]
        sem_resized = np.asarray(
            _PILImage.fromarray(sem_at_cells.astype(np.int32), mode="I").resize(
                (W_rgb, H_rgb), resample=_PILImage.Resampling.NEAREST
            ),
            dtype=np.int32,
        )
        raster = BlockObservation(
            map_name=city,
            semantic=sem_resized,
            height=height_layer,
            x_min=rgbd_x_min,
            y_min=rgbd_y_min,
            px_per_m=rgbd_px_per_m,
            rgb=rgb_layer,
            alpha=alpha_layer,
        )
    elif observation_backend == "ortho":
        # The compliant nadir-orthographic crop reads RGB straight off this
        # raster. A coarse semantic-only fallback has no RGB, so every crop
        # would be empty and the episode would silently score a grounding
        # zero. Fail loud (mirrors the per-block geotransform guard) rather
        # than degrade silently.
        raise RuntimeError(
            f"{city}: tile_scope=city + observation_backend=ortho "
            f"requires the city rgbd prebake ({rgbd_path.name}) for the nadir "
            f"RGB crop, but it is missing. Bake it or run tile_scope=per_block; "
            f"the coarse semantic-only fallback would yield empty crops and "
            f"silent zeros."
        )
    else:
        log.warning(
            "  %s: no city rgbd prebake at %s; falling back to coarse semantic-only "
            "raster (FPV underlay will be empty in full mode)",
            city,
            rgbd_path,
        )
        semantic = _scene_to_semantic_grid(scene, grid_shape)
        raster = BlockObservation(
            map_name=city,
            semantic=semantic,
            height=None,
            x_min=bounds.x_min,
            y_min=bounds.y_min,
            px_per_m=1.0 / cell_size_m,
        )

    satellite_view: object | None = None

    log.info(
        "loaded city assets: city=%s grid=%s bounds=(%.1f,%.1f)→(%.1f,%.1f) "
        "labels=%d objs=%s",
        city,
        grid_shape,
        bounds.x_min,
        bounds.y_min,
        bounds.x_max,
        bounds.y_max,
        len(meta.get("labels", [])),
        meta.get("n_objects"),
    )

    # Per-block ground-Z lookup for full mode. Pre-compute each block's
    # bbox + ground level once; the closure does a linear scan at crop
    # time (~26 blocks max, ~µs).
    from worlds.bench.ground_levels import (
        ground_level_for_block,
        ground_level_for_city,
    )

    block_ground_table: list[tuple[float, float, float, float, float]] = []
    for block in meta.get("blocks", []):
        bm = Path(f"{tile_stem(block)}_meta.json")
        if not bm.exists():
            continue
        try:
            bb = json.loads(bm.read_text()).get("bounds", {})
            gz = ground_level_for_block(block)
            if gz is None:
                continue
            block_ground_table.append(
                (
                    float(bb["x_min"]),
                    float(bb["y_min"]),
                    float(bb["x_max"]),
                    float(bb["y_max"]),
                    float(gz),
                )
            )
        except (KeyError, json.JSONDecodeError):
            continue
    city_median_gz = ground_level_for_city(city)

    def _ground_z_full(pose_xy: tuple[float, float]) -> float | None:
        x, y = pose_xy
        for x0, y0, x1, y1, gz in block_ground_table:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return gz
        return city_median_gz

    return BlockAssets(
        map_name=city,
        bounds=bounds,
        cell_size_m=cell_size_m,
        scene=scene,
        grid_shape=grid_shape,
        base_features=base_features,
        raster=raster,
        satellite_view=satellite_view,
        ground_z_for_pose=_ground_z_full,
    )


def _load_episode_assets(
    map_name: str,
    objects_for_map: list,
    cfg: "RunConfig",
) -> BlockAssets:
    """Dispatch on ``cfg.tile_scope`` to pick per-block vs city-wide bakes."""
    if cfg.tile_scope == "per_block":
        return _load_block_assets(map_name, objects_for_map, cfg.cell_size_m)
    return _load_city_assets(
        map_name, objects_for_map, cfg.cell_size_m, cfg.observation_backend
    )


def _load_episode_graph(
    stem: str,
    cfg: "RunConfig",
    assets: BlockAssets,
    map_name: str,
):
    """Load the ObjectGraph for the episode.

    In per_block scope this is just ``load_graph(<block>)``. In city scope the
    monolithic city graph is preferred; setting
    ``SEARCH_CITYNAV_GRAPH_MODE=concat`` switches to merging the per-block
    graphs at runtime via ``worlds.sws.graph.io.concat_graphs`` (cheaper
    memory hit when the city bake is huge, e.g. cambridge_graph.npz).
    """
    if cfg.tile_scope == "per_block":
        return load_graph(stem)

    if os.environ.get("SEARCH_CITYNAV_GRAPH_MODE") == "concat":
        from worlds.sws.graph.io import concat_graphs

        city = _city_root_from_map_name(map_name)
        meta_path = Path(f"{tile_stem(city)}_meta.json")
        meta = json.loads(meta_path.read_text())
        block_graphs = []
        for block in meta.get("blocks", []):
            try:
                block_graphs.append(load_graph(tile_stem(block)))
            except FileNotFoundError:
                log.warning("  %s: skipping concat (graph missing)", block)
        if not block_graphs:
            raise FileNotFoundError(
                f"No per-block graphs found under {city}; cannot concat"
            )
        log.info("concatenating %d block graphs for %s", len(block_graphs), city)
        return concat_graphs(block_graphs)

    return load_graph(stem)


# ---------------------------------------------------------------------------
# Detection → graph + evidence
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Perception factory
# ---------------------------------------------------------------------------


def _build_concept_provider(cfg: RunConfig) -> ReasonerUnionConceptProvider:
    """Build the per-frame SAM concept provider.

    The reasoners drive SAM 3.1's class set: the runner pushes the
    canonicalized concept union of every active reasoner thread into the
    provider via ``set_concepts`` after each compile turn (see the
    ``result["sam_concepts_union"]`` wiring in the step loop). The provider
    returns an empty list before the first compile finishes;
    ``SamDetectClient.detect`` short-circuits on empty concepts so that
    frame produces no detections, which is the correct behaviour during the
    cold-start window.
    """
    del cfg
    return ReasonerUnionConceptProvider()


def _make_perception(cfg: RunConfig, objects_for_map: list) -> PerceptionAdapter | None:
    """Build the SAM 3.1 detect client for this run, or the gt_perfect
    perfect sensor over this map's CityRefer objects.

    ``cfg.sam`` is the YAML block verbatim, minus ``color_palette``, which
    names a module-global calibration rather than a per-client field: the
    detection path and the prior-percept enrichment path both read the
    active palette, so it is activated here for the process, under either
    tier, so the two arms differ by the sensor alone.
    """
    if cfg.perception == "none":
        return None
    if cfg.perception not in ("sam", "gt_perfect"):
        raise ValueError(
            f"Unknown perception backend {cfg.perception!r}; this build "
            "ships 'sam' (plus 'gt_perfect' as a diagnostic, and 'none')."
        )
    sam_kwargs = dict(cfg.sam)
    set_color_palette(sam_kwargs.pop("color_palette", None))
    if cfg.perception == "gt_perfect":
        from worlds.bench.perception_adapter import (
            citynav_to_gt_perfect_objects,
            load_gt_color_table,
        )
        from worlds.perception.synthetic import GTPerfectPerception

        knobs = dict(cfg.gt_perfect)
        map_name = objects_for_map[0].map_name if objects_for_map else ""
        table = load_gt_color_table(knobs.pop("color_table_path", None), map_name)
        return GTPerfectPerception(
            objects=citynav_to_gt_perfect_objects(objects_for_map, table), **knobs
        )
    return SamDetectClient(
        concept_provider=_build_concept_provider(cfg),
        **sam_kwargs,
    )


# ---------------------------------------------------------------------------
# Step function
# ---------------------------------------------------------------------------




def _stop_observations_from_tour(*, cursor: int) -> list[dict]:
    """Read this stop's observations list from the latest tour.json.

    Returns the list of observation dicts (in tour.json shape) for the
    cursor-th stop. Empty list when the file is absent, the cursor is
    out of range, or the stop has no observations.
    """
    workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
    if not workdir_env:
        return []
    try:
        from pathlib import Path as _Path

        compile_dir = _Path(workdir_env) / "compile"
        if not compile_dir.is_dir():
            return []
        turn_dirs = sorted(compile_dir.glob("turn_*"), reverse=True)
        for turn_dir in turn_dirs:
            tour_path = turn_dir / "tour.json"
            if not tour_path.is_file():
                continue
            payload = json.loads(tour_path.read_text())
            stops = payload.get("stops") or []
            if 0 <= cursor < len(stops):
                stop = stops[cursor]
                if isinstance(stop, dict):
                    observations = stop.get("observations") or []
                    return [o for o in observations if isinstance(o, dict)]
            break
    except Exception:
        log.debug("tour.json observation lookup failed", exc_info=True)
    return []


def _apply_judge_extension(
    *,
    search_loop,
    feature_tour: "FeatureTour",
    viewpoints: list,
    bounds_tuple: tuple[float, float, float, float],
    cell_size_m: float,
) -> tuple[float, float] | None:
    """Append judge ``request_second_pass`` revisit stops to the tour.

    The cross-reasoner judge emits ``viewpoints_to_revisit``, a list of
    dicts each naming a ``target_fid`` (alias ``fid``) to fly back over.
    Each named feature is resolved to its world centroid on the search
    loop's runtime graph (the same ``grid_to_world_xy`` projection the
    preflight tour uses) and appended to ``feature_tour.viewpoints`` as a
    fresh ``TourViewpoint``. Optional ``altitude_m`` / ``heading_deg``
    hints on the revisit dict carry through; otherwise the stop inherits
    the held pose at flight time.

    Returns the world xy of the last appended viewpoint, or ``None`` when
    no requested viewpoint resolved to a graph node (the caller then
    falls through to the post-loop forced commit).
    """
    if not viewpoints:
        return None

    from worlds.search.reasoning.catalogue import grid_to_world_xy

    rg = getattr(search_loop, "runtime_graph", None)
    if rg is None:
        state_obj = getattr(search_loop, "state", None)
        rg = getattr(state_obj, "runtime_graph", None)
    nodes = getattr(rg, "nodes", None)
    if not isinstance(nodes, dict):
        log.warning(
            "judge extension: runtime graph has no .nodes dict; no stops added"
        )
        return None

    added_xy: tuple[float, float] | None = None
    for vp in viewpoints:
        if not isinstance(vp, dict):
            continue
        fid_raw = vp.get("target_fid") or vp.get("fid")
        if not isinstance(fid_raw, str) or not fid_raw.strip():
            continue
        fid = fid_raw.strip()
        node = nodes.get(fid)
        if node is None:
            log.info("judge extension: %s not in runtime graph, skipping", fid)
            continue
        centroid = getattr(node, "centroid", None)
        if not isinstance(centroid, (list, tuple)) or len(centroid) != 2:
            log.info("judge extension: %s has no centroid, skipping", fid)
            continue
        try:
            gr = float(centroid[0])
            gc = float(centroid[1])
        except (TypeError, ValueError):
            continue
        x, y = grid_to_world_xy(gr, gc, bounds_tuple, float(cell_size_m))
        alt_raw = vp.get("altitude_m")
        try:
            alt_m = float(alt_raw) if alt_raw is not None else None
        except (TypeError, ValueError):
            alt_m = None
        hdg_raw = vp.get("heading_deg")
        try:
            hdg = float(hdg_raw) if hdg_raw is not None else None
        except (TypeError, ValueError):
            hdg = None
        feature_tour.viewpoints.append(
            TourViewpoint(
                fid=fid,
                xy=(x, y),
                prob=0.0,
                altitude_m=alt_m,
                heading_deg=hdg,
            )
        )
        added_xy = (x, y)

    return added_xy


#: Where a stop's wall goes, in the order the sweep spends it. One log line
#: per stop names each, and the episode row carries the sums under
#: ``metrics.phase_s`` so the speed table can say which phase the wall is.
_STOP_PHASES: tuple[str, ...] = ("render", "segment", "project", "fold", "examine")


def _compliant_parallel_sweep(
    *,
    cfg: RunConfig,
    state: "EpisodeState",
    assets: "BlockAssets",
    episode: "CityNavEpisode",
    tile_frame,
    perception,
    search_loop,
    feature_tour: "FeatureTour",
    flight_sim,
    t_start: float,
) -> dict[str, float]:
    """Phase A-D parallel COMPUTE sweep over the precomputed tour.

    Phase A renders + SAM-detects + paints belief one nadir frame per
    stop, serially. Phase C then fans out per-stop reasoner rounds, and
    the stops reach the reasoners in TOUR order; the prep/round primitives
    only overwrite
    ``reasoner_candidates`` so the parallel rounds don't race. Phase D
    calls ``judge_tour_end`` to produce the commit (on
    ``state.belief_snapshot.confirmed_target_xy``).

    Compute only: no trajectory is recorded here. The caller runs
    ``_synthesize_compliant_trajectory`` afterward to replay the
    determined immutable tour + committed descent as a deterministic
    discrete 6-action flight. Returns the per-episode phase sums
    (``_STOP_PHASES`` -> seconds).
    """
    import concurrent.futures as _cf

    workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
    sweep_t0 = time.perf_counter()
    # Per-stop phase seconds, keyed by tour cursor. The phases are batched
    # across stops (A2 renders every stop, then A3 segments every stop),
    # so each is a named accumulator rather than a mark on one clock.
    phase_by_stop: dict[int, dict[str, float]] = {}

    def _spent(cursor: int, phase: str, t0: float) -> None:
        acc = phase_by_stop.setdefault(cursor, dict.fromkeys(_STOP_PHASES, 0.0))
        acc[phase] += time.perf_counter() - t0

    from worlds.perception.ortho.ground_level import GROUND_LEVEL as _GL

    _ground_z = float(_GL.get(episode.map_name, 0.0))

    import urllib.error as _urllib_error

    try:
        import requests as _requests  # type: ignore[import-not-found]

        _RenderHTTPError = (_urllib_error.HTTPError, _requests.HTTPError)
    except ImportError:
        _RenderHTTPError = (_urllib_error.HTTPError,)

    # Outer extension loop. Round 0 walks the original pre-flight tour.
    # When the cross-reasoner judge emits ``request_second_pass``,
    # ``_apply_judge_extension`` appends new viewpoints to
    # ``feature_tour.viewpoints``; the next round runs Phase A→D over the
    # appended slice only. Per-rid reasoner transcripts persist on the
    # engine across rounds, so accumulated evidence carries forward
    # without re-feeding old stops (the per-stop idempotency guard on
    # ``advance_at_stop_reasoner_for_rid`` makes that a silent no-op anyway).
    # The judge's own counter at
    # ``search_loop._State.judge_extension_count`` is the hard cap:
    # once it reaches ``cfg.judge_max_extensions`` the next call's
    # xgrammar schema swaps to ``submit_final_target`` only and the
    # loop exits via the commit branch. The post-loop forced-commit
    # safety net later in the step-loop block stays as the catch-all
    # when no commit fires in-loop.
    viewpoints_consumed = 0
    frame_counter = 0
    round_idx = 0
    while True:
        round_t0 = time.perf_counter()
        current_total = len(feature_tour.viewpoints)
        new_vp_slice = list(
            enumerate(
                feature_tour.viewpoints[viewpoints_consumed:],
                start=viewpoints_consumed,
            )
        )
        if not new_vp_slice:
            log.warning(
                "quick-parallel round=%d: no flyable stops in slice; "
                "falling through to post-loop forced commit",
                round_idx,
            )
            break

        # A1 collect: walk the new tour slice, one nadir frame per stop,
        # set per-frame state side-effects (record_visit, teleport). No
        # render, no detect, no belief paint in this pass; render and
        # SAM both run as batched RPCs in A2/A3 against the triple list.
        triples: list[dict] = []
        for cursor, vp in new_vp_slice:
            feature_tour.cursor = int(cursor)
            new_xy = (float(vp.xy[0]), float(vp.xy[1]))
            if vp.altitude_m is not None:
                new_alt = float(vp.altitude_m)
            else:
                # Keep an unresolved stop at the held altitude (the
                # upstream band / the AGL cruise).
                new_alt = float(state.altitude_m)
            new_alt = float(
                min(max(new_alt, _ground_z + 1.0), float(cfg.altitude_cap_m))
            )
            new_heading = (
                float(vp.heading_deg)
                if vp.heading_deg is not None
                else float(state.heading_deg)
            )
            state.pose_xy = new_xy
            state.altitude_m = new_alt
            state.heading_deg = new_heading
            # The sweep only positions the sim so the batched render
            # captures the stop view; it does NOT record a trajectory.
            # _synthesize_compliant_trajectory rebuilds visited_xy from a
            # deterministic discrete-action replay after the sweep.
            _teleport_to(
                flight_sim,
                x=new_xy[0],
                y=new_xy[1],
                heading_deg=new_heading,
                altitude_m=new_alt,
            )

            triples.append(
                {
                    "cursor": cursor,
                    "pose_xy": new_xy,
                    "altitude_m": new_alt,
                    "yaw_deg": new_heading,
                    "step_idx": frame_counter,
                }
            )
            frame_counter += 1

        # A2 render: the ortho crop is local cv2 over a shared mmap of the
        # block's filled ortho (no render server), one crop per stop frame.
        # ``render_yaw`` decides what heading the frame is rendered at; the
        # triple's own heading stays on the pose either way, so the replay
        # and the geolocate corners are unaffected by the choice.
        t_render_start = time.perf_counter()
        obs_list: list = []
        for t in triples:
            t0 = time.perf_counter()
            obs_list.append(
                crop_observation(
                    assets.raster,
                    t["pose_xy"],
                    cfg.fov_m,
                    altitude_m=t["altitude_m"],
                    yaw_deg=(
                        0.0
                        if cfg.render_yaw == "north_up"
                        else float(t["yaw_deg"])
                    ),
                    rgbd_dir=CITYNAV_NATIVE_RGBD_DIR,
                    map_name=episode.map_name,
                    rgb_upscale_px=cfg.rgb_upscale_px,
                )
            )
            _spent(int(t["cursor"]), "render", t0)
        for obs in obs_list:
            if obs is not None:
                obs.tile = tile_frame
        t_render = time.perf_counter() - t_render_start
        log.info(
            "phase_a round=%d: ortho render n=%d render_yaw=%s wall=%.2fs",
            round_idx,
            len(triples),
            cfg.render_yaw,
            t_render,
        )

        # A3 SAM (sequential): one ``/segment`` call per frame. The client
        # fans the frame's SAHI tiles out across replicas inside that call,
        # so a frame already saturates the perception plane; batching frames
        # on top would only add encoder VRAM pressure.
        t_detect_start = time.perf_counter()
        detections_per_frame: list[list]
        if perception is not None:
            # Frames in this sweep are disjoint (different cursor positions,
            # different anchor targets, often far apart in teleport mode), so
            # ``detect()`` is stateless ``/segment``: no session, no
            # cross-worker contention on the SAM server. Object identity
            # across frames comes from the world-space tracker.
            detections_per_frame = []
            for obs, t in zip(obs_list, triples):
                t0 = time.perf_counter()
                detections_per_frame.append(
                    perception.detect(
                        obs, t["pose_xy"], instruction_hint=episode.description
                    )
                )
                _spent(int(t["cursor"]), "segment", t0)
        else:
            detections_per_frame = [[] for _ in obs_list]
        t_detect = time.perf_counter() - t_detect_start
        n_det_total = sum(len(d) for d in detections_per_frame)
        log.info(
            "phase_a round=%d: sequential detect n=%d wall=%.2fs total_dets=%d",
            round_idx,
            len(obs_list),
            t_detect,
            n_det_total,
        )

        # A4 per-frame paint: project masks, run search_loop.update_perception,
        # and append to ``captured``. This pass mutates _State and the
        # runtime graph in order, so it stays sequential.
        captured: list[dict] = []
        for triple, obs, detections in zip(triples, obs_list, detections_per_frame):
            step_idx = int(triple["step_idx"])
            state.step_idx = step_idx
            state.pose_xy = triple["pose_xy"]
            state.altitude_m = triple["altitude_m"]
            state.heading_deg = triple["yaw_deg"]

            tracked_projections: dict[int, object] = {}
            if obs is not None and obs.ortho_view_corners_xy is not None:
                t0 = time.perf_counter()
                tracked_projections = project_and_stamp_ortho_detections(
                    detections,
                    view_corners_xy=obs.ortho_view_corners_xy,
                    rgb=obs.rgb,
                    tile=tile_frame,
                )
                _spent(int(triple["cursor"]), "project", t0)

            if search_loop is not None:
                sensor_frames_rgb = (
                    [np.asarray(obs.rgb)]
                    if obs is not None and obs.rgb is not None
                    else None
                )
                # Return value (the step's detections) fed the deleted
                # per-step recorder; only the belief-paint side effects
                # matter now.
                t0 = time.perf_counter()
                search_loop.update_perception(
                    step_idx=step_idx,
                    pose_xy=state.pose_xy,
                    altitude_m=state.altitude_m,
                    heading_deg=state.heading_deg,
                    instruction=episode.description,
                    detections=detections,
                    projected_masks=tracked_projections,
                    bounds_xy_min=(
                        float(assets.bounds.x_min),
                        float(assets.bounds.y_min),
                    ),
                    cell_size_m=float(assets.cell_size_m),
                    grid_shape=tuple(assets.grid_shape),
                    sensor_frames_rgb=sensor_frames_rgb,
                    view_corners_by_wedge=(
                        [obs.ortho_view_corners_xy]
                        if obs is not None and obs.ortho_view_corners_xy is not None
                        else None
                    ),
                )
                _spent(int(triple["cursor"]), "fold", t0)
                state.belief_snapshot = search_loop.snapshot()

            # The captured frame drives Phase B/C bookkeeping only: the
            # producer counts frames per cursor and the round log counts
            # frames with detections.
            captured.append(
                {
                    "cursor": triple["cursor"],
                    "detections": list(detections),
                }
            )

        phase_a_s = time.perf_counter() - round_t0
        log.info(
            "quick-parallel Phase A round=%d done: %d frames over %d stops in %.1fs",
            round_idx,
            len(captured),
            len(new_vp_slice),
            phase_a_s,
        )

        # Each stop is graded against the frame Phase A perceived it under.
        frame_of_cursor = {int(t["cursor"]): int(t["step_idx"]) for t in triples}

        # ---- Phase B+C: greedy completion-ordered pipeline ----
        # Phase B (MLLM examiner) and Phase C (per-reasoner rounds)
        # are FUSED. MLLM work is dispatched in Hamiltonian/tour order
        # (``captured`` is built tour-stop-ordered at the A1 collect loop),
        # so completions skew tour-ordered run-to-run and the order stops are
        # appended to each reasoner's chat window stays roughly stable. But a
        # stop is handed to the reasoner agents the moment ITS MLLM
        # evidence is ready (greedy), not after a whole-Phase-B barrier: the
        # reasoner chains overlap the remaining MLLM/prep instead of waiting on
        # the slowest stop. Per-stop evidence visibility is therefore
        # prefix-in-completion-order (an intentional, SR-affecting change vs
        # the old full-table parallel path).
        #
        # PRODUCER (single thread): as each stop's MLLM frames all resolve,
        # run that stop's prep (verify_arrival + cross-pollination). Prep is
        # serialised HERE by being single-threaded, so ExaminerMemory /
        # cross_pollinate_records stay cumulative with no race. Append the
        # immutable StopPrep to ``ready`` in completion order.
        # CONSUMERS (one thread per alive rid): consume ``ready`` BY INDEX,
        # so every reasoner sees the SAME completion sequence
        # (cross-reasoner coherent). Each per-rid Reasoner chain stays
        # strictly sequential (its persistent-transcript invariant).
        phase_bc_t0 = time.perf_counter()
        if not hasattr(search_loop, "advance_at_stop_prep"):
            log.info("greedy C skipped: engine lacks advance_at_stop_prep")
        else:
            import threading as _threading

            try:
                alive_rids = sorted(search_loop.state.reasoner_alive_rids or set())
            except Exception:  # noqa: BLE001
                alive_rids = []

            ready: list[Any] = []  # StopPrep, completion order
            produced_cursors: list[int] = []
            results: dict[tuple[str, int], tuple[Any, str | None]] = {}
            results_lock = _threading.Lock()
            cv = _threading.Condition()
            producer_done = [False]

            remaining: dict[int, int] = {}
            for _f in captured:
                _cu = int(_f["cursor"])
                remaining[_cu] = remaining.get(_cu, 0) + 1

            def _produce_stop(c: int) -> None:
                vp_l = feature_tour.viewpoints[c]
                stop_obs = _stop_observations_from_tour(cursor=c)
                t0 = time.perf_counter()
                try:
                    prep = search_loop.advance_at_stop_prep(
                        stop_id=str(vp_l.fid),
                        pose_xy=(float(vp_l.xy[0]), float(vp_l.xy[1])),
                        alt_m=(
                            float(vp_l.altitude_m)
                            if vp_l.altitude_m is not None
                            else float(cfg.altitude_m)
                        ),
                        heading_deg=(
                            float(vp_l.heading_deg)
                            if vp_l.heading_deg is not None
                            else 0.0
                        ),
                        observations=stop_obs,
                        step_idx=int(c),
                        frame_idx=frame_of_cursor[int(c)],
                        operator_intel=episode.description,
                    )
                except Exception:  # noqa: BLE001
                    log.exception(
                        "greedy prep raised at stop %d (%s); skipping", c, vp_l.fid
                    )
                    return
                finally:
                    _spent(c, "examine", t0)
                    log.info(
                        "stop=%s %s",
                        vp_l.fid,
                        " ".join(
                            f"{k}={v:.2f}" for k, v in phase_by_stop[c].items()
                        ),
                    )
                with cv:
                    ready.append(prep)
                    produced_cursors.append(c)
                    cv.notify_all()

            def _producer() -> None:
                # No-frame stops on the new slice carry no MLLM evidence;
                # ready at t0, slice order (their prep takes the examiner
                # text path anyway). Old-slice stops from earlier rounds
                # are intentionally NOT re-prepped here; their evidence
                # already accumulated on _State and the per-stop
                # idempotency guard in advance_at_stop_reasoner_for_rid
                # would silently no-op them anyway.
                for c in range(viewpoints_consumed, current_total):
                    if c not in remaining:
                        _produce_stop(c)
                # TOUR ORDER. The stop feed used to run in the completion order
                # of a per-frame executor whose task was a no-op: every frame
                # carried anchor=None, so the per-leaf image Examiner it gated
                # never fired, and the only thing the executor produced was a
                # nondeterministic feed order. The Examiner that runs is
                # verify_arrival, one call per stop observation.
                for c in sorted(remaining):
                    _produce_stop(c)
                with cv:
                    producer_done[0] = True
                    cv.notify_all()

            def _consumer(rid: int) -> None:
                i = 0
                while True:
                    with cv:
                        while i >= len(ready) and not producer_done[0]:
                            cv.wait()
                        if i >= len(ready) and producer_done[0]:
                            return
                        prep = ready[i]
                    try:
                        reply, packet = search_loop.advance_at_stop_reasoner_for_rid(
                            rid=rid, prep_record=prep
                        )
                    except Exception:  # noqa: BLE001
                        log.exception(
                            "greedy reasoner round raised for h%d at %s; non-fatal",
                            rid,
                            prep.stop_id,
                        )
                        reply, packet = None, None
                    if not (reply is None and packet is None):
                        with results_lock:
                            results[(prep.stop_id, rid)] = (reply, packet)
                    i += 1

            # Pool size is immaterial: every task is the no-op above.
            ex_bc = _cf.ThreadPoolExecutor(
                max_workers=1 + max(1, len(alive_rids)),
                thread_name_prefix="quick-par-bc",
            )
            try:
                prod_fut = ex_bc.submit(_producer)
                cons_futs = [ex_bc.submit(_consumer, h) for h in alive_rids]
                all_futs = [prod_fut, *cons_futs]
                done, not_done = _cf.wait(
                    all_futs, timeout=float(cfg.stop_round_deadline_s)
                )
                for fut in done:
                    try:
                        fut.result()
                    except Exception:  # noqa: BLE001
                        log.exception("greedy C worker raised; non-fatal")
                if not_done:
                    log.warning(
                        "greedy B+C: %d workers did not finish within %.0fs; "
                        "proceeding with %d produced stops",
                        len(not_done),
                        float(cfg.stop_round_deadline_s),
                        len(ready),
                    )
                    for fut in not_done:
                        fut.cancel()
                    # Wake any consumer parked on cv so it observes the
                    # cancel and exits rather than blocking forever.
                    with cv:
                        producer_done[0] = True
                        cv.notify_all()
            finally:
                ex_bc.shutdown(wait=False, cancel_futures=True)

            n_with_dets = sum(1 for f in captured if (f.get("detections") or []))
            log.info(
                "greedy C round=%d done: %d stops produced, %d reasoners, "
                "%d frames in %.1fs (hyp_concurrent=%d, "
                "frames_with_detections=%d/%d, feed_order=%s)",
                round_idx,
                len(ready),
                len(alive_rids),
                len(captured),
                time.perf_counter() - phase_bc_t0,
                max(1, len(alive_rids)),
                n_with_dets,
                len(captured),
                produced_cursors,
            )
            if n_with_dets == 0 and captured:
                log.warning(
                    "every stop frame had n_det=0: SAM matched no concept to "
                    "any scene on this tour, so the Judge sees reasoner "
                    "record_evidence only. Check the Stage 1.5 concept union "
                    "against what SAM can segment in this tile."
                )

            # End-of-tour finalize: once per produced stop, in completion
            # order. Folds per-rid replies + bumps stop_round_seq.
            for prep in ready:
                sid = prep.stop_id
                replies_by_rid: dict[int, Any] = {}
                packets_by_rid: dict[int, str] = {}
                for rid in alive_rids:
                    cell = results.get((sid, rid))
                    if cell is None:
                        continue
                    reply, packet = cell
                    if packet is not None:
                        packets_by_rid[rid] = packet
                    if reply is not None:
                        replies_by_rid[rid] = reply
                try:
                    search_loop.advance_at_stop_finalize(
                        prep_record=prep,
                        alive_h=alive_rids,
                        replies_by_rid=replies_by_rid,
                        packets_by_rid=packets_by_rid,
                        workdir=workdir_env,
                    )
                except Exception:  # noqa: BLE001
                    log.exception("greedy finalize raised at %s; non-fatal", sid)

        phase_d_t0 = time.perf_counter()
        try:
            decision = search_loop.judge_tour_end(
                operator_intel=episode.description,
                workdir=workdir_env,
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("quick-parallel judge_tour_end raised: %s", exc)
            decision = None
        phase_d_s = time.perf_counter() - phase_d_t0

        if decision is None:
            log.warning(
                "quick-parallel Phase D round=%d: judge_tour_end returned "
                "None (%.1fs); falling through to post-loop forced commit",
                round_idx,
                phase_d_s,
            )
            break

        terminal = str(decision.get("terminal") or "").strip()
        if terminal in ("submit_final_target", "already_committed"):
            state.belief_snapshot = search_loop.snapshot()
            snap_force = state.belief_snapshot
            if snap_force is not None and snap_force.confirmed_target_xy is not None:
                # Phase D only produces the commit. The committed
                # confirmed_target_xy lives on state.belief_snapshot;
                # _synthesize_compliant_trajectory reads it and flies the
                # discrete descent to it. No pose pin / no force-terminate.
                log.info(
                    "quick-parallel Phase D round=%d commit (%s): fid=%s "
                    "centroid=%s (%.1fs)",
                    round_idx,
                    terminal,
                    getattr(snap_force, "locked_detection_id", "?"),
                    snap_force.confirmed_target_xy,
                    phase_d_s,
                )
            else:
                log.warning(
                    "quick-parallel Phase D round=%d: %s returned but "
                    "confirmed_target_xy is unset (%.1fs)",
                    round_idx,
                    terminal,
                    phase_d_s,
                )
            break

        if terminal != "request_second_pass":
            log.warning(
                "quick-parallel Phase D round=%d: unrecognised terminal %r; "
                "falling through to post-loop forced commit",
                round_idx,
                terminal,
            )
            break

        # request_second_pass: append new stops and loop. Infra exceptions
        # from _apply_judge_extension (CUDA OOM, pose / ingest server
        # outage, transient transport) propagate by design so the episode
        # is correctly re-queued by the bench infra-fault handler.
        pre_ext_len = len(feature_tour.viewpoints)
        ext_xy = _apply_judge_extension(
            search_loop=search_loop,
            feature_tour=feature_tour,
            viewpoints=decision.get("viewpoints_to_revisit") or [],
            bounds_tuple=(
                float(assets.bounds.x_min),
                float(assets.bounds.y_min),
                float(assets.bounds.x_max),
                float(assets.bounds.y_max),
            ),
            cell_size_m=float(assets.cell_size_m),
        )
        if ext_xy is None or len(feature_tour.viewpoints) <= pre_ext_len:
            log.warning(
                "quick-parallel round=%d: request_second_pass produced no "
                "flyable extension; falling through to post-loop forced commit",
                round_idx,
            )
            break
        log.info(
            "quick-parallel round=%d: request_second_pass added %d viewpoints "
            "(tour now %d total)",
            round_idx,
            len(feature_tour.viewpoints) - pre_ext_len,
            len(feature_tour.viewpoints),
        )
        viewpoints_consumed = pre_ext_len
        round_idx += 1

    phase_s = {
        k: round(sum(acc[k] for acc in phase_by_stop.values()), 3)
        for k in _STOP_PHASES
    }
    log.info(
        "quick-parallel: total sweep %.1fs over %d round(s); %d frames; %s",
        time.perf_counter() - sweep_t0,
        round_idx + 1,
        frame_counter,
        " ".join(f"{k}={v:.2f}" for k, v in phase_s.items()),
    )
    return phase_s


def _synthesize_compliant_trajectory(
    *,
    cfg: RunConfig,
    state: "EpisodeState",
    episode: "CityNavEpisode",
    feature_tour: "FeatureTour",
    start_pose_xyh: tuple[float, float, float],
    start_alt: float,
) -> int:
    """Deterministic discrete-action replay for compliant-parallel mode.

    The Phase A-D parallel sweep produces ONLY the immutable commit
    (``state.belief_snapshot.confirmed_target_xy`` /
    ``locked_detection_id``). The tour is immutable post pre-flight
    compile and perception ran only at tour-stop anchors, so the
    determined route + committed target are order-independent: replaying
    the determined immutable tour viewpoint order + the committed
    descent as a pure-kinematics discrete 6-action flight (no
    perception, no LLM) yields the genuine submittable
    ``state.visited_xy`` / ``pred_xy`` the serial-compliant path would
    have produced. ``eval.py`` then derives fully CityNav-compliant
    OSR/SPL/NE unchanged.

    The replay flies every stop the reasoner saw, in tour order, then the
    commit leg. Each leg is bounded by the full ``cfg.max_steps`` budget and
    nothing else: when the budget runs out mid-walk or mid-commit, the
    drone's final pose is wherever it stopped, and that pose is scored. The
    reasoner rounds and the Judge read imagery at every stop, so the commit
    is credited only after the flight that reached those stops; no stop is
    dropped to pay for the commit leg, and no leg is priced ahead of flying.

    Reuses the serial path's machinery (``DiscreteFlightSimulator`` +
    ``snap_to_actions`` via ``set_next_target``).

    Final-leg altitude policy. The leg from the last tour stop to the
    committed centroid (``descent_xy``) flies AT cruise altitude by
    default -- ``cfg.descend_to_land``
    defaults to ``False`` because the CityNav SR/NE protocol is 2D (xy
    only), so dropping altitude never changes ``pred_xy``'s xy and only
    burns 22-60 of the 100-action budget. The drone's final ``z`` is
    whatever the cruise leg left it at; the final pose ``state.pose_xy``
    is the only quantity scored. Set ``descend_to_land: true`` only for
    a benchmark variant that needs the drone to physically descend; do
    NOT enable it for paper-comparable runs.

    Returns the discrete step count.
    """
    tour_wps: list[tuple[float, float]] = []
    tour_alts: list[float] = []
    tour_fids: list[str] = []
    for vp in feature_tour.viewpoints:
        tour_wps.append((float(vp.xy[0]), float(vp.xy[1])))
        tour_alts.append(
            float(vp.altitude_m) if vp.altitude_m is not None else float(cfg.altitude_m)
        )
        tour_fids.append(str(vp.fid))

    snap = state.belief_snapshot
    descent_xy = None
    if snap is not None:
        committed = getattr(snap, "committed_descent_xy", None)
        confirmed = getattr(snap, "confirmed_target_xy", None)
        descent_xy = committed or confirmed
    if descent_xy is not None:
        descent_xy = (float(descent_xy[0]), float(descent_xy[1]))

    max_frames = int(cfg.max_steps)
    # How close counts as arrived, read off the flight model rather than
    # restated.
    snap_xy_tol_m = float(cfg.flight_model.arrival_tol_m)

    synth_sim = DiscreteFlightSimulator(
        waypoints=[],
        cfg=cfg.flight_model,
        start_pose=start_pose_xyh,
        start_altitude_m=float(start_alt),
    )
    state.visited_xy = []
    state.pose_xy = (float(start_pose_xyh[0]), float(start_pose_xyh[1]))
    state.heading_deg = float(start_pose_xyh[2])
    state.altitude_m = float(start_alt)
    steps = 0

    def _drain() -> None:
        """Fly out the queued actions until the budget is spent."""
        nonlocal steps
        while steps < max_frames and synth_sim.has_pending_target():
            fp = next(synth_sim)
            if fp.frame_idx >= max_frames:
                break
            state.pose_xy = (float(fp.x), float(fp.y))
            state.heading_deg = float(fp.heading_deg)
            if fp.altitude_m is not None:
                state.altitude_m = float(fp.altitude_m)
            state.record_visit()
            steps = fp.frame_idx + 1

    def _short_of(target_xy: tuple[float, float]) -> float:
        return math.hypot(
            float(state.pose_xy[0]) - target_xy[0],
            float(state.pose_xy[1]) - target_xy[1],
        )

    def _drive_to(target_xy: tuple[float, float], *, altitude_m: float) -> bool:
        """Fly to one point, re-snapping from the pose actually reached, until
        the drone is within one arrival tolerance of it, the snap yields no
        progress, or the budget is spent. A stop already under the drone still
        snaps once, so its altitude leg is flown and paid for: a tour can
        revisit one xy at two altitudes. Returns True on arrival."""
        while steps < max_frames:
            synth_sim.set_next_target(target_xy, altitude_m=altitude_m)
            if not synth_sim.has_pending_target():
                break  # the snap yields no actions: already there, at altitude
            before = steps
            _drain()
            if steps == before or _short_of(target_xy) <= snap_xy_tol_m:
                break  # no progress from here, or arrived
        return _short_of(target_xy) <= snap_xy_tol_m

    stops_reached = 0
    for wp, alt in zip(tour_wps, tour_alts):
        if steps >= max_frames:
            break  # a stop the walk never starts is not reached
        if _drive_to(wp, altitude_m=alt):
            stops_reached += 1

    commit_reached = False
    if descent_xy is not None:
        # SR is 2D: traverse to the committed centroid, but only drop to
        # landing altitude when descend_to_land is set. Otherwise stay at
        # cruise (no vertical budget spent for zero scoring benefit).
        commit_alt = (
            float(cfg.landing_altitude_m)
            if cfg.descend_to_land
            else float(state.altitude_m)
        )
        # Final-approach overshoot, always. The approach stops anywhere within
        # one arrival tolerance SHORT of the target, which biases every
        # achieved position away from the commit and loses the knife edge at
        # NE just past the radius. Aiming one tolerance PAST the commit centers
        # the achieved position on it.
        final_target = descent_xy
        dx = descent_xy[0] - float(state.pose_xy[0])
        dy = descent_xy[1] - float(state.pose_xy[1])
        dist = math.hypot(dx, dy)
        if dist > snap_xy_tol_m + 0.5:
            final_target = (
                descent_xy[0] + snap_xy_tol_m * dx / dist,
                descent_xy[1] + snap_xy_tol_m * dy / dist,
            )
        commit_reached = _drive_to(final_target, altitude_m=commit_alt)

    short_m = _short_of(descent_xy) if descent_xy is not None else float("nan")
    if stops_reached < len(tour_wps):
        log.warning(
            "replay budget: the walk reached %d/%d stops in %d/%d steps; the "
            "drone stands %.1f m short of the commit %s",
            stops_reached, len(tour_wps), steps, max_frames, short_m, descent_xy,
        )
    if descent_xy is not None and not commit_reached:
        log.warning(
            "replay budget: the commit leg ended %.1f m short of the commit %s "
            "at step %d/%d (%d/%d stops reached)",
            short_m, descent_xy, steps, max_frames, stops_reached, len(tour_wps),
        )

    pred_xy = (float(state.pose_xy[0]), float(state.pose_xy[1]))
    log.info(
        "COMPLIANT-PARALLEL trajectory (discrete 6-action): %d tour stops %s "
        "descent=%s frames=%d pred_xy=%s (budget=%d)",
        len(tour_fids),
        tour_fids,
        descent_xy,
        steps,
        pred_xy,
        int(max_frames),
    )

    workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
    if workdir_env:
        try:
            run_dir = Path(workdir_env) / "run"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "compliant_trajectory.json").write_text(
                json.dumps(
                    {
                        "episode_id": episode.episode_id,
                        "tour_fids": tour_fids,
                        "tour_xy": tour_wps,
                        "tour_alts": tour_alts,
                        "descent_xy": descent_xy,
                        "n_steps": steps,
                        "pred_xy": list(pred_xy),
                        "max_steps": int(cfg.max_steps),
                        # How far the budget carried the flight: the stops the
                        # walk arrived at within ``arrival_tol_m`` (a stop it
                        # never started is not reached), and whether the commit
                        # leg arrived at its aim point, one tolerance past the
                        # commit. False with no commit to fly to.
                        "stops_reached": int(stops_reached),
                        "commit_reached": bool(commit_reached),
                    },
                    indent=2,
                )
            )
        except OSError as exc:
            log.warning("compliant_trajectory.json write failed: %s", exc)

    return steps


def _build_provisional_rec(
    *,
    episode: CityNavEpisode,
    cfg: RunConfig,
    snap,
    feature_tour: "FeatureTour | None",
    start_xy: tuple[float, float],
) -> dict:
    """A scored, never-None pre-flight prediction row.

    Written to ``episode.json`` right after pre-flight compile so a
    mid-flight crash (Slurm cgroup SIGKILL) still leaves the compiler's
    best pre-flight binding on disk instead of nothing. The bench prefers
    a committed row over this one (``_find_prediction``) and accepts it
    only when retries are exhausted (``run_one``), so it is a last-resort
    floor, not the normal scoring path. ``pred_xy`` is the best available
    pre-flight target: the engine's bound centroid if one exists, else the
    first tour stop, else the start pose. The row carries ``provisional:
    true`` so it is auditable and never confused with a flown result.
    """
    binding_xy: tuple[float, float] = (float(start_xy[0]), float(start_xy[1]))
    confirmed = getattr(snap, "confirmed_target_xy", None) if snap is not None else None
    committed = (
        getattr(snap, "committed_descent_xy", None) if snap is not None else None
    )
    if confirmed is not None:
        binding_xy = (float(confirmed[0]), float(confirmed[1]))
    elif committed is not None:
        binding_xy = (float(committed[0]), float(committed[1]))
    elif feature_tour is not None and feature_tour.viewpoints:
        vp0 = feature_tour.viewpoints[0]
        binding_xy = (float(vp0.xy[0]), float(vp0.xy[1]))

    if cfg.observation_backend == "ortho":
        from worlds.bench.eval import score_goal_prediction_citynav_native

        scores = score_goal_prediction_citynav_native(
            final_pos_xy=binding_xy,
            pred_xy=binding_xy,
            target_xy=episode.target_xy,
            pos_trajectory=[(float(start_xy[0]), float(start_xy[1])), binding_xy],
            pred_trajectory=[binding_xy],
            success_dist_m=cfg.success_radius_m,
        )
    else:
        scores = score_goal_prediction(
            pred_xy=binding_xy,
            target_xy=episode.target_xy,
            start_xy=episode.start_xy,
            success_radius_m=cfg.success_radius_m,
            agent_trajectory=[],
            demo_trajectory=[],
        )
    scores["referent_bucket"] = classify_referent(episode.description)
    scores["steps_taken"] = 0
    scores["compile_s"] = 0.0
    scores["phase_s"] = dict.fromkeys(_STOP_PHASES, 0.0)
    scores["detected_nodes"] = 0
    scores["commit_step"] = None
    scores["commit_fired"] = False
    scores["terminate_step"] = None
    return {
        "episode_id": episode.episode_id,
        "map_name": episode.map_name,
        "description": episode.description,
        "start_xy": list(episode.start_xy),
        "target_xy": list(episode.target_xy),
        "pred_xy": list(binding_xy),
        "final_pos_xy": list(binding_xy),
        "visited_xy": [],
        "compliant_parallel": bool(cfg.compliant_parallel),
        "provisional": True,
        "metrics": scores,
        "llm_usage": _episode_usage(),
    }





# ---------------------------------------------------------------------------
# Per-episode driver (_run_episode)
# ---------------------------------------------------------------------------


def _sample_start_altitude(cfg: RunConfig, episode: CityNavEpisode) -> tuple[float, float | None]:
    """The episode's start altitude and the block's ground datum.

    One function for every method the seam runs, so a baseline flies the
    same seeded 100-150 m band the headline arm does; the manifest's
    comparability class stands on it.
    """
    # Start altitude. ``cfg.altitude_m`` is the pre-band default; the
    # ortho profile below samples the upstream
    # 100-150 m band (paper SS3.2) per episode, deterministic (seeded by
    # episode_id) so a run is reproducible and parallel-safe.
    start_alt_m = float(cfg.altitude_m)
    # Per-block upstream ground datum, threaded to the orthographic
    # viewpoint picker so it sizes the view square from the same scalar
    # the crop uses (``side = 2 * (alt - ground)``) instead of any
    # per-object height prior. ``None`` off the ortho path.
    ortho_ground_z_m: float | None = None
    if cfg.observation_backend == "ortho":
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
        # The sensor the episode flew, in one line: the manifest stamps the
        # same three values, and a log with no sensor line is a run whose
        # frames nobody can reconstruct.
        log.info(
            "  ortho sensor: model_input=%s px render_yaw=%s sensor=%s",
            cfg.rgb_upscale_px,
            cfg.render_yaw,
            cfg.sensor,
        )
    return start_alt_m, ortho_ground_z_m


def _finish_episode(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    state: EpisodeState,
    steps_taken: int,
    phase_s: dict,
    compile_s: float,
) -> dict:
    """Score the flown episode and build its row.

    Shared by every method the seam runs: the replay pose, the commit, the
    ring, and the row keys are the harness's, so a baseline's row is the
    headline arm's row with a different policy behind it.
    """
    snap = state.belief_snapshot
    target_xy_world = (float(episode.target_xy[0]), float(episode.target_xy[1]))
    visited_dists = [
        math.hypot(float(p[0]) - target_xy_world[0], float(p[1]) - target_xy_world[1])
        for p in state.visited_xy
    ]
    min_dist_to_target = min(visited_dists) if visited_dists else float("inf")
    frames_within_R20 = sum(1 for d in visited_dists if d <= 20.0)
    frames_within_R200 = sum(1 for d in visited_dists if d <= 200.0)
    commit_step_for_log = snap.lock_step if snap is not None else None
    log.info(
        "EPISODE-END SA: episode=%s commit_step=%s commit_pose=%s "
        "min_dist_to_target=%.1fm frames_within_R20=%d frames_within_R200=%d "
        "frames_total=%d",
        episode.episode_id,
        str(commit_step_for_log),
        str((round(state.pose_xy[0], 1), round(state.pose_xy[1], 1)))
        if commit_step_for_log is not None
        else "None",
        min_dist_to_target,
        frames_within_R20,
        frames_within_R200,
        len(visited_dists),
    )

    # CityNav-compliant: pred_xy is the drone's actual pose at the
    # ``stop`` action, wherever the discrete-action trajectory
    # (compliant-parallel synthesis) physically left the drone. Success
    # is measured at the agent's stop pose exactly as the CityNav paper
    # specifies.
    pred_xy = state.pose_xy

    # CityNav's *_pred_to_goal family scores the model's PREDICTED GOAL =
    # the committed target (snap.confirmed_target_xy), distinct from the
    # drone's final stop pose (``pred_xy`` above). The record carries both:
    # ``pred_xy`` is the commit and ``final_pos_xy`` is the stop pose, so
    # dist(record.pred_xy, target) == metrics.ne_pred_to_goal holds.
    final_pos_xy = pred_xy
    _pred_goal_xy = (
        (float(snap.confirmed_target_xy[0]), float(snap.confirmed_target_xy[1]))
        if snap is not None and snap.confirmed_target_xy is not None
        else final_pos_xy
    )
    record_pred_xy = final_pos_xy

    agent_traj = [(float(p[0]), float(p[1])) for p in state.visited_xy]
    if cfg.observation_backend == "ortho":
        # Upstream gsamllavanav/evaluate.py parity: 2D NE/SR/OSR with
        # both pos_to_goal (final agent pose) and pred_to_goal
        # (committed predicted target) families; no SPL upstream.
        from worlds.bench.eval import score_goal_prediction_citynav_native

        scores = score_goal_prediction_citynav_native(
            final_pos_xy=final_pos_xy,
            pred_xy=_pred_goal_xy,
            target_xy=episode.target_xy,
            pos_trajectory=agent_traj,
            pred_trajectory=[_pred_goal_xy],
            success_dist_m=cfg.success_radius_m,
        )
        # The record's pred_xy is the committed target (the predicted goal
        # ne_pred/sr_pred are scored from), not the stop pose.
        record_pred_xy = _pred_goal_xy
        _ne_pred = scores.get("ne_pred_to_goal")
        if _ne_pred is not None:
            _inv = math.hypot(
                record_pred_xy[0] - episode.target_xy[0],
                record_pred_xy[1] - episode.target_xy[1],
            )
            if abs(_inv - _ne_pred) > 0.5:
                log.error(
                    "pred_xy invariant violated for %s: "
                    "dist(pred_xy,target)=%.2f != ne_pred_to_goal=%.2f",
                    episode.episode_id,
                    _inv,
                    _ne_pred,
                )
    scores["referent_bucket"] = classify_referent(episode.description)
    scores["steps_taken"] = steps_taken
    scores["compile_s"] = round(compile_s, 2)
    scores["phase_s"] = phase_s
    scores["detected_nodes"] = sum(
        1 for n in state.graph.nodes.values() if n.provenance == "detected"
    )
    # commit_step: scout-fired step (preserves longitudinal score
    # comparability with pre-refactor traces). terminate_step: when
    # landing actually completed.
    scores["commit_step"] = snap.lock_step if snap is not None else None
    scores["commit_fired"] = bool(snap is not None and snap.lock_step is not None)
    scores["terminate_step"] = snap.terminate_step if snap is not None else None
    scores["min_dist_to_target_m"] = round(min_dist_to_target, 1)
    scores["frames_within_R20"] = frames_within_R20
    scores["frames_within_R200"] = frames_within_R200

    rec: dict[str, Any] = {
        "episode_id": episode.episode_id,
        "map_name": episode.map_name,
        "description": episode.description,
        "start_xy": list(episode.start_xy),
        "target_xy": list(episode.target_xy),
        "pred_xy": list(record_pred_xy),
        "final_pos_xy": list(final_pos_xy),
        "visited_xy": [list(p) for p in state.visited_xy],
        "compliant_parallel": bool(cfg.compliant_parallel),
        "metrics": scores,
        "llm_usage": _episode_usage(clear=True),
    }

    return rec


def _run_episode(
    row: dict,
    compiler: WorldsCompiler | None,
    objects_by_map: dict,
    cfg: RunConfig,
    row_index: int | None = None,
    profile_enabled: bool = False,
    provisional_sink: Callable[[dict], None] | None = None,
) -> dict | None:
    episode = parse_episode(row, row_index=row_index)
    objs_for_map = objects_by_map.get(episode.map_name, [])
    if not objs_for_map:
        log.warning("  skip %s: no CityRefer objects", episode.episode_id)
        return None

    with _COLD_PROFILE.phase("episode:assets_load"):
        assets = _load_episode_assets(episode.map_name, objs_for_map, cfg)
    graph_stem = (
        tile_stem(episode.map_name)
        if cfg.tile_scope == "per_block"
        else tile_stem(_city_root_from_map_name(episode.map_name))
    )
    log.info(
        "tile_scope=%s tile_stem=%s map_name=%s",
        cfg.tile_scope,
        graph_stem,
        episode.map_name,
    )
    with _COLD_PROFILE.phase("episode:graph_load"):
        # The bake ships every block's graph; a missing one fails loud
        # rather than rebuilding edges on a bench worker with no GPU.
        graph = _load_episode_graph(graph_stem, cfg, assets, episode.map_name)

    # Attach a mask cache so runtime upserts produce the same
    # contains/overlaps/adjacent/None edge semantics as the tile bake.
    # Seeded from the per-tile features.json so prebake masks use their
    # precise cell lists; detected nodes extend the stack row by row.
    #
    # Resume path: try a co-located ``_mask_cache.npz`` sidecar first;
    # skips the ~400ms rebuild when the prebake graph hasn't moved under
    # it. Hash mismatch just warns and falls back to the in-process
    # rebuild.
    with _COLD_PROFILE.phase("episode:mask_cache"):
        loaded_cache = None
        if cfg.perception_resume_mask_cache:
            loaded_cache = load_mask_cache(
                tile_stem(episode.map_name),
                graph,
                expected_grid_shape=tuple(assets.grid_shape),
            )
        if loaded_cache is None:
            attach_mask_cache(graph, assets.grid_shape, features=assets.base_features)

    # Install the 0.5 m per-class heightmap on the graph so the 3D voxel
    # track matcher (``_find_track_3d``) can voxelize objects on demand. Lazy-bakes from the raw
    # SensatUrban PLY on first touch (~1 s/tile); subsequent runs load the
    # cached ``<stem>_classmap.npz`` from disk in milliseconds. Per-block
    # only: city scope needs a city-wide PLY union which the prebake
    # pipeline does not currently produce. Matcher falls back to the 2D
    # path under city scope.
    with _COLD_PROFILE.phase("episode:classmap_load"):
        if cfg.tile_scope == "per_block":
            try:
                from worlds.sws.graph.classmap import load_classmap

                # The classmap is read from its baked sidecar only. A bench
                # worker never builds one from the PLY: that is a bake step,
                # and the OSM bake ships no classmap, so the matcher runs 2D.
                graph.__dict__["_classmap"] = load_classmap(graph_stem, raw_ply_path=None)
                log.info("classmap installed for %s", graph_stem)
            except FileNotFoundError as exc:
                log.warning(
                    "classmap unavailable for %s (%s); matcher falls back to 2D",
                    graph_stem,
                    exc,
                )
            except Exception:
                log.exception(
                    "classmap install failed for %s; matcher 2D fallback", graph_stem
                )
        else:
            log.info(
                "classmap install skipped (tile_scope=%s); 3D matcher disabled",
                cfg.tile_scope,
            )

    start_xy = episode.start_xy
    start_alt_m, ortho_ground_z_m = _sample_start_altitude(cfg, episode)
    if cfg.policy != "worlds":
        # The seam: a baseline takes the loaded episode from here and hands
        # back the same row the scoring epilogue below would.
        from baselines.seam import run_baseline_episode

        return run_baseline_episode(
            cfg=cfg,
            episode=episode,
            assets=assets,
            graph=graph,
            start_alt_m=start_alt_m,
            ground_z_m=ortho_ground_z_m,
        )
    state = EpisodeState(
        pose_xy=start_xy,
        altitude_m=start_alt_m,
        graph=graph,
    )
    # Runtime observations accumulate in the SAME graph as prebaked nodes;
    # ``provenance`` is the only tag separating them. The belief engine
    # mutates ``graph`` in place via worlds.sws.graph.upsert_*; downstream
    # consumers that filter by provenance get the right detected subset.
    state.record_visit()

    grid_h, grid_w = assets.grid_shape
    world_state = WorldState(
        grid_domain=GridDomain(
            height=grid_h, width=grid_w, cell_size_m=float(assets.cell_size_m)
        ),
        scene=assets.scene,
        object_graph=graph,
    )

    with _COLD_PROFILE.phase("episode:perception_ctor"):
        perception = _make_perception(cfg, objs_for_map)
    # SAM 3.1 Video owns cross-frame identity: its memory bank assigns a
    # stable object_id per tracked masklet which the adapter forwards into
    # MapObject.track_id. Reset per episode so a fresh session starts here
    # and object ids do not bleed across episodes.
    if perception is not None and hasattr(perception, "reset"):
        perception.reset()

    # Build the belief engine. The compiler is injected (None disables
    # the compile path entirely; the engine still runs update_perception
    # / scout / paint / lock-refresh in that mode). The SAM concept
    # setter pushes the post-compile concept union back into a
    # SAM-style perception adapter; non-SAM adapters get a no-op.
    # ``sam_concept_freezer`` is invoked once after the pre-flight
    # compile finishes so the catalogue can't drift on subsequent
    # in-flight compile turns; see the freeze rationale on
    # ``ReasonerUnionConceptProvider``.
    sam_concept_setter = None
    sam_concept_freezer = None
    cp = getattr(perception, "concept_provider", None)
    if isinstance(cp, ReasonerUnionConceptProvider):
        sam_concept_setter = cp.set_concepts
        sam_concept_freezer = cp.freeze

    search_loop: SearchLoop | None = None
    if compiler is not None:
        with _COLD_PROFILE.phase("episode:engine_ctor"):
            engine_cfg = SearchLoopConfig.from_env()
            search_loop = SearchLoop(
                engine_cfg,
                world_state,
                tile_origin_xy=(assets.bounds.x_min, assets.bounds.y_min),
                tile_name=f"citynav::{assets.map_name}",
                base_features=assets.base_features,
                compiler=compiler,
                sam_concept_setter=sam_concept_setter,
                satellite_view=assets.satellite_view,
                observation_backend=cfg.observation_backend,
                ortho_ground_z_m=ortho_ground_z_m,
            )
        with _COLD_PROFILE.phase("episode:engine_start"):
            search_loop.start(prebake_graph=graph, runtime_graph=graph)
        # Expose the engine on the EpisodeState for _summarize_turn so
        # the unresolved-queue field on the per-turn log line can be
        # rendered without leaking autonomy state through the harness.
        state._engine_ref = search_loop

    tile_frame = TileFrame(
        x_min=float(assets.bounds.x_min),
        y_min=float(assets.bounds.y_min),
        cell_size_m=float(assets.cell_size_m),
        grid_shape=tuple(assets.grid_shape),
    )
    # Resolve the per-episode SensorSpec. Its ``description`` is patched
    # into the reasoner/scout system prompts by ``_build_compiler``; the
    # ortho observation itself is the nadir orthographic crop
    # and does not use the intrinsics.
    sensor = resolve_sensor(cfg.sensor) if cfg.sensor else None
    state.sensor_spec = sensor
    if search_loop is not None:
        search_loop.state.sensor_spec = sensor
    t_start = time.monotonic()

    steps_taken = 0

    # CityNav six-action contract (Lee et al. 2406.14240v3). Each
    # simulator tick consumes one of {move_forward 5 m, turn_left 30 deg,
    # turn_right 30 deg, ascend 2 m, descend 2 m, stop} so the trajectory
    # log is submittable; ``max_steps`` counts discrete actions emitted.
    # The tour planner starts with an empty waypoint list, hovers at
    # start_pose, and lets ``set_next_target`` push each tour stop.
    flight_sim: DiscreteFlightSimulator | None = None
    _synth_start_pose_xyh = (
        float(state.pose_xy[0]),
        float(state.pose_xy[1]),
        float(state.heading_deg),
    )
    _synth_start_alt = float(state.altitude_m)
    if cfg.flight_model is not None:
        flight_sim = DiscreteFlightSimulator(
            waypoints=[],
            cfg=cfg.flight_model,
            start_pose=_synth_start_pose_xyh,
            start_altitude_m=float(state.altitude_m),
        )
        # Engage dynamic mode immediately so the simulator hovers
        # rather than terminating on its first __next__ call. The
        # planner pushes the first target after turn 0's compile.
        flight_sim.set_next_target(
            (float(state.pose_xy[0]), float(state.pose_xy[1]))
        )

    # Compile thread pool: a single worker runs ``update_compile`` so the
    # main loop can keep walking the flight sim and writing step JSONs
    # while the LLM call resolves. The runtime gates submission via
    # ``SearchLoop.should_compile`` (operator-NL change); the engine's
    # ``_active_compile`` flag is defense-in-depth against an overlapping
    # worker-thread pass.
    def _drain_compile_result(turn_step: int, turn_result: CompileTurnResult | None):
        """Apply a completed compile to the run log.

        Mirrors the inline post-update_compile handling that ran when the
        gate was synchronous; called from both the per-frame drain and
        the post-loop shutdown drain.
        """
        if turn_result is None:
            return
        nonlocal_state = search_loop.snapshot()
        state.belief_snapshot = nonlocal_state
        log.info(
            "%s",
            _summarize_turn(
                step=turn_step,
                result=turn_result.raw,
                state=state,
                snapshot=nonlocal_state,
                target_xy=episode.target_xy,
                success_radius_m=cfg.success_radius_m,
                bounds=assets.bounds,
                cell_size_m=float(assets.cell_size_m),
            ),
        )

    # Pre-flight blocking compile. The flight sim hovers at spawn (dynamic
    # mode engaged above via set_next_target) until the first compile
    # finalises, so the drone never takes off into an uncompiled state.
    # Skipped when there is no search_loop (smoke configs) or when a
    # resume restore already populated ``state.last_intel_text``.
    if search_loop is not None and search_loop.state.last_intel_text is None:
        log.info("Pre-flight: running blocking initial compile before takeoff")
        _t_pre_start = time.perf_counter()
        search_loop.begin_turn(t_s=time.time())
        try:
            pre_result = search_loop.update_compile(
                step_idx=0,
                pose_xy=state.pose_xy,
                altitude_m=state.altitude_m,
                heading_deg=state.heading_deg,
                instruction=episode.description,
            )
        except CompileInfraError as exc:
            _workdir = os.environ.get("SEARCH_COMPILE_WORKDIR")
            _write_pre_flight_health(
                Path(_workdir) if _workdir else None,
                {
                    "kind": "preflight_compile",
                    "status": "infra_error",
                    "cause": exc.cause_tag,
                    "message": str(exc),
                },
            )
            log.error(
                "pre-flight compile FAILED on INFRASTRUCTURE "
                "(reason=%s); the reasoners were valid -- this is NOT a "
                "model/grounding miss. Aborting before takeoff. "
                "instruction=%r",
                exc.cause_tag,
                episode.description,
            )
            # Deterministic, greppable token for the bench accounting /
            # retry layer (same contract as the mid-flight OOM path):
            # this episode died on an INFRASTRUCTURE fault before
            # committing any prediction, so it must be EXCLUDED from SR
            # and fully RE-QUEUED, never recorded as a completed zero.
            log.error(
                "CITYNAV_EPISODE_OOM_ABORT episode_id=%s cause=%s",
                getattr(episode, "episode_id", "?"),
                exc.cause_tag,
            )
            return None
        except Exception as exc:
            log.error("pre-flight compile raised: %s", exc)
            pre_result = None
        _drain_compile_result(0, pre_result)
        log.info(
            "Pre-flight: initial compile done in %.1fs (belief_snapshot=%s)",
            time.perf_counter() - _t_pre_start,
            "ready" if state.belief_snapshot is not None else "none",
        )
        # Lock the SAM-video concept catalogue to whatever the pre-flight
        # compile produced. The SearchLoop has already pushed the
        # turn-0 union into the provider via ``sam_concept_setter``
        # inside ``update_compile``; freezing here makes any subsequent
        # in-flight compile turn (new operator intel) a no-op for the
        # video tracker. Frozen even when ``pre_result`` is None so a
        # crashed pre-flight can't be patched later by a stray turn.
        if sam_concept_freezer is not None:
            sam_concept_freezer()

        # Tour-has-at-least-one-stop gate. The synthesizer wrote
        # tour.json under ``compile/turn_NNNN/``; the executor reads
        # the same file below. If zero stops survived (every alive
        # reasoner produced no pose-resolvable observations, or
        # every reasoner was broken), abort before takeoff.
        workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
        preflight_tour = FeatureTour.from_tour_json(workdir_env)
        if not preflight_tour.viewpoints:
            pre_raw = pre_result.raw if pre_result is not None else {}
            ensemble = pre_raw.get("ensemble") or {}
            n_valid = int(ensemble.get("n_valid") or 0)
            alive = list(ensemble.get("alive_rids") or [])
            broken = list(ensemble.get("broken_rids") or [])
            if not alive and not broken:
                reason = "no_plans"
            elif alive:
                # Reasoners survived the broken filter but the
                # synthesizer produced zero stops -- every observation
                # failed pose resolution or had no grounded leaf.
                reason = "no_pose_resolvable_observations"
            else:
                reason = "all_reasoners_broken"
            _workdir = os.environ.get("SEARCH_COMPILE_WORKDIR")
            _write_pre_flight_health(
                Path(_workdir) if _workdir else None,
                {
                    "kind": "preflight_compile",
                    "status": "no_tour",
                    "cause": reason,
                    "n_valid": n_valid,
                    "alive_rids": alive,
                    "broken_rids": broken,
                },
            )
            log.error(
                "pre-flight compile produced no tour stops "
                "(reason=%s, n_valid=%d, alive_rids=%s, broken_rids=%s); "
                "aborting before takeoff (instruction=%r)",
                reason,
                n_valid,
                alive,
                broken,
                episode.description,
            )
            # No committed target (all reasoners broken / no resolvable
            # tour) means the drone never takes off. Record a scored
            # FAILURE (SR_pred=SR_pos=0, NE=start->target) instead of
            # returning None, so every completed episode carries metrics
            # and downstream scoring never has to treat a legitimate
            # no-commit failure as missing/None. Mirrors the failure path
            # in _a4_skip_runtime_finish.
            from worlds.bench.eval import (
                score_goal_prediction_citynav_native,
            )

            _pred_xy = (float(episode.start_xy[0]), float(episode.start_xy[1]))
            _pos_traj = [_pred_xy, _pred_xy]
            _scores = score_goal_prediction_citynav_native(
                final_pos_xy=_pred_xy,
                pred_xy=_pred_xy,
                target_xy=episode.target_xy,
                pos_trajectory=_pos_traj,
                pred_trajectory=[_pred_xy],
                success_dist_m=cfg.success_radius_m,
            )
            # No target was committed and the drone never flew: force the
            # success flags to 0 (start-near-target would otherwise score a
            # spurious hit) while keeping the honest NE = start->target.
            _scores["sr_pred_to_goal"] = 0
            _scores["sr_pos_to_goal"] = 0
            _scores["osr_pos_to_goal"] = 0
            _scores["osr_pred_to_goal"] = 0
            _scores["referent_bucket"] = classify_referent(episode.description)
            _scores["steps_taken"] = 0
            _scores["compile_s"] = 0.0
            _scores["phase_s"] = dict.fromkeys(_STOP_PHASES, 0.0)
            _scores["detected_nodes"] = 0
            _scores["commit_step"] = None
            _scores["commit_fired"] = False
            _scores["terminate_step"] = None
            _scores["min_dist_to_target_m"] = round(
                _scores.get("ne_pos_to_goal", 0.0), 1
            )
            _scores["frames_within_R20"] = 0
            _scores["frames_within_R200"] = 0
            _scores["no_tour_reason"] = reason
            return {
                "episode_id": episode.episode_id,
                "map_name": episode.map_name,
                "description": episode.description,
                "start_xy": list(episode.start_xy),
                "target_xy": list(episode.target_xy),
                "pred_xy": list(_pred_xy),
                "final_pos_xy": list(_pred_xy),
                "visited_xy": [list(p) for p in _pos_traj],
                "compliant_parallel": bool(cfg.compliant_parallel),
                "metrics": _scores,
            }

    # Follow-on operator intel (failure-targeted eval): a second operator
    # instruction after the pre-flight compile is changed intel, so
    # ``should_compile`` fires one more compile. The synthesizer rewrites
    # ``tour.json``, which the feature-tour build below reads, so the
    # compliant-parallel sweep flies the follow-on tour. No-op when
    # ``follow_on_text`` is unset.
    if (
        cfg.follow_on_text
        and search_loop is not None
        and search_loop.should_compile(cfg.follow_on_text)
    ):
        log.info(
            "Follow-on intel: recompiling on second operator turn: %r",
            cfg.follow_on_text,
        )
        _fo_step = int(search_loop.state.compile_seq)
        search_loop.begin_turn(t_s=time.time())
        try:
            fo_result = search_loop.update_compile_delta(
                step_idx=_fo_step,
                pose_xy=state.pose_xy,
                altitude_m=state.altitude_m,
                heading_deg=state.heading_deg,
                instruction=cfg.follow_on_text,
            )
        except CompileInfraError as exc:
            log.error(
                "CITYNAV_EPISODE_OOM_ABORT episode_id=%s follow_on compile "
                "FAILED on infrastructure: %s",
                getattr(episode, "episode_id", "?"),
                exc,
            )
            return None
        except Exception as exc:
            log.error("follow-on compile raised: %s", exc)
            fo_result = None
        _drain_compile_result(_fo_step, fo_result)
        state.belief_snapshot = search_loop.snapshot()
        log.info(
            "Follow-on intel: recompile done (belief_snapshot=%s)",
            "ready" if state.belief_snapshot is not None else "none",
        )

    # Build the feature tour once, now that preflight compile has
    # finalised the per-turn artefacts the tour reads from. The runtime
    # graph comes from the freshly-fused snapshot when present so
    # ingested ``detected_<N>`` references resolve; the prebake graph is
    # the fallback.
    feature_tour: FeatureTour | None = None
    if cfg.planner == "tour":
        # tour.json is the canonical artefact written by the synthesizer;
        # try it first. ``from_workdir`` (compile/turn_0000/candidates
        # + finalized/r*.json) is the fallback for a workdir that has no
        # tour.json.
        workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
        feature_tour = FeatureTour.from_tour_json(workdir_env)
        if not feature_tour.viewpoints:
            _tour_graph = state.graph
            if (
                state.belief_snapshot is not None
                and state.belief_snapshot.runtime_graph is not None
            ):
                _tour_graph = state.belief_snapshot.runtime_graph
            feature_tour = _build_feature_tour(
                runtime_graph=_tour_graph,
                bounds=assets.bounds,
                cell_size_m=float(assets.cell_size_m),
                start_xy=state.pose_xy,
                dedup_radius_m=float(cfg.tour_dedup_radius_m),
            )

    # Never-None floor: stream a scored provisional prediction (the
    # compiler's best pre-flight binding) before takeoff. If the runner is
    # SIGKILLed mid-flight (Slurm cgroup OOM), this row is what
    # the row carries instead of nothing; the real commit
    # appends a superseding row at episode end. Best-effort; a failure
    # here must never abort the flight.
    if provisional_sink is not None:
        try:
            provisional_sink(
                _build_provisional_rec(
                    episode=episode,
                    cfg=cfg,
                    snap=state.belief_snapshot,
                    feature_tour=feature_tour,
                    start_xy=state.pose_xy,
                )
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("provisional prediction write failed (non-fatal): %s", exc)

    # All cold-path setup is done. Dump the cold-start budget before the
    # step loop fires so the first scout fanout's wall-clock can be read
    # off runner.log timestamps independently. One-shot: subsequent
    # episodes in the same process no-op. The file lands next to the
    # dashboard workdir if SEARCH_COMPILE_WORKDIR is set; otherwise the
    # block is log-only.
    _cold_dump_dir = (
        Path(os.environ["SEARCH_COMPILE_WORKDIR"])
        if os.environ.get("SEARCH_COMPILE_WORKDIR")
        else None
    )
    _COLD_PROFILE.dump("cold_start_budget", _cold_dump_dir)

    # Compliant-parallel branch: Phase A
    # batched render+SAM, Phase B parallel MLLM examiner fan-out, Phase C
    # parallel per-stop reasoner rounds (advance_at_stop overwrites only
    # reasoner_candidates so the rounds are race-safe), Phase D one
    # judge_tour_end producing the commit. The sweep is COMPUTE
    # only; ``_synthesize_compliant_trajectory`` then rebuilds
    # ``visited_xy``/``pred_xy`` from a deterministic discrete-action
    # replay of the determined immutable tour + committed descent.
    _compliant_parallel_active = (
        bool(cfg.compliant_parallel)
        and cfg.planner == "tour"
        and feature_tour is not None
        and len(feature_tour.viewpoints) > 0
        and search_loop is not None
    )
    phase_s = dict.fromkeys(_STOP_PHASES, 0.0)
    if _compliant_parallel_active:
        phase_s = _compliant_parallel_sweep(
            cfg=cfg,
            state=state,
            assets=assets,
            episode=episode,
            tile_frame=tile_frame,
            perception=perception,
            search_loop=search_loop,
            feature_tour=feature_tour,
            flight_sim=flight_sim,
            t_start=t_start,
        )
        # The sweep produced only the immutable commit. Rebuild a
        # genuine submittable trajectory + pred_xy from a deterministic
        # discrete-action replay of the determined immutable tour +
        # committed descent (no perception, no LLM) so eval.py derives
        # fully CityNav-compliant OSR/SPL/NE.
        steps_taken = _synthesize_compliant_trajectory(
            cfg=cfg,
            state=state,
            episode=episode,
            feature_tour=feature_tour,
            start_pose_xyh=_synth_start_pose_xyh,
            start_alt=_synth_start_alt,
        )
        if not state.visited_xy:
            # Degenerate synth (tour stop already within snap tolerance
            # of the spawn): record the start pose so min-dist metrics
            # never see an empty trajectory (inf is not valid JSON).
            state.record_visit()
        # Post-flight cleanup below runs as normal.
    else:
        # Degenerate episode (empty tour / no live engine): nothing to
        # fly. Fall through with steps_taken = 0; the forced-choice net
        # below still commits a target so the episode scores a genuine
        # prediction at the start pose instead of crashing.
        log.warning(
            "compliant-parallel inactive (planner=%s tour_viewpoints=%d "
            "search_loop=%s): skipping flight; forced-choice commit only",
            cfg.planner,
            len(feature_tour.viewpoints) if feature_tour is not None else 0,
            "up" if search_loop is not None else "absent",
        )
        steps_taken = 0

    # Forced-choice safety net: when the sweep ended without a committed
    # target, bump the judge extension count past its cap so the call
    # uses the forced-commit tool surface and commits something. The
    # engine's degenerate fallback (forced pre-flight choice) reaches
    # into pre-flight bindings when the runtime archive is empty, so
    # every episode terminates with a chosen fid.
    if search_loop is not None and (
        state.belief_snapshot is None
        or state.belief_snapshot.confirmed_target_xy is None
    ):
        workdir = (
            os.environ.get("SEARCH_COMPILE_WORKDIR")
            or getattr(cfg, "workdir", None)
            or getattr(state, "workdir", None)
        )
        with search_loop._lock:
            max_ext = int(getattr(search_loop._cfg, "judge_max_extensions", 2))
            search_loop.state.judge_extension_count = max(
                search_loop.state.judge_extension_count, max_ext
            )
        try:
            decision = search_loop.judge_tour_end(
                operator_intel="",
                workdir=workdir,
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("forced post-loop judge_tour_end raised: %s", exc)
            decision = None
        if decision is not None:
            state.belief_snapshot = search_loop.snapshot()
            snap_force = state.belief_snapshot
            if snap_force is not None and snap_force.confirmed_target_xy is not None:
                log.info(
                    "post-loop forced choice: fid=%s centroid=%s pose_at_stop=%s",
                    getattr(snap_force, "locked_detection_id", "?"),
                    snap_force.confirmed_target_xy,
                    state.pose_xy,
                )

    if search_loop is not None:
        search_loop.shutdown()

    compile_s = time.monotonic() - t_start

    return _finish_episode(
        cfg=cfg,
        episode=episode,
        state=state,
        steps_taken=steps_taken,
        phase_s=phase_s,
        compile_s=compile_s,
    )






_STATUS_KEYS_FOR_SUMMARY = (
    "resolved",
    "substituted",
    "no_search",
    "no_match",
    "off_tile",
    "failed",
)


def _summarize_turn(
    *,
    step: int,
    result: dict,
    state: EpisodeState,
    snapshot: SearchSnapshot,
    target_xy: tuple[float, float],
    success_radius_m: float,
    bounds: WorldBounds,
    cell_size_m: float,
) -> str:
    """One-line per-turn summary for ``flight/turns.log``."""
    receipt = result.get("receipt") or {}
    clauses = receipt.get("clauses") or []
    by_status: dict[str, int] = {}
    for c in clauses:
        s = str((c or {}).get("status") or "unknown")
        by_status[s] = by_status.get(s, 0) + 1
    status_field = "/".join(
        f"{k}={by_status.get(k, 0)}" for k in _STATUS_KEYS_FOR_SUMMARY
    )

    dist_to_target = math.hypot(
        float(state.pose_xy[0]) - float(target_xy[0]),
        float(state.pose_xy[1]) - float(target_xy[1]),
    )

    queue_field = (
        "["
        + ", ".join(
            f"{e.anchor!r}->{'pending' if e.resolved_detected_id is None else e.resolved_detected_id}"
            for e in snapshot.unresolved_outstanding[:6]
        )
        + "]"
    )

    ensemble = result.get("ensemble") or {}
    alive_rids = list(ensemble.get("alive_rids") or [])
    broken_rids = list(ensemble.get("broken_rids") or [])
    n_hyp = int(ensemble.get("n_reasoners") or 0)
    target_noun = receipt.get("target_noun") or "?"
    llm_summary = (
        f"target={target_noun!r} reasoners={len(alive_rids)}/{n_hyp} "
        f"alive={alive_rids} broken={broken_rids}"
    )

    del success_radius_m, bounds, cell_size_m
    return (
        f"turn={step} dist_target={dist_to_target:.0f}m "
        f"commit_step={snapshot.lock_step} "
        f"locked_id={snapshot.locked_detection_id} "
        f"{status_field} runtime_queue={queue_field} "
        f"llm_decision={llm_summary}"
    )




# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

# Transient infrastructure faults that are NOT the algorithm's doing: a
# shared server (vLLM / SAM / FlightSim render) momentarily unreachable,
# 5xx, connection reset, or a read/connect timeout under contention. An
# episode that dies on one of these never got a fair run, so (like the
# OOM/ingest paths) it is excluded from the SR denominator and fully
# re-queued, not recorded as a completed grounding zero. A genuine
# algorithm bug (KeyError/assert/etc. in the worlds packages) is deliberately
# NOT matched here: that is the algorithm's failure and stays visible.
# HTTP-client modules that ONLY talk to the shared inference services
# (vLLM / SAM / FlightSim / ingest). An exception whose type lives in
# one of these is a transport fault to a shared server: infra, never
# the algorithm. Constrained to these modules on purpose: a bare
# builtin ``TimeoutError`` / ``ConnectionError`` / ``OSError`` can be
# raised by algorithm or file code for non-infra reasons, and
# misclassifying one as infra would silently drop a real CityNav
# failure and inflate SR. CityNav-compliant rule: algorithm fault =
# scored miss; only an external shared-server transport fault is
# excluded.
_HTTP_CLIENT_MODULES = ("httpx", "httpcore", "requests", "urllib3", "aiohttp")
_TRANSIENT_INFRA_MARKERS = (
    "Server disconnected",
    "Connection reset by peer",
    "Connection refused",
    "Remote end closed connection",
    "peer closed connection",
    "503 Service Unavailable",
    "502 Bad Gateway",
    "504 Gateway Timeout",
)
#: Exception TYPES a perception client raises when its whole plane is out. Named
#: rather than imported: the classifier must not pull the perception stack into
#: every module that catches an episode, and a client that renames its outage
#: class has renamed a contract. ``SamServerOutage`` is raised when a
#: whole-frame segment call finds no replica answering -- the segmenter died
#: under the episode, which is the cluster's weather, not the model's skill, so
#: the row is infra and the episode is re-queued rather than scored zero.
_TRANSIENT_INFRA_TYPES = ("SamServerOutage",)


def _exc_is_transient_infra(exc: BaseException) -> bool:
    """True iff a link in the chain is a transport fault to a shared inference
    server: its exception type comes from an HTTP-client module, it is a
    perception client's own outage type, or the message is an explicit
    server-transport phrase. CUDA-OOM is classified by its own predicate first.

    Deliberately strict: a generic builtin error is NOT infra, so a real
    algorithm failure is never excluded from SR."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        mod = (type(cur).__module__ or "").split(".", 1)[0]
        if (
            mod in _HTTP_CLIENT_MODULES
            or type(cur).__qualname__ in _TRANSIENT_INFRA_TYPES
            or any(m in str(cur) for m in _TRANSIENT_INFRA_MARKERS)
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _build_compiler(cfg: RunConfig) -> WorldsCompiler | None:
    """Construct the WorldsCompiler (sensor-patched system prompts).

    Extracted verbatim from the inline ctor so the persistent
    episode-server path builds an identical compiler. The active sensor
    description is patched into the parse-compile reasoner + scout system
    prompts so ``sam_concepts`` stays constrained to surfaces the rig
    can observe.
    """
    if cfg.policy != "worlds":
        # A baseline fills the seam itself; there is no compiler to build.
        return None
    _sensor = resolve_sensor(cfg.sensor) if cfg.sensor else None
    _sensor_description = _sensor.description if _sensor is not None else ""
    # A shell/.env LLM_MODEL is the wire id sent to the endpoint and wins over
    # the yaml served-model-name, matching the setdefault (env-wins) contract
    # every other knob uses (see _export_yaml_env) and the .env.example docs.
    # The yaml llm_model is the fallback served-model-name for keyless
    # self-hosted vLLM when LLM_MODEL is unset.
    model = os.environ.get("LLM_MODEL") or cfg.llm_model
    if model:
        return WorldsCompiler(
            model=model, sensor_description=_sensor_description
        )
    return WorldsCompiler(sensor_description=_sensor_description)


def _dispatch_one(
    *,
    row: dict,
    orig_idx: int,
    idx: int,
    total: int,
    compiler: WorldsCompiler | None,
    objects_by_map: dict,
    cfg: RunConfig,
    profile_enabled: bool,
    pred_fh,
    per_episode: list[dict],
) -> tuple[dict | None, bool]:
    """Run one episode and stream its result row, shared by the batch
    loop and the persistent episode server.

    Behaviour is byte-identical to the original inline batch-loop body:
    a per-episode exception is logged, the traceback is printed, the
    CUDA/CuPy-OOM token is emitted when applicable, and the episode is
    skipped (the original ``continue``). Returns ``(rec_or_None,
    failed_oom)``; the batch loop ignores the tuple (same effect as the
    old ``continue``), the server uses ``failed_oom`` to tear itself
    down so its next episode gets a fresh CUDA context.
    """
    failed_oom = False

    def _provisional_sink(rec_provisional: dict) -> None:
        # Stream the pre-flight floor row to the same sink
        # the committed row is written to. Flushed so a SIGKILL between
        # here and the commit still leaves it on disk.
        pred_fh.write(json.dumps(rec_provisional) + "\n")
        pred_fh.flush()

    try:
        rec = _run_episode(
            row,
            compiler,
            objects_by_map,
            cfg,
            row_index=orig_idx,
            profile_enabled=profile_enabled,
            provisional_sink=_provisional_sink,
        )
    except Exception as e:
        log.error("  fail row %d: %s", idx, e)
        traceback.print_exc(limit=30)
        if is_cuda_oom(e):
            # Deterministic, greppable token for the bench retry /
            # accounting layer: this episode died on a CUDA/CuPy
            # contention OOM before committing a prediction, so it is
            # an infra abort to retry + exclude from the SR-of-completed
            # denominator, not a genuine zero.
            try:
                _eid = parse_episode(row, row_index=orig_idx).episode_id
            except Exception:
                _eid = f"row{orig_idx}"
            log.error("CITYNAV_EPISODE_OOM_ABORT episode_id=%s", _eid)
            failed_oom = True
        elif _exc_is_transient_infra(e):
            # Transient shared-server / network fault: the reasoner or the
            # segmenter unreachable, a 5xx, a reset, a timeout under
            # contention. The algorithm never got a fair run, so the
            # bench excludes it from SR and re-queues it. Distinct
            # token for the audit; reuses failed_oom so the warm runner
            # respawns clean before the re-attempt.
            try:
                _eid = parse_episode(row, row_index=orig_idx).episode_id
            except Exception:
                _eid = f"row{orig_idx}"
            log.error(
                "CITYNAV_EPISODE_INFRA_ABORT episode_id=%s type=%s",
                _eid,
                type(e).__qualname__,
            )
            failed_oom = True
        return None, failed_oom
    if rec is None:
        return None, failed_oom
    per_episode.append(rec["metrics"])
    pred_fh.write(json.dumps(rec) + "\n")
    pred_fh.flush()
    m = rec["metrics"]
    log.info(
        "[%d/%d] %s NE=%.1f SR=%d steps=%d det=%d (%.1fs)",
        idx + 1,
        total,
        rec["episode_id"],
        m["NE"],
        m["SR"],
        m["steps_taken"],
        m["detected_nodes"],
        m["compile_s"],
    )
    return rec, failed_oom








