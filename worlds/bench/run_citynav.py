#!/usr/bin/env python3
"""Per-episode CityNav runner (the machinery behind ``worlds-bench``).

Per episode:
  1. Pre-flight compile: the reasoner ensemble grounds the instruction
     against the prebaked world-state graph and synthesizes one sensing
     tour (``tour.json``).
  2. Compliant-parallel sweep: Phase A renders the citynav_native nadir
     crop + runs SAM per tour stop and paints belief; Phase B fans out
     the per-leaf MLLM examiner; Phase C runs per-stop reasoner rounds;
     Phase D calls the tour-end judge to commit a target.
  3. ``_synthesize_compliant_trajectory`` replays the immutable tour +
     committed transit as a discrete 6-action flight under the CityNav
     ~100-action budget, yielding the submittable trajectory and
     ``pred_xy`` (the drone's stop pose) that eval.py scores.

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
from worlds.bench.metrics import classify_referent, score_episode
from worlds.bench.paths import CITYNAV_NATIVE_RGBD_DIR, raw_ply, rgbd_png, rgbd_tiff, tile_stem
from worlds.bench.feature_tour import (
    FeatureTour,
    TourViewpoint,
    from_env_workdir as _build_feature_tour,
)
from worlds.perception.base import DetectedObject, PerceptionAdapter
from worlds.perception.observation import (
    BlockObservation,
    crop_observation,
    crop_observation_batch,
    load_block_rasters,
)
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.perception.sam3_1_video_adapter import Sam3_1VideoConceptsAdapter
from worlds.perception.sensor_spec import resolve_sensor

from worlds.search import (
    WorldsCompiler,
    SearchLoop,
    SearchLoopConfig,
    SearchSnapshot,
    CompileTurnResult,
)
from worlds.search.parse_compile.errors import CompileInfraError
from worlds.search.world_state_ingest_client import IngestServerError
from worlds.bench.action_snap import Pose
from worlds.bench.adapter import CityNavEpisode, build_features, load_scene, paint_scene_from_objects, parse_episode
from worlds.bench.eval import WorldBounds
from worlds.sws import GridDomain, LabelMask, WorldState
from worlds.sws.graph import attach_mask_cache, load_graph
from worlds.sws.graph.mask_cache_io import load_mask_cache, save_mask_cache
from worlds.perception.geolocate import (
    TileFrame,
    project_mask_to_tile_cells_ortho,
)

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
    (worlds.search/CLAUDE.md: never warm on the tested instruction).
    Best-effort: connectivity was already proven by the ping, so any
    failure here is logged and swallowed rather than aborting the run.
    """
    import concurrent.futures

    import httpx

    try:
        from worlds.llm.sampling import thinking_sampling_kwargs
        from worlds.search.parse_compile.homework_packets import STAGE1_PLAN_SCHEMA
    except Exception as exc:
        log.warning("grammar/cudagraph warmup skipped (import failed: %s)", exc)
        return

    n = int(
        os.environ.get("SEARCH_N_LAUNCH") or os.environ.get("REASONER_COUNT") or 5
    )
    samp = thinking_sampling_kwargs(temperature=1.0)
    extra = samp.pop("extra_body", {})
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
        **extra,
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
    # plain text — no schema-grammar warm is needed.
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
        **extra,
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
    perception: str = "none"  # "none" | "synthetic"
    # "tour" | "static". YAML-authoritative (see _REQUIRED).
    planner: str = _REQUIRED  # type: ignore[assignment]
    # Step budget per episode. Under the strict CityNav action space
    # (5m forward / 30deg turn / 2m altitude) an episode needs hundreds
    # of discrete steps to walk to several tour stops and descend; 200
    # matches the GeoNav (arXiv 2504.09587) / HETT / CityNavAgent
    # community standard. YAML wins; this dataclass default is the
    # fallback only when no config supplies the key.
    max_steps: int = 200
    fov_m: float = _REQUIRED  # type: ignore[assignment]  # YAML-authoritative
    altitude_m: float = 50.0
    # Feature-tour planner knob. ``tour_dedup_radius_m`` collapses any
    # viewpoint within this distance of an earlier one (one observation
    # pass covers a tight cluster from altitude).
    tour_dedup_radius_m: float = 15.0
    sam3_1_video: dict = field(default_factory=dict)
    # Sensor identity. String = registered sensor (see
    # ``perception.sensor_spec.list_sensors``); dict = inline override.
    # YAML-authoritative (see _REQUIRED). CityNav runs use
    # ``gimbal_1008_90``; its ``description`` is patched into the
    # reasoner/scout system prompts by ``_build_compiler`` (LIVE — it
    # shapes the prompts even though the citynav_native observation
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
    # ``tiles/citynav/<city>_block_<N>_*.{npz,json}``
    # for the episode's own block — bare-integer cityref ids
    # (``cityref_3``), ~500 nodes for a typical block. ``city`` loads the
    # city-wide aggregate (``tiles/citynav/<city>_*.{npz,json}``, ~9k
    # nodes, block-namespaced ``cityref_<block>_<n>`` ids) so the drone
    # can fly across block boundaries; useful for cross-block scout /
    # debugging. Episode start_xy / target_xy live in the same
    # world-meter frame either way (the loaded ``_meta.json`` carries
    # the canonical bounds).
    tile_scope: Literal["per_block", "city"] = _REQUIRED  # type: ignore[assignment]
    success_radius_m: float = 20.0
    # Observation backend. "flightsim" (default) = our 3D point-splat
    # perspective renderer (a disclosed, non-paper-comparable deviation).
    # "citynav_native" = the vendored byte-faithful upstream CityNav
    # cropclient (orthographic, yaw-rotated, altitude-dependent square;
    # 224x224 RGB / 256x256 depth; reads the upstream rgbd rasters). The
    # citynav_native profile pairs this with the upstream eval math + the
    # ~100-action budget + the 100-150 m start band for a definitively
    # paper-comparable run. YAML-authoritative (see _REQUIRED_SETUP_FIELDS).
    observation_backend: str = _REQUIRED  # type: ignore[assignment]
    # Upstream start-altitude band [lo, hi] (paper SS3.2: random 100-150 m).
    # Sampled per episode deterministically (seeded by episode_id) only on
    # the citynav_native backend; ignored by flightsim (uses altitude_m).
    start_altitude_band_m: tuple[float, float] = (100.0, 150.0)
    # Hard physical flight ceiling (paper caps at 200 m). The citynav_native
    # altitude executor clamps GO_UP / per-target altitude into
    # [GROUND_LEVEL[map] + eps, altitude_cap_m].
    altitude_cap_m: float = 200.0
    # Deterministic RGB upscale for the citynav_native crop. When set
    # (e.g. 1008), the byte-faithful 224 crop is produced first, then
    # Lanczos-resampled to this square size as model-input preprocessing
    # before SAM / overlays / VLM. The sensor stays 224 (no new ground
    # information; pixel→world keys off normalised coords + the local
    # depth crop, so geometry is untouched). ``None`` = no upscale
    # (the historical 224 path). Ignored by flightsim (already renders
    # at the sensor resolution).
    rgb_upscale_px: int | None = None
    # Kinematics for the discrete 6-action simulator that produces the
    # submittable trajectory. See worlds/bench/flight_model.py.
    flight_model: FlightModelConfig | None = None
    # Follow-on operator intel (failure-targeted eval). When set, a second
    # operator instruction is fed to the compile gate after the pre-flight
    # compile; ``should_compile`` sees changed intel and fires one more
    # compile, producing the tour the executor flies. ``None`` (default)
    # is the single-turn path.
    follow_on_text: str | None = None
    # Per-turn run-checkpoint resume target for the reasoning engine. When
    # set (one of ``segment``, ``ingest``, ``stage3``, ``paint``,
    # ``grade``), each compile call reads prior phase outputs from
    # ``<workdir>/compile/turn_<step>/`` and skips every earlier phase.
    # Wired from ``--resume-from`` in ``main()``; default ``None`` runs
    # the full pipeline. See ``parse_compile/checkpoints.py``.
    belief_resume_from: str | None = None
    # Examiner knobs, exported to the ``SEARCH_EXAMINER*`` /
    # ``SEARCH_MLLM_*`` env vars ``SearchLoopConfig.from_env`` reads
    # (see ``_export_yaml_env``).
    examiner_enabled: bool = True
    examiner_overlay_style: str = "outline_number"
    examiner_jpeg_quality: int = 85
    examiner_detail: str = "high"
    examiner_timeout_s: float = 120.0
    # Tool-turn ceiling per reasoner-agent stop round. Forwarded as
    # ``SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP``.
    agent_max_tool_turns_per_stop: int = 6
    # Runtime examiner LLM calls per tour stop. Forwarded as
    # ``SEARCH_VERIFIER_MAX_CONCURRENT``; shell / .env overrides win.
    runtime_examiner_max_concurrent: int = 1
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
    # Worker cap for the compliant-parallel MLLM examiner fan-out.
    # Default 32 in-flight MLLM calls keeps a typical OpenAI-compatible
    # endpoint saturated without exceeding common per-key sequence
    # caps; lower it if the endpoint rate-limits.
    # ``stop_round_deadline_s`` is a 3 h whole-Phase-C ceiling so a
    # legitimately long run isn't truncated; the per-call MLLM timeout
    # is the inner-call gate.
    examiner_max_concurrent: int = 32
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
    "examiner_overlay_style": "SEARCH_MLLM_OVERLAY_STYLE",
    "examiner_jpeg_quality": "SEARCH_MLLM_JPEG_QUALITY",
    "examiner_detail": "SEARCH_MLLM_DETAIL",
    "examiner_timeout_s": "SEARCH_EXAMINER_TIMEOUT_S",
    "judge_max_extensions": "SEARCH_ADJUDICATOR_MAX_EXTENSIONS",
    "agent_max_tool_turns_per_stop": "SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP",
    "runtime_examiner_max_concurrent": "SEARCH_VERIFIER_MAX_CONCURRENT",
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
    # Only the citynav_native backend ships; reject anything else at
    # load time instead of failing minutes later mid-episode.
    if cfg.observation_backend is not _REQUIRED and cfg.observation_backend != (
        "citynav_native"
    ):
        raise RuntimeError(
            f"{src}: observation_backend={cfg.observation_backend!r} is not "
            "supported; this release ships 'citynav_native' only."
        )
    if cfg.perception not in ("none", "sam3_1_video"):
        raise RuntimeError(
            f"{src}: perception={cfg.perception!r} is not supported; this "
            "release ships 'sam3_1_video' (or 'none')."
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
            import yaml  # lazy — only required for config runs

            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            # Name unknown keys explicitly (with the config path) instead
            # of letting the dataclass splat raise a bare TypeError — the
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
                    f"{p}: unknown config key(s) {sorted(_unknown)} — likely "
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
    wall is ``worlds/bench/bake_citynav_features.py`` (descriptions
    stripped at bake time); this is a defence-in-depth assertion that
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
                        f"Restore the bake-time strip in "
                        f"bake_citynav_features.py; do NOT rely on the "
                        f"runtime denylist alone."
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
            f"Missing {meta_path}. Run bake_graphs.py for this block first."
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

    # The tile's baked cell_size_m is authoritative — bounds + grid_shape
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

    # Prefer the baked scene sidecar; fall back to repainting the contours
    # in-process when the sidecar is missing (stale bakes predating
    # _scene.npz).
    scene_path = Path(f"{stem}_scene.npz")
    if scene_path.exists():
        scene, loaded_shape = load_scene(scene_path)
        if loaded_shape != grid_shape:
            grid_shape = loaded_shape
    else:
        scene = paint_scene_from_objects(
            objects_for_map, bounds, grid_shape, cell_size_m
        )

    # Features dict comes from the baked sidecar if present; else rebuild.
    feat_path = Path(f"{stem}_features.json")
    if feat_path.exists():
        base_features = json.loads(feat_path.read_text())
    else:
        base_features, _ = build_features(
            objects_for_map, bounds, grid_shape, cell_size_m
        )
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
            # (no PNG, which never enters this branch). Fail loud rather than
            # silently produce broken observations.
            raise RuntimeError(
                f"{map_name}: upstream raster {png_path.name} is present but "
                f"its TIFF geotransform could not be read ({e}). The "
                f"citynav_native backend needs the true georef; install the "
                f"perception 'citynav_native' extra (rasterio>=1.3)."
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
    """Load city-wide bakes from ``tiles/citynav/<city>_*.{npz,json}``.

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
    elif observation_backend == "citynav_native":
        # The compliant nadir-orthographic crop reads RGB straight off this
        # raster. A coarse semantic-only fallback has no RGB, so every crop
        # would be empty and the episode would silently score a grounding
        # zero. Fail loud (mirrors the per-block geotransform guard) rather
        # than degrade silently.
        raise RuntimeError(
            f"{city}: tile_scope=city + observation_backend=citynav_native "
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
    graphs at runtime via ``world_state.graph.io.concat_graphs`` (cheaper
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

    The v1 stack drives SAM 3.1's class set from the canonicalized
    concept union of every active reasoner thread. The runner pushes
    that union into the provider via ``set_concepts`` after each compile
    turn (see the ``result["sam_concepts_union"]`` wiring in the step
    loop). The provider returns an empty list before the first compile
    finishes; ``Sam3_1VideoConceptsAdapter.detect`` short-circuits on
    empty concepts so that frame produces no detections, which is the
    correct behaviour during the cold-start window.
    """
    del cfg
    return ReasonerUnionConceptProvider()


def _make_perception(cfg: RunConfig, objects_for_map: list) -> PerceptionAdapter | None:
    del objects_for_map
    if cfg.perception == "none":
        return None
    if cfg.perception == "sam3_1_video":
        return Sam3_1VideoConceptsAdapter(
            concept_provider=_build_concept_provider(cfg),
            **cfg.sam3_1_video,
        )
    raise ValueError(
        f"Unknown perception backend {cfg.perception!r}; this release "
        "ships 'sam3_1_video' (and 'none' for no perception)."
    )


# ---------------------------------------------------------------------------
# Step function
# ---------------------------------------------------------------------------




# Cursors we've already fired the examiner on this episode. Cleared by
# the runner between episodes (run_citynav.py is single-shot per call).
_VERIFIED_CURSORS: set[int] = set()


def _maybe_build_prior_polys(
    *,
    rgb_shape: tuple[int, int],
    assets,
    view_corners_xy,
    fids_to_render,
    target_fid: str,
    step_idx: int,
) -> tuple[list[dict] | None, list[dict] | None]:
    """Build the catalogue-prior polygon set for the MLLM examiner image.

    Returns ``(prior_polys, cityref_table)``. ``prior_polys`` carries
    per-feature masks for
    :func:`perception.mllm_overlay.render_prior_overlay`; ``cityref_table``
    mirrors the row shape the examiner text-table renderer expects. Both
    are filtered to the same ``fids_to_render`` set (the union of every
    leaf's ``objects_to_mask`` plus the anchor) so the visual and text
    surfaces stay in lockstep. Rasterises the tile-grid footprints via
    :func:`build_prior_polys_ortho` (the orthographic citynav_native
    backend always supplies ``view_corners_xy``). Returns ``(None, None)``
    when ``fids_to_render`` is empty or the inputs are unavailable.
    """
    if not fids_to_render:
        return None, None
    try:
        if view_corners_xy is None or assets is None:
            return None, None
        from worlds.perception.viewpoint.overlay import (
            TileBounds as _CRPriorBounds,
            build_prior_polys_ortho,
        )

        cr_bounds = _CRPriorBounds(
            x_min=float(assets.bounds.x_min),
            y_min=float(assets.bounds.y_min),
            cell_size_m=float(assets.cell_size_m),
            grid_shape=tuple(assets.grid_shape),
        )
        return build_prior_polys_ortho(
            rgb_shape=rgb_shape,
            features=assets.base_features,
            bounds=cr_bounds,
            view_corners_xy=view_corners_xy,
            fids_to_render=list(fids_to_render),
            target_fid=target_fid or None,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "catalogue prior overlay build failed step=%d anchor=%s: %s",
            step_idx,
            target_fid or "?",
            exc,
        )
        return None, None


def _fire_leaf_examiner(
    *,
    search_loop,
    feature_tour: FeatureTour,
    tour_cursor: int | None = None,
    anchor: dict,
    stop_id: str,
    obs_rgb,
    view_corners_xy,
    assets,
    gimbal_pitch_deg: float,
    gimbal_yaw_deg: float,
    step_idx: int,
    workdir_env: str | None,
    obs=None,
) -> None:
    """Fire one MLLM examiner call PER LEAF at this (stop, anchor) frame.

    Reads ``stop.leaves`` from the current tour.json and selects every
    leaf whose ``referent_fid`` matches this anchor (one stop covers
    multiple anchors; the runtime sweep fires this helper once per
    anchor with its own captured frame). For each leaf:

      - Builds a per-leaf catalogue-prior overlay from the leaf's own
        ``objects_to_mask`` (no anchor-level union; divergent leaves
        on the same anchor get distinct overlays).
      - Dispatches ``score_leaf_mllm`` against the captured frame.
      - Persists the observation via ``record_mllm_leaf_observation``
        keyed by ``(stop_id, leaf_id)``.

    Calls fan out across leaves in parallel via a small thread pool
    since they share the captured frame and the vLLM endpoint
    autoscales across concurrent requests.

    SAM detections do not flow into the examiner. SAM still populates
    the world-state ObjectGraph upstream of this fire (per-frame
    ``/segment`` -> ``geolocate`` -> ``world_tracker`` -> upsert), and
    the reasoner's tool calls read that enriched graph; the examiner
    identifies dynamic objects from raw pixels using the catalogue
    polygons as its anchor frame.
    """
    if obs_rgb is None:
        log.info(
            "mllm leaf fire skipped: no rgb frame (stop=%s anchor=%s)",
            stop_id,
            anchor.get("fid"),
        )
        return
    anchor_fid = str(anchor.get("fid") or "")
    if not anchor_fid:
        return
    cursor = int(feature_tour.cursor if tour_cursor is None else tour_cursor)
    stop_leaves = _stop_leaves_from_tour(cursor=cursor)
    leaves_for_anchor: list[dict] = [
        lf
        for lf in stop_leaves
        if isinstance(lf, dict)
        and str(lf.get("referent_fid") or "") == anchor_fid
        and str(lf.get("leaf_id") or "").strip()
    ]
    if not leaves_for_anchor:
        log.info(
            "mllm leaf fire skipped: no leaves for stop=%s anchor=%s",
            stop_id,
            anchor_fid,
        )
        return
    cfg = search_loop._cfg
    try:
        target_world_xy = (
            float(anchor.get("x", 0.0) or 0.0),
            float(anchor.get("y", 0.0) or 0.0),
        )
    except (TypeError, ValueError):
        target_world_xy = (0.0, 0.0)
    rgb_shape = (int(obs_rgb.shape[0]), int(obs_rgb.shape[1]))
    from worlds.search.parse_compile.examiner import (
        score_leaf_mllm,
        observation_to_dict,
    )

    def _fire_one(leaf: dict) -> None:
        leaf_id = str(leaf.get("leaf_id") or "").strip()
        if not leaf_id:
            return
        # Per-leaf overlay: catalogue polygons the planner authored on
        # this leaf's ``objects_to_mask`` plus the anchor. Divergent
        # leaves on one anchor produce distinct overlays.
        fids_to_render: set[str] = {anchor_fid}
        for fid in leaf.get("objects_to_mask") or []:
            fid_s = (fid or "").strip() if isinstance(fid, str) else ""
            if (
                fid_s.startswith("cityref_")
                or fid_s.startswith("roads_")
                or fid_s.startswith("buildings_")
            ):
                fids_to_render.add(fid_s)
        prior_polys, cityref_table = _maybe_build_prior_polys(
            rgb_shape=rgb_shape,
            assets=assets,
            view_corners_xy=view_corners_xy,
            fids_to_render=fids_to_render,
            target_fid=anchor_fid,
            step_idx=int(step_idx),
        )
        observation = score_leaf_mllm(
            rgb=obs_rgb,
            leaf_id=leaf_id,
            h_index=int(leaf.get("h_index", 0) or 0),
            anchor_fid=anchor_fid,
            target_world_xy=target_world_xy,
            view_spec=dict(leaf.get("view_spec") or {}),
            gimbal_pitch_deg=float(gimbal_pitch_deg),
            gimbal_yaw_deg=float(gimbal_yaw_deg),
            question_text=str(leaf.get("question_text") or ""),
            attribute_axis=str(leaf.get("attribute_axis") or "other"),
            stop_id=stop_id,
            frame_idx=int(step_idx),
            vllm_url=search_loop._compiler.vllm_url,
            api_key=search_loop._compiler.api_key,
            model=search_loop._compiler.model,
            workdir=workdir_env,
            cancel_event=search_loop.state._examiner_cancel,
            jpeg_quality=int(getattr(cfg, "examiner_jpeg_quality", 85)),
            timeout_s=float(getattr(cfg, "examiner_timeout_s", 120.0)),
            detail=str(getattr(cfg, "examiner_detail", "high")),
            prior_polys=prior_polys,
            cityref_table=cityref_table,
            max_steps=int(getattr(cfg, "max_steps", 200)),
        )
        search_loop.record_mllm_leaf_observation(
            stop_id=stop_id,
            leaf_id=leaf_id,
            observation_dict=observation_to_dict(observation),
        )

    if len(leaves_for_anchor) == 1:
        _fire_one(leaves_for_anchor[0])
    else:
        import concurrent.futures as _cf

        max_workers = min(len(leaves_for_anchor), 8)
        with _cf.ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="mllm-leaf",
        ) as ex:
            futures = [ex.submit(_fire_one, lf) for lf in leaves_for_anchor]
            for fut in _cf.as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:  # noqa: BLE001
                    log.warning(
                        "mllm leaf fire raised for stop=%s anchor=%s: %s",
                        stop_id,
                        anchor_fid,
                        exc,
                    )

    # Per-stop SAM <-> cityref linkage audit. Writes one record per MLLM
    # call covering the prebake link map (track_id -> prebake fid) and the
    # running PrebakeEvidence snapshot. The audit captures both:
    #
    #   - ``focused_prebake_evidence``: scoped to prebake fids the reasoner's
    #     authored leaves grounded against (plus this stop's anchor).
    #     Answers "what have we learned about the cityrefs we care
    #     about?".
    #   - ``global_prebake_summary``: every prebake fid the runtime has
    #     ever folded a SAM observation onto, with observation count and
    #     attribute totals. Answers "is upstream attribution working at
    #     all?" without manual aggregation.
    if workdir_env:
        try:
            referenced_prebakes = sorted(
                {
                    (lf.get("referent_fid") or "").strip()
                    for lf in leaves_for_anchor
                    if isinstance(lf, dict) and (lf.get("referent_fid") or "").strip()
                }
                | {anchor_fid}
            )
            # Snapshot the SAM-track-to-prebake link map for the audit so
            # the cityref_links record still captures runtime attribution
            # state (the examiner no longer reads this map, but reasoner
            # tool calls do via the ObjectGraph).
            track_to_prebake = search_loop.runtime_to_prebake_link_map()
            node_index_all: dict[str, dict] = {}
            for nodes in (search_loop.state.reasoner_questions or {}).values():
                for node in nodes or []:
                    if not isinstance(node, dict):
                        continue
                    nid = (node.get("id") or "").strip()
                    if nid:
                        node_index_all[nid] = node
            leaf_chains: list[dict] = []
            for leaf in leaves_for_anchor:
                chain: list[dict] = []
                cur_id = (leaf.get("leaf_id") or "").strip()
                origin_id = cur_id
                seen_chain: set[str] = set()
                while cur_id and cur_id not in seen_chain:
                    seen_chain.add(cur_id)
                    node = node_index_all.get(cur_id) or {}
                    chain.append(
                        {
                            "id": cur_id,
                            "kind": node.get("kind"),
                            "text": node.get("text"),
                            "composition_rule": node.get("composition_rule"),
                        }
                    )
                    parent = node.get("parent_id")
                    cur_id = parent if isinstance(parent, str) else ""
                leaf_chains.append({"leaf_id": origin_id, "chain_to_root": chain})
            focused_snapshot = search_loop.prebake_evidence_snapshot(
                prebake_fids=referenced_prebakes,
            )
            global_snapshot = search_loop.prebake_evidence_snapshot()
            global_summary = sorted(
                (
                    {
                        "prebake_fid": fid,
                        "observation_count": int(ev.get("observation_count") or 0),
                        "n_tracks": len(ev.get("track_ids") or []),
                        "attribute_axes": sorted(
                            list((ev.get("attributes") or {}).keys())
                        ),
                    }
                    for fid, ev in global_snapshot.items()
                ),
                key=lambda r: -r["observation_count"],
            )
            global_totals = {
                "n_prebakes_with_attribution": len(global_snapshot),
                "total_observation_count": sum(
                    int(ev.get("observation_count") or 0)
                    for ev in global_snapshot.values()
                ),
            }
            link_dir = Path(workdir_env) / "flight" / "cityref_links"
            link_dir.mkdir(parents=True, exist_ok=True)
            audit_path = link_dir / (
                f"{stop_id.replace('/', '_')}__{anchor_fid.replace('/', '_')}__"
                f"{int(step_idx):06d}.json"
            )
            audit_path.write_text(
                json.dumps(
                    {
                        "stop_id": stop_id,
                        "anchor_fid": anchor_fid,
                        "frame_idx": int(step_idx),
                        "track_to_prebake": track_to_prebake,
                        "referenced_prebakes": referenced_prebakes,
                        "focused_prebake_evidence": focused_snapshot,
                        "global_totals": global_totals,
                        "global_prebake_summary": global_summary,
                        "leaves": leaves_for_anchor,
                        "leaf_chains": leaf_chains,
                    },
                    indent=2,
                )
            )
        except OSError as exc:
            log.debug("cityref_links audit write failed: %s", exc)


def _current_stops_from_tour_json(workdir_env: str | None) -> list[dict]:
    """Read the latest ``compile/turn_NNNN/tour.json`` stops list."""
    if not workdir_env:
        return []
    try:
        compile_dir = Path(workdir_env) / "compile"
        if not compile_dir.is_dir():
            return []
        for turn_dir in sorted(compile_dir.glob("turn_*"), reverse=True):
            tour_path = turn_dir / "tour.json"
            if not tour_path.is_file():
                continue
            payload = json.loads(tour_path.read_text())
            stops = payload.get("stops") or []
            return [s for s in stops if isinstance(s, dict)]
    except Exception:
        log.debug("tour.json read failed", exc_info=True)
    return []


def _append_extension_to_tour_json(
    workdir_env: str | None, new_stops: list[dict]
) -> None:
    """Append judge-extension stops to the latest ``tour.json``.

    Preserves the existing header (start_xy, bounds, cfg, etc.) and
    extends the ``stops`` array with the new entries in order. Atomic
    via temp + replace.
    """
    if not workdir_env or not new_stops:
        return
    try:
        compile_dir = Path(workdir_env) / "compile"
        for turn_dir in sorted(compile_dir.glob("turn_*"), reverse=True):
            tour_path = turn_dir / "tour.json"
            if not tour_path.is_file():
                continue
            payload = json.loads(tour_path.read_text())
            existing = payload.get("stops") or []
            payload["stops"] = list(existing) + list(new_stops)
            tmp = tour_path.with_suffix(tour_path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload))
            tmp.replace(tour_path)
            return
    except Exception:
        log.exception("tour.json extension write failed; non-fatal")


def _apply_judge_extension(
    *,
    search_loop,
    feature_tour: FeatureTour,
    viewpoints: list[dict],
    workdir: str | None,
) -> tuple[float, float] | None:
    """Append free-form viewpoints to the tour via tour_synth.synthesize_extension.

    Updates the in-memory ``feature_tour`` and the on-disk
    ``tour.json`` so SPA panels + runner state agree on the extended
    tour. Returns the first new viewpoint's xy so ``_pick_next_xy`` can
    drive the drone there immediately.
    """
    if not viewpoints:
        return None
    try:
        from worlds.search.parse_compile import tour_synth
        from worlds.search.parse_compile.tour_synth import (
            TourSynthesizerConfig,
            _dict_to_stop,
            _stop_to_dict,
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("synthesize_extension imports failed: %s", exc)
        return None

    current_stops = _current_stops_from_tour_json(workdir)
    if not current_stops:
        return None
    existing_objs = []
    for d in current_stops:
        if not isinstance(d, dict):
            continue
        try:
            existing_objs.append(_dict_to_stop(d))
        except Exception:  # noqa: BLE001
            log.debug("_dict_to_stop failed for %r; skipping", d)

    # Build the resolver context from engine state.
    with search_loop._lock:
        runtime_graph = search_loop.state.runtime_graph
    cell_size_m = search_loop._cell_size_m
    grid_domain = search_loop._world_state.grid_domain
    grid_h = int(getattr(grid_domain, "height", 0))
    grid_w = int(getattr(grid_domain, "width", 0))
    tx, ty = search_loop._tile_origin_xy
    bounds = (
        float(tx),
        float(ty),
        float(tx + grid_w * cell_size_m),
        float(ty + grid_h * cell_size_m),
    )
    cfg_synth = TourSynthesizerConfig(
        voxel_picker_altitude_m=50.0,
    )
    sensor_config = getattr(search_loop._world_state, "sensor_config", None)
    if sensor_config is None:
        sensor_spec_for_ext = getattr(search_loop.state, "sensor_spec", None)
        if sensor_spec_for_ext is not None:
            sensor_config = getattr(sensor_spec_for_ext, "name", None)

    # Match the pre-flight tour's backend so a citynav_native run routes
    # the extension through the OrthographicPicker (no voxel raycast, no
    # height prior) rather than the perspective default. Reuse the last
    # walked stop's altitude as the in-band hint when available.
    # Read the backend directly (not getattr-with-"flightsim"-default) so a
    # rename fails loud here rather than silently routing a citynav_native
    # extension through the perspective pose server.
    ext_backend = str(search_loop._observation_backend)
    ext_ground_z = getattr(search_loop, "_ortho_ground_z_m", None)
    ext_start_alt = float(existing_objs[-1].pose[2]) if existing_objs else None
    try:
        extended = tour_synth.synthesize_extension(
            existing_tour=existing_objs,
            viewpoints_to_add=viewpoints,
            runtime_graph=runtime_graph,
            bounds=bounds,
            cell_size_m=cell_size_m,
            cfg=cfg_synth,
            sensor_config=sensor_config,
            observation_backend=ext_backend,
            start_altitude_m=ext_start_alt,
            ortho_ground_z_m=ext_ground_z,
        )
    except Exception as exc:
        # An infra fault here (pose-resolution / ingest server down or OOM,
        # or a transient transport fault) must PROPAGATE so the episode is
        # re-queued, not swallowed and scored as a grounding miss (which
        # would silently depress measured SR). Only a genuine, optional
        # extension-synthesis error is ignorable.
        if (
            _exc_is_cuda_oom(exc)
            or _exc_is_ingest_infra(exc)
            or _exc_is_transient_infra(exc)
        ):
            raise
        log.exception("tour_synth.synthesize_extension raised; ignoring extension")
        return None

    new_stops = extended[len(existing_objs) :]
    if not new_stops:
        return None

    # Wire the new stops into FeatureTour + tour.json.
    new_viewpoints: list[TourViewpoint] = []
    for stop in new_stops:
        x, y, alt_m, heading_deg = stop.pose
        fid = stop.stop_id
        for obs in stop.observations:
            if obs.target_fid:
                fid = obs.target_fid
                break
        new_viewpoints.append(
            TourViewpoint(
                fid=fid,
                xy=(float(x), float(y)),
                prob=0.5,
                altitude_m=float(alt_m),
                heading_deg=float(heading_deg),
            )
        )
    feature_tour.viewpoints.extend(new_viewpoints)
    _append_extension_to_tour_json(
        workdir,
        [_stop_to_dict(stop) for stop in new_stops],
    )
    log.info(
        "judge extension applied: %d new viewpoints (tour now %d total)",
        len(new_viewpoints),
        len(feature_tour.viewpoints),
    )
    # Advance the cursor onto the first new stop so the executor flies
    # toward it on the next tick.
    return new_viewpoints[0].xy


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


def _stop_leaves_from_tour(*, cursor: int) -> list[dict]:
    """Read this stop's authoritative leaves list from the latest tour.json.

    Returns the list of leaf-entry dicts (see ``tour_synth.TourStop.leaves``)
    for the cursor-th stop. Each entry carries ``leaf_id`` / ``h_index`` /
    ``referent_fid`` / ``view_spec`` / ``question_text`` /
    ``attribute_axis`` / ``objects_to_mask``. Empty list when absent.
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
                    leaves = stop.get("leaves") or []
                    return [lf for lf in leaves if isinstance(lf, dict)]
            break
    except Exception:
        log.debug("tour.json leaves lookup failed", exc_info=True)
    return []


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
) -> int:
    """Phase A-D parallel COMPUTE sweep over the precomputed tour.

    Phase A renders + SAM-detects + paints belief one nadir frame per
    stop, serially. Phase B holds the per-leaf MLLM examiner dispatch;
    as shipped it is IDLE (every captured frame carries ``anchor=None``
    — identical to the 45.28% run, where the anchor list was always
    empty — so ``_fire_one_mllm`` no-ops; the reasoner/examiner-agent
    evidence comes from Phase C). Phase C fans out per-stop reasoner
    rounds; the prep/round primitives only overwrite
    ``reasoner_candidates`` so the parallel rounds don't race. Phase D
    calls ``judge_tour_end`` to produce the commit (on
    ``state.belief_snapshot.confirmed_target_xy``).

    Compute only: no trajectory is recorded here. The caller runs
    ``_synthesize_compliant_trajectory`` afterward to replay the
    determined immutable tour + committed descent as a deterministic
    discrete 6-action flight. Returns the Phase A frame count.
    """
    import concurrent.futures as _cf

    workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
    sweep_t0 = time.perf_counter()

    from worlds.perception.citynav_native.ground_level import GROUND_LEVEL as _GL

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
    # ``agentic._State.judge_extension_count`` is the hard cap:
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
        # render, no detect, no belief paint in this pass — render and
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
                    "anchor": None,
                    "pose_xy": new_xy,
                    "altitude_m": new_alt,
                    "yaw_deg": new_heading,
                        # Nadir sensor, fixed straight down (90.0 / 0.0 —
                    # the values main's DEFAULT_NADIR produced; frozen
                    # in case the idle leaf examiner is ever re-armed).
                    "gimbal_pitch_deg": 90.0,
                    "gimbal_yaw_deg": 0.0,
                    "step_idx": frame_counter,
                }
            )
            frame_counter += 1

        # A2 render: the vendored cropclient is local cv2 (no render
        # server), one crop per stop frame. Falls back to per-frame
        # ``crop_observation`` on HTTPError for interface parity.
        t_render_start = time.perf_counter()
        obs_list: list
        try:
            obs_list = crop_observation_batch(
                assets.raster,
                triples,
                cfg.fov_m,
                observation_backend=cfg.observation_backend,
                rgbd_dir=CITYNAV_NATIVE_RGBD_DIR,
                map_name=episode.map_name,
                rgb_upscale_px=cfg.rgb_upscale_px,
            )
        except _RenderHTTPError as exc:
            log.warning(
                "phase_a: batch crop failed (%s); falling back per-frame", exc
            )
            obs_list = []
            for t in triples:
                obs_one = crop_observation(
                    assets.raster,
                    t["pose_xy"],
                    cfg.fov_m,
                    altitude_m=t["altitude_m"],
                    yaw_deg=t["yaw_deg"],
                    observation_backend=cfg.observation_backend,
                    rgbd_dir=CITYNAV_NATIVE_RGBD_DIR,
                    map_name=episode.map_name,
                    rgb_upscale_px=cfg.rgb_upscale_px,
                )
                obs_list.append(obs_one)
        for obs in obs_list:
            if obs is not None:
                obs.tile = tile_frame
        t_render = time.perf_counter() - t_render_start
        log.info(
            "phase_a round=%d: batch render n=%d wall=%.2fs",
            round_idx,
            len(triples),
            t_render,
        )

        # A3 SAM (sequential): per-frame /detect calls. Batch SAM via
        # ``/segment_batch`` was tried but the encoder OOMs on the laptop
        # GPU (co-resident with FlightSim) above B~4 at 1008^2, and per-
        # frame SAM cost is low enough that the handshake savings don't
        # justify the batch-encoder VRAM pressure. The render batch in A2
        # still amortises the FlightSim handshake.
        t_detect_start = time.perf_counter()
        detections_per_frame: list[list]
        if perception is not None:
            # Image mode: frames in this sweep are disjoint (different cursor
            # positions, different anchor targets, often miles apart in
            # teleport mode). Masklet tracking would just produce noise
            # across the discontinuities. Use ``detect()`` (stateless
            # ``/segment``) — no per-frame session_id, no cross-worker
            # contention on the SAM server.
            detections_per_frame = [
                perception.detect(
                    obs, t["pose_xy"], instruction_hint=episode.description
                )
                for obs, t in zip(obs_list, triples)
            ]
        else:
            detections_per_frame = [[] for _ in obs_list]
        # TEST-ONLY spoof: inject a synthetic runtime detection (an object the
        # static aerial imagery does not contain, e.g. the operator's parked
        # car) into any frame whose orthographic view square covers its world
        # point. Gated by SEARCH_SPOOF_DETECTION="x,y,label". The injected
        # detection carries a correctly-placed pixel mask, so the real
        # projection -> world-tracker -> runtime-graph -> judge path runs
        # unchanged; on a real flight the real object replaces it. Off by
        # default (env unset) so production paths are untouched.
        _spoof = os.environ.get("SEARCH_SPOOF_DETECTION")
        if _spoof:
            try:
                _sxs, _sys, *_lab = _spoof.split(",")
                _sx, _sy = float(_sxs), float(_sys)
                _label = _lab[0].strip() if _lab else "red car"
                for _obs, _dets in zip(obs_list, detections_per_frame):
                    _cz = getattr(_obs, "ortho_view_corners_xy", None)
                    if _obs is None or _cz is None or _obs.rgb is None:
                        continue
                    _c = np.asarray(_cz, dtype=float)
                    _xmin, _xmax = float(_c[:, 0].min()), float(_c[:, 0].max())
                    _ymin, _ymax = float(_c[:, 1].min()), float(_c[:, 1].max())
                    if not (_xmin <= _sx <= _xmax and _ymin <= _sy <= _ymax):
                        continue
                    _H, _W = np.asarray(_obs.rgb).shape[:2]
                    _col = int((_sx - _xmin) / (_xmax - _xmin) * (_W - 1))
                    _row = int((_ymax - _sy) / (_ymax - _ymin) * (_H - 1))
                    _hw = max(int(2.3 / ((_xmax - _xmin) / _W) / 2), 2)
                    _hh = max(int(5.0 / ((_ymax - _ymin) / _H) / 2), 3)
                    _m = np.zeros((_H, _W), dtype=bool)
                    _r0, _r1 = max(_row - _hh, 0), min(_row + _hh, _H)
                    _c0, _c1 = max(_col - _hw, 0), min(_col + _hw, _W)
                    _m[_r0:_r1, _c0:_c1] = True
                    _dets.append(
                        DetectedObject(
                            world_xy=(_sx, _sy),
                            label=_label,
                            confidence=0.92,
                            class_hint="pois",
                            source_tier="sam3_1_video",
                            pixel_mask=_m,
                            pixel_bbox=(_c0, _r0, _c1, _r1),
                            metadata={"spoofed": True},
                        )
                    )
                    log.info(
                        "SPOOF: injected '%s' detection at (%.0f,%.0f) in-view",
                        _label,
                        _sx,
                        _sy,
                    )
            except Exception as _e:  # noqa: BLE001
                log.warning("spoof detection injection failed: %s", _e)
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
            if obs is not None and (
                obs.sensor is not None or obs.ortho_view_corners_xy is not None
            ):
                for i, det in enumerate(detections):
                    if det.pixel_mask is None:
                        continue
                    pixel_mask = np.asarray(det.pixel_mask, dtype=bool)
                    tp = project_mask_to_tile_cells_ortho(
                        pixel_mask,
                        view_corners_xy=obs.ortho_view_corners_xy,
                        tile=tile_frame,
                    )
                    if tp is not None:
                        tracked_projections[i] = tp

            if search_loop is not None:
                sensor_frames_rgb = (
                    [np.asarray(obs.rgb)]
                    if obs is not None and obs.rgb is not None
                    else None
                )
                # Return value (the step's detections) fed the deleted
                # per-step recorder; only the belief-paint side effects
                # matter now.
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
                )
                state.belief_snapshot = search_loop.snapshot()

            # The catalogue-prior overlay is built lazily inside
            # ``_fire_leaf_examiner`` once the per-anchor
            # ``question_pairs`` are resolved (so the polygon set =
            # planner-authored ``objects_to_mask`` union); the captured
            # frame just carries the geometry the build needs.
            view_corners = (
                tuple(obs.ortho_view_corners_xy)
                if obs is not None and obs.ortho_view_corners_xy is not None
                else None
            )
            captured.append(
                {
                    "cursor": triple["cursor"],
                    "anchor": triple["anchor"],
                    "obs_rgb": obs.rgb if obs is not None else None,
                    "obs": obs,
                    "detections": list(detections),
                    "view_corners_xy": view_corners,
                    "gimbal_pitch_deg": triple["gimbal_pitch_deg"],
                    "gimbal_yaw_deg": triple["gimbal_yaw_deg"],
                    "step_idx": step_idx,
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
        mllm_enabled = bool(getattr(search_loop._cfg, "examiner_enabled", True))
        if not hasattr(search_loop, "advance_at_stop_prep"):
            log.info("greedy B+C skipped: engine lacks advance_at_stop_prep")
        else:
            import threading as _threading

            def _fire_one_mllm(frame: dict) -> None:
                anchor = frame["anchor"]
                if not isinstance(anchor, dict):
                    return
                stop_id = str(feature_tour.viewpoints[int(frame["cursor"])].fid)
                _fire_leaf_examiner(
                    search_loop=search_loop,
                    feature_tour=feature_tour,
                    tour_cursor=int(frame["cursor"]),
                    anchor=anchor,
                    stop_id=stop_id,
                    obs_rgb=frame["obs_rgb"],
                    view_corners_xy=frame.get("view_corners_xy"),
                    assets=assets,
                    gimbal_pitch_deg=float(frame["gimbal_pitch_deg"]),
                    gimbal_yaw_deg=float(frame["gimbal_yaw_deg"]),
                    step_idx=int(frame["step_idx"]),
                    workdir_env=workdir_env,
                    obs=frame.get("obs"),
                )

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
                        operator_intel=episode.description,
                    )
                except Exception:  # noqa: BLE001
                    log.exception(
                        "greedy prep raised at stop %d (%s); skipping", c, vp_l.fid
                    )
                    return
                with cv:
                    ready.append(prep)
                    produced_cursors.append(c)
                    cv.notify_all()

            def _producer(mllm_fut_to_cursor: dict) -> None:
                # No-frame stops on the new slice carry no MLLM evidence —
                # ready at t0, slice order (their prep takes the examiner
                # text path anyway). Old-slice stops from earlier rounds
                # are intentionally NOT re-prepped here; their evidence
                # already accumulated on _State and the per-stop
                # idempotency guard in advance_at_stop_reasoner_for_rid
                # would silently no-op them anyway.
                for c in range(viewpoints_consumed, current_total):
                    if c not in remaining:
                        _produce_stop(c)
                if mllm_enabled and mllm_fut_to_cursor:
                    for fut in _cf.as_completed(list(mllm_fut_to_cursor)):
                        cur = mllm_fut_to_cursor[fut]
                        try:
                            fut.result()
                        except Exception:  # noqa: BLE001
                            log.exception("greedy MLLM examiner raised; non-fatal")
                        remaining[cur] -= 1
                        if remaining[cur] == 0:
                            _produce_stop(cur)
                else:
                    # MLLM disabled: frame-bearing stops have no verdict
                    # either; emit them in tour order.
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

            n_mllm = max(1, int(cfg.examiner_max_concurrent))
            ex_mllm = _cf.ThreadPoolExecutor(
                max_workers=n_mllm, thread_name_prefix="quick-par-mllm"
            )
            ex_bc = _cf.ThreadPoolExecutor(
                max_workers=1 + max(1, len(alive_rids)),
                thread_name_prefix="quick-par-bc",
            )
            try:
                mllm_fut_to_cursor = (
                    {
                        ex_mllm.submit(_fire_one_mllm, f): int(f["cursor"])
                        for f in captured
                    }
                    if mllm_enabled
                    else {}
                )
                prod_fut = ex_bc.submit(_producer, mllm_fut_to_cursor)
                cons_futs = [ex_bc.submit(_consumer, h) for h in alive_rids]
                all_futs = [prod_fut, *cons_futs]
                done, not_done = _cf.wait(
                    all_futs, timeout=float(cfg.stop_round_deadline_s)
                )
                for fut in done:
                    try:
                        fut.result()
                    except Exception:  # noqa: BLE001
                        log.exception("greedy B+C worker raised; non-fatal")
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
                ex_mllm.shutdown(wait=False, cancel_futures=True)

            n_with_dets = sum(1 for f in captured if (f.get("detections") or []))
            log.info(
                "greedy B+C round=%d done: %d stops produced, %d reasoners, "
                "%d MLLM frames in %.1fs (mllm_concurrent=%d, hyp_concurrent=%d, "
                "frames_with_detections=%d/%d, completion_order=%s)",
                round_idx,
                len(ready),
                len(alive_rids),
                len(captured),
                time.perf_counter() - phase_bc_t0,
                n_mllm,
                max(1, len(alive_rids)),
                n_with_dets,
                len(captured),
                produced_cursors,
            )
            if mllm_enabled and n_with_dets == 0 and captured:
                log.warning(
                    "Phase B: every (stop, anchor) frame had n_det=0 — SAM 3.1 "
                    "matched no concept to the anchor scenes, so no MLLM examiner "
                    "verdict was generated. Judge will see reasoner "
                    "record_evidence only (no atomic evidence rollup, no "
                    "neighbours_block). Check Stage 1.5 concept union vs what "
                    "SAM can segment in this tile."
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
            workdir=workdir_env,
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

    log.info(
        "quick-parallel: total sweep %.1fs over %d round(s); %d frames",
        time.perf_counter() - sweep_t0,
        round_idx + 1,
        frame_counter,
    )
    return frame_counter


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

    Reuses the serial path's machinery (``DiscreteFlightSimulator`` +
    ``snap_to_actions`` via ``set_tour`` / ``set_next_target``) and
    honours the ``cfg.max_steps`` budget identically; no special-casing
    to force success on overrun.

    Final-leg altitude policy. The leg from the last tour stop to the
    committed centroid (``descent_xy``; name retained for historical
    reasons) flies AT cruise altitude by default -- ``cfg.descend_to_land``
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

    # Replay the CityNav 6-action set with the discrete simulator.
    synth_sim = DiscreteFlightSimulator(
        waypoints=[],
        cfg=cfg.flight_model,
        start_pose=start_pose_xyh,
        start_altitude_m=float(start_alt),
    )
    max_frames = int(cfg.max_steps)

    state.visited_xy = []
    steps = 0

    def _drain(sim) -> None:
        nonlocal steps
        while steps < max_frames and sim.has_pending_target():
            fp = next(sim)
            if fp.frame_idx >= max_frames:
                break
            state.pose_xy = (float(fp.x), float(fp.y))
            state.heading_deg = float(fp.heading_deg)
            if fp.altitude_m is not None:
                state.altitude_m = float(fp.altitude_m)
            state.record_visit()
            steps = fp.frame_idx + 1

    # Re-snap from the current pose between legs so each leg consumes
    # only as many actions as it needs, bounded by the remaining
    # ``cfg.max_steps`` budget.
    snap_xy_tol_m = 2.5  # matches ``snap_to_actions(xy_tol_m=2.5)``

    def _drive_to(target_xy: tuple[float, float], *, altitude_m: float | None) -> None:
        nonlocal steps
        while steps < max_frames:
            if altitude_m is None:
                synth_sim.set_next_target(target_xy)
            else:
                synth_sim.set_next_target(target_xy, altitude_m=altitude_m)
            if not synth_sim.has_pending_target():
                break  # snap returned no actions; already at target
            before = steps
            _drain(synth_sim)
            if steps == before:
                break  # snap couldn't make progress; honest stop
            dx = float(state.pose_xy[0]) - float(target_xy[0])
            dy = float(state.pose_xy[1]) - float(target_xy[1])
            if math.hypot(dx, dy) <= snap_xy_tol_m:
                break

    if tour_wps:
        # Drive to each tour stop in turn with the re-snap loop above.
        # Avoids ``set_tour``'s pre-snap-all path which inherits the
        # per-hop cap.
        for i, wp in enumerate(tour_wps):
            if steps >= max_frames:
                break
            _drive_to(
                (float(wp[0]), float(wp[1])),
                altitude_m=(float(tour_alts[i]) if i < len(tour_alts) else None),
            )
    if descent_xy is not None and steps < max_frames:
        # SR is 2D: traverse to the committed centroid, but only drop to
        # landing_altitude when descend_to_land is set. Otherwise stay at
        # cruise altitude (no vertical action budget spent for zero
        # scoring benefit).
        descent_alt = (
            float(cfg.landing_altitude_m)
            if cfg.descend_to_land
            else float(state.altitude_m)
        )
        _drive_to(descent_xy, altitude_m=descent_alt)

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

    Written to ``predictions.jsonl`` right after pre-flight compile so a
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

    if cfg.observation_backend == "citynav_native":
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
        scores = score_episode(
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
    }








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
        try:
            graph = _load_episode_graph(graph_stem, cfg, assets, episode.map_name)
        except FileNotFoundError:
            log.warning("  %s: no baked graph, building on the fly", episode.map_name)
            from worlds.sws.graph import build_object_graph

            graph = build_object_graph(
                assets.base_features,
                cell_size_m=float(assets.cell_size_m),
                grid_shape=assets.grid_shape,
            )

    # Attach a mask cache so runtime upserts produce the same
    # contains/overlaps/adjacent/None edge semantics as the tile bake.
    # Seeded from the per-tile features.json so prebake masks use their
    # precise cell lists; detected nodes extend the stack row by row.
    #
    # Resume path: try a co-located ``_mask_cache.npz`` sidecar first —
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
    # matcher (``_find_track_3d`` / ``_find_prebake_match_3d``) can
    # voxelize prebake objects on demand. Lazy-bakes from the raw
    # SensatUrban PLY on first touch (~1 s/tile); subsequent runs load the
    # cached ``<stem>_classmap.npz`` from disk in milliseconds. Per-block
    # only: city scope needs a city-wide PLY union which the prebake
    # pipeline does not currently produce. Matcher falls back to the 2D
    # path under city scope.
    with _COLD_PROFILE.phase("episode:classmap_load"):
        if cfg.tile_scope == "per_block":
            try:
                from worlds.sws.graph.classmap import load_classmap

                classmap_ply = raw_ply(episode.map_name)
                graph.__dict__["_classmap"] = load_classmap(
                    graph_stem,
                    raw_ply_path=str(classmap_ply)
                    if classmap_ply is not None
                    else None,
                )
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
    if os.environ.get("CITYNAV_START_CENTER") == "1":
        start_xy = (
            0.5 * (float(assets.bounds.x_min) + float(assets.bounds.x_max)),
            0.5 * (float(assets.bounds.y_min) + float(assets.bounds.y_max)),
        )
    # CITYNAV_START_XY="X,Y" overrides spawn for fast iteration on the
    # in-flight loop (skip 200 m of dead transit). Wins over
    # CITYNAV_START_CENTER and over the episode's canonical start.
    raw_start = os.environ.get("CITYNAV_START_XY", "").strip()
    if raw_start:
        try:
            sx, sy = (float(t.strip()) for t in raw_start.split(","))
            start_xy = (sx, sy)
            log.info(
                "CITYNAV_START_XY override: spawn at (%.1f, %.1f) "
                "(episode default was (%.1f, %.1f))",
                sx,
                sy,
                episode.start_xy[0],
                episode.start_xy[1],
            )
        except ValueError:
            log.warning("CITYNAV_START_XY=%r is not 'X,Y'; ignoring", raw_start)
    # Start altitude. The flightsim profile cruises at the fixed
    # ``cfg.altitude_m``. The byte-faithful citynav_native profile samples
    # the upstream 100-150 m band (paper SS3.2) per episode, deterministic
    # (seeded by episode_id) so a run is reproducible and parallel-safe.
    start_alt_m = float(cfg.altitude_m)
    # Per-block upstream ground datum, threaded to the orthographic
    # viewpoint picker so it sizes the view square from the same scalar
    # the crop uses (``side = 2 * (alt - ground)``) instead of any
    # per-object height prior. ``None`` off the citynav_native path.
    ortho_ground_z_m: float | None = None
    if cfg.observation_backend == "citynav_native":
        import hashlib as _hashlib

        from worlds.perception.citynav_native.ground_level import (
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
            "  citynav_native start altitude: %.2f m (band [%.0f, %.0f], "
            "ground=%.2f, cap=%.0f, episode=%s)",
            start_alt_m,
            lo_m,
            hi_m,
            _ground,
            float(cfg.altitude_cap_m),
            episode.episode_id,
        )
    state = EpisodeState(
        pose_xy=start_xy,
        altitude_m=start_alt_m,
        graph=graph,
    )
    # Runtime observations accumulate in the SAME graph as prebaked nodes;
    # ``provenance`` is the only tag separating them. The belief engine
    # mutates ``graph`` in place via world_state.graph.upsert_*; downstream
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
    # the compile path entirely; the engine still runs perception_update
    # / scout / paint / lock-refresh in that mode). The SAM concept
    # setter pushes the post-compile concept union back into a
    # SAM-style perception adapter; non-SAM adapters get a no-op.
    # ``sam_concept_freezer`` is invoked once after the pre-flight
    # compile finishes so the catalogue can't drift on subsequent
    # in-flight compile turns — see the freeze rationale on
    # ``ReasonerUnionConceptProvider``.
    sam_concept_setter = None
    sam_concept_freezer = None
    if isinstance(perception, Sam3_1VideoConceptsAdapter):
        cp = perception.concept_provider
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
                resume_from=cfg.belief_resume_from,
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
    # citynav_native observation itself is the nadir orthographic crop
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
                    "device": exc.device,
                    "gpu_mem": exc.mem_snapshot,
                    "message": str(exc),
                },
            )
            log.error(
                "pre-flight compile FAILED on INFRASTRUCTURE "
                "(reason=%s device=%s gpu_mem=%s); the reasoners were "
                "valid -- this is NOT a model/grounding miss. Aborting "
                "before takeoff. Re-run with DRONE_UTIL_CUDA_DEVICE "
                "pointed at a free GPU. instruction=%r",
                exc.cause_tag,
                exc.device,
                exc.mem_snapshot,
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
        except IngestServerError as exc:
            _workdir = os.environ.get("SEARCH_COMPILE_WORKDIR")
            _write_pre_flight_health(
                Path(_workdir) if _workdir else None,
                {
                    "kind": "preflight_compile",
                    "status": "infra_error",
                    "cause": "ingest_server",
                    "message": str(exc),
                },
            )
            log.error(
                "pre-flight compile FAILED on INFRASTRUCTURE "
                "(serverized world-state ingest unreachable / not "
                "route-ready / OOM: %s); the reasoners were valid -- "
                "this is NOT a model/grounding miss. Aborting before "
                "takeoff. Check the ingest server on INGEST_SERVER_URL "
                "(tmux ws-ingest) and that bring-up gated POST /sessions, "
                "not just /health. instruction=%r",
                exc,
                episode.description,
            )
            # Greppable infra-abort token: exclude from SR + re-queue,
            # never a completed zero (same contract as mid-flight ingest
            # abort).
            log.error(
                "CITYNAV_EPISODE_INGEST_ABORT episode_id=%s",
                getattr(episode, "episode_id", "?"),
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
        # ``--stop-after ingest`` short-circuits the rest of the episode:
        # we have the per-concept ingest timings in the runner log already
        # (the variable under test), and Stage 2/3 / paint / grade / flight
        # add ~70 s of unrelated work to a profile-only run.
        if os.environ.get("SEARCH_STOP_AFTER", "").strip().lower() == "ingest":
            log.info("SEARCH_STOP_AFTER=ingest: exiting after pre-flight compile.")
            return None
        # ``--stop-after compile`` (or ``tour``) exits after the FULL
        # pre-flight compile (Stage 1 + Stage 2 + tour synthesis, all done by
        # the line above) but before flight. Lets a benchmark run the whole
        # compile repeatedly and exit cleanly without standing up SAM/
        # FlightSim, instead of the runner blocking in the flight loop.
        if os.environ.get("SEARCH_STOP_AFTER", "").strip().lower() in (
            "compile",
            "tour",
        ):
            log.info(
                "SEARCH_STOP_AFTER=%s: exiting after full pre-flight compile.",
                os.environ.get("SEARCH_STOP_AFTER", "").strip().lower(),
            )
            return None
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
        except (CompileInfraError, IngestServerError) as exc:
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
        # try it first. Legacy ``from_workdir`` (compile/turn_0000/candidates
        # + finalized/h*.json) is the fallback while old workdirs without
        # tour.json still exist on disk.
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
    # predictions.jsonl carries instead of nothing; the real commit
    # appends a superseding row at episode end. Best-effort — a failure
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
    if _compliant_parallel_active:
        steps_taken = _compliant_parallel_sweep(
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
    # ``stop`` action — wherever the discrete-action trajectory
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

    demo_traj = [
        (float(p[0]), float(p[1])) for p in (episode.raw.get("trajectory") or [])
    ]
    agent_traj = [(float(p[0]), float(p[1])) for p in state.visited_xy]
    if cfg.observation_backend == "citynav_native":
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
    }

    if cfg.perception_resume_mask_cache:
        cache = graph.__dict__.get("_mask_cache")
        if cache is not None:
            try:
                save_mask_cache(tile_stem(episode.map_name), cache)
            except Exception as e:
                log.warning("  %s: mask cache save failed: %s", episode.map_name, e)
    return rec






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

# Substrings that identify a CUDA/CuPy device-memory-exhaustion failure
# anywhere in an exception chain, so a mid-flight contention OOM is a
# recognised infra abort, not a silent completed-zero.
_CUDA_OOM_MARKERS = (
    "OutOfMemoryError",
    "CUDA out of memory",
    "CUDA error: out of memory",
    "CUDA_ERROR_OUT_OF_MEMORY",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
)


def _exc_is_cuda_oom(exc: BaseException) -> bool:
    """True if any link in the exception chain is a CUDA/CuPy OOM."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        qualname = f"{type(cur).__module__}.{type(cur).__qualname__}"
        if "OutOfMemoryError" in qualname or any(
            m in str(cur) for m in _CUDA_OOM_MARKERS
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _exc_is_ingest_infra(exc: BaseException) -> bool:
    """True if any link in the chain is an ``IngestServerError``.

    A serverized-ingest outage (unreachable / 404 route-not-mounted /
    5xx / session lost twice) is an infrastructure casualty, not a
    grounding miss. ``IngestServerOOM`` is deliberately NOT special-
    cased here: its message carries a CUDA-OOM marker so
    ``_exc_is_cuda_oom`` already classifies it onto the OOM path. This
    catches the non-OOM remainder so the episode is retried + excluded
    from the SR denominator instead of recorded as a completed zero.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, IngestServerError):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


# Transient infrastructure faults that are NOT the algorithm's doing: a
# shared server (vLLM / SAM / FlightSim render) momentarily unreachable,
# 5xx, connection reset, or a read/connect timeout under contention. An
# episode that dies on one of these never got a fair run, so — like the
# OOM/ingest paths — it is excluded from the SR denominator and fully
# re-queued, not recorded as a completed grounding zero. A genuine
# algorithm bug (KeyError/assert/etc. in the packages) is deliberately
# NOT matched here: that is the algorithm's failure and stays visible.
# HTTP-client modules that ONLY talk to the shared inference services
# (vLLM / SAM / FlightSim / ingest). An exception whose type lives in
# one of these is a transport fault to a shared server — infra, never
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
    "flight_sim render failed",
)


def _exc_is_transient_infra(exc: BaseException) -> bool:
    """True iff a link in the chain is a transport fault to a shared
    inference server (its exception type is from an HTTP-client module,
    or the message is an explicit server-transport phrase). CUDA-OOM
    and ingest faults are classified by their own predicates first.
    Deliberately strict: a generic builtin error is NOT infra, so a
    real algorithm failure is never excluded from SR."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        mod = (type(cur).__module__ or "").split(".", 1)[0]
        if mod in _HTTP_CLIENT_MODULES or any(
            m in str(cur) for m in _TRANSIENT_INFRA_MARKERS
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _build_compiler(cfg: RunConfig) -> WorldsCompiler:
    """Construct the WorldsCompiler (sensor-patched system prompts).

    Extracted verbatim from the inline ctor so the persistent
    episode-server path builds an identical compiler. The active sensor
    description is patched into the parse-compile reasoner + scout system
    prompts so ``sam_concepts`` stays constrained to surfaces the rig
    can observe.
    """
    _sensor = resolve_sensor(cfg.sensor) if cfg.sensor else None
    _sensor_description = _sensor.description if _sensor is not None else ""
    if cfg.llm_model:
        return WorldsCompiler(
            model=cfg.llm_model, sensor_description=_sensor_description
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
        # Stream the pre-flight floor row to the same predictions.jsonl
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
        if _exc_is_cuda_oom(e):
            # Deterministic, greppable token for the bench retry /
            # accounting layer: this episode died on a CUDA/CuPy
            # contention OOM before committing a prediction, so it is
            # an infra abort to retry + exclude from the SR-of-completed
            # denominator, not a genuine zero. (IngestServerOOM lands
            # here too: its message carries the CUDA-OOM marker.)
            try:
                _eid = parse_episode(row, row_index=orig_idx).episode_id
            except Exception:
                _eid = f"row{orig_idx}"
            log.error("CITYNAV_EPISODE_OOM_ABORT episode_id=%s", _eid)
            failed_oom = True
        elif _exc_is_ingest_infra(e):
            # Serverized-ingest outage mid-flight (server unreachable,
            # route not mounted, 5xx, session lost twice). Same blast
            # radius as an OOM: without this the episode records as a
            # completed scored-zero and every later episode on the dead
            # server zeros too, silently flooring SR. Distinct token so
            # logs attribute the cause; reuses failed_oom so the warm
            # runner exits + respawns with a fresh _SESSIONS registry
            # (which also re-opens a clean ingest session).
            try:
                _eid = parse_episode(row, row_index=orig_idx).episode_id
            except Exception:
                _eid = f"row{orig_idx}"
            log.error("CITYNAV_EPISODE_INGEST_ABORT episode_id=%s", _eid)
            failed_oom = True
        elif _exc_is_transient_infra(e):
            # Transient shared-server / network fault (vLLM/SAM/
            # FlightSim unreachable, 5xx, reset, timeout under
            # contention). The algorithm never got a fair run, so the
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








