"""The run config: one YAML, its ``base:`` chain merged, read once per process.

``configs/citynav.yaml`` is the control and holds every key; every other
config names ``base: <path relative to the file>`` and holds only the keys its
arm changes (:func:`resolve_config`). :func:`load_config` refuses a key nothing
reads and a required key the chain does not supply, and exports the keys the
method reads from the environment (the compiler, the compactor and
``SearchLoopConfig.from_env``) under their env names; a shell or ``.env``
setting wins. :data:`POLICIES` names every method a config may select.
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from benchmarks.citynav.paths import REPO_ROOT
from benchmarks.citynav.run.flight_model import FlightModelConfig


class _Required:
    """Sentinel for a sim-setup knob that the named YAML must supply.

    Fields defaulted to ``_REQUIRED`` carry no usable value out of the
    dataclass; ``load_config`` raises and names every still-sentinel key
    plus the config-file path. The YAML is the single source of truth for
    sim setup, so a missing key fails loudly instead of falling back to a
    silent dataclass default.
    """

    def __repr__(self) -> str:  # pragma: no cover - debug aid only
        return "<REQUIRED-from-YAML>"


_REQUIRED = _Required()


@dataclass
class RunConfig:
    # The method that fills the seam between "episode loaded" and "stops
    # flown, target committed" (worlds/README.md §7). "worlds" is the paper's
    # engine; a baseline name routes the episode to ``baselines/<name>``.
    policy: str = "worlds"
    # Step budget per episode. Under the strict CityNav action space
    # (5m forward / 30deg turn / 2m altitude) an episode needs many
    # discrete steps to walk to several tour stops and descend. The
    # shipped configs/citynav.yaml supplies 200; this dataclass default
    # mirrors it so a config that omits the key still runs at the shipped
    # budget.
    max_steps: int = 200
    altitude_m: float = 50.0
    # SAM 3.1 detect-client knobs, forwarded verbatim to
    # ``SamDetectClient`` (see ``episode.make_perception``). ``color_palette`` is
    # the exception: it selects a module-global colour calibration.
    sam: dict = field(default_factory=dict)
    # Sensor identity. String = registered sensor (see
    # ``perception.sensor_spec.list_sensors``); dict = inline override.
    # YAML-authoritative (see _REQUIRED). CityNav runs use
    # ``nadir_1008_90``; its ``description`` is patched into the
    # Reasoner system prompts by ``episode.build_compiler`` (LIVE; it
    # shapes the prompts even though the ortho observation
    # ignores the intrinsics).
    sensor: str | dict = _REQUIRED  # type: ignore[assignment]
    # When True, load_graph attaches any co-located ``_mask_cache.npz``
    # sidecar that passes schema + fid hash validation. Skipped sidecars
    # warn and rebuild in-process.
    perception_resume_mask_cache: bool = True
    llm_model: str | None = None
    # The reasoning effort every reasoning call sends, a named rung or a
    # number (``0.99``). YAML-authoritative (see _REQUIRED); exported as
    # ``SEARCH_SAMPLING_REASONING_EFFORT``, which a shell setting overrides.
    reasoning_effort: str | float = _REQUIRED  # type: ignore[assignment]
    cell_size_m: float = 2.0
    success_radius_m: float = 20.0
    # Upstream start-altitude band [lo, hi] (paper SS3.2: random 100-150 m).
    # Sampled per episode deterministically (seeded by episode_id).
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
    # Kinematics for the discrete 6-action simulator that produces the
    # submittable trajectory. See benchmarks/citynav/run/flight_model.py.
    flight_model: FlightModelConfig = field(default_factory=FlightModelConfig)
    # Examiner knobs, exported to the ``SEARCH_EXAMINER*`` env vars
    # ``SearchLoopConfig.from_env`` reads (see ``_export_yaml_env``).
    examiner_enabled: bool = True
    examiner_timeout_s: float = 120.0
    # JPEG quality of the frames a baseline sends its model
    # (``baselines/seam.py``).
    examiner_jpeg_quality: int = 85
    # Tool-turn ceiling per reasoner-agent stop round. Forwarded as
    # ``SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP``.
    agent_max_tool_turns_per_stop: int = 6
    # Runtime examiner LLM calls in flight per tour stop. Forwarded as
    # ``SEARCH_EXAMINER_MAX_CONCURRENT`` when the YAML sets it; shell / .env
    # overrides win. Unset, the loop's own default applies
    # (``SearchLoopConfig.runtime_examiner_max_concurrent``), mirrored here.
    runtime_examiner_max_concurrent: int = 3
    #: The bake's rows grow with northing (tiles/roble_v1), so the grid
    #: compass reads a larger row as north; the image convention otherwise.
    rows_northward: bool = False
    # End-of-tour judge: max ``request_second_pass`` returns
    # tolerated before the next call uses the forced-commit tool
    # surface (``submit_final_target`` only). Forwarded as
    # ``SEARCH_JUDGE_MAX_EXTENSIONS``.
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
    # ``stop_round_deadline_s`` is a 3 h whole-Phase-C ceiling so a
    # legitimately long run isn't truncated; the per-call LLM timeout
    # is the inner-call gate.
    stop_round_deadline_s: float = 10800.0
    # Autocompact (LLM-summary context compaction). Per-stage budgets are
    # input-token caps; calls under budget pass through identity. ``enable``
    # toggles the whole subsystem. Values get exported as ``SEARCH_COMPACT_*``
    # env vars at startup so every LLM call site sees them; CLI / shell
    # overrides win because env vars are not overwritten when already set.
    compact: dict = field(default_factory=dict)
    # Reasoner-wait knobs. The compiler reads ``SEARCH_LAUNCH_L``,
    # ``SEARCH_KEEP_M`` and ``SEARCH_{INTERPRET,GROUND_AND_ASK}_DEADLINE_S``
    # directly from env, so the YAML keys translate to those env names via
    # ``_export_yaml_env`` when the config is loaded. Shell overrides win.
    ensemble: dict = field(default_factory=dict)


# The two budgets a call site reads, each named for the role it budgets: the
# Reasoner's transcript (``reasoner_budget``) and the Examiner's
# (``examiner_budget``).
_COMPACT_YAML_TO_ENV: dict[str, str] = {
    "enable": "SEARCH_COMPACT_ENABLE",
    "reasoner_budget": "SEARCH_COMPACT_REASONER_BUDGET",
    "examiner_budget": "SEARCH_COMPACT_EXAMINER_BUDGET",
    "tokenizer_name": "SEARCH_COMPACT_TOKENIZER_NAME",
}


# L and M (the Reasoners launched and kept), and the deadlines on their races.
_ENSEMBLE_YAML_TO_ENV: dict[str, str] = {
    "launch_l": "SEARCH_LAUNCH_L",
    "keep_m": "SEARCH_KEEP_M",
    "interpret_deadline_s": "SEARCH_INTERPRET_DEADLINE_S",
    "ground_and_ask_deadline_s": "SEARCH_GROUND_AND_ASK_DEADLINE_S",
}


# Top-level YAML knobs whose consumers read env vars (the compiler and
# ``SearchLoopConfig.from_env``), mapped to those env names.
_SCALAR_YAML_TO_ENV: dict[str, str] = {
    "examiner_enabled": "SEARCH_EXAMINER",
    "examiner_timeout_s": "SEARCH_EXAMINER_TIMEOUT_S",
    "judge_max_extensions": "SEARCH_JUDGE_MAX_EXTENSIONS",
    "agent_max_tool_turns_per_stop": "SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP",
    "runtime_examiner_max_concurrent": "SEARCH_EXAMINER_MAX_CONCURRENT",
    "rows_northward": "SEARCH_ROWS_NORTHWARD",
    "reasoning_effort": "SEARCH_SAMPLING_REASONING_EFFORT",
}


def _fmt_env(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _export_yaml_env(data: dict) -> None:
    """Export YAML-set knobs to the env vars their consumers read.

    The compiler (``SEARCH_LAUNCH_L``, ``SEARCH_KEEP_M`` and the deadlines),
    the compactor (``SEARCH_COMPACT_*``) and ``SearchLoopConfig.from_env`` read env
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
    "reasoning_effort",
    "sensor",
)
# Reasoner/deadline block. The compiler reads the ``SEARCH_*`` env vars
# these map to (see ``_ENSEMBLE_YAML_TO_ENV``); the ``ensemble:`` YAML block
# is the single source of truth, so every key must be present.
_REQUIRED_ENSEMBLE_KEYS: tuple[str, ...] = (
    "launch_l",
    "keep_m",
    "interpret_deadline_s",
    "ground_and_ask_deadline_s",
)


#: Every method the seam accepts, and the callable that flies an episode
#: under it, as ``"module:function"``. ``worlds`` is this tree's method, which
#: the runner flies itself (``None``). A baseline is named here, not imported:
#: the baselines build on the runner's public seam (``baselines/seam.py``
#: imports from :mod:`benchmarks.citynav.run.episode`), so the runner resolves
#: a baseline's entry by this name when an episode dispatches and never
#: imports the package that depends on it. A name outside this table is a typo
#: caught at config load, never a policy discovered missing mid-run.
POLICIES: dict[str, str | None] = {
    "worlds": None,
    "geonav": "baselines.seam:run_baseline_episode",
    "visa": "baselines.seam:run_baseline_episode",
}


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
    if cfg.policy not in POLICIES:
        raise RuntimeError(
            f"{src}: policy={cfg.policy!r} is not one of {list(POLICIES)}."
        )


@dataclass(frozen=True)
class ResolvedConfig:
    """A config file with its ``base:`` chain merged in: the settings the
    run obeys, and the files they came from."""

    mapping: dict
    chain: tuple[Path, ...]  # the file, then each base it rests on

    @property
    def sha256(self) -> str:
        """The run config's identity: a hash over the merged settings, so two
        files that resolve to the same settings are one config."""
        import hashlib

        text = json.dumps(self.mapping, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


def _override(base: dict, over: dict, where: str) -> dict:
    """``over`` merged onto ``base`` key by key, nested blocks included. A
    key the base does not declare is refused: an override changes settings,
    it never adds one, so a misspelt key cannot ride along unread."""
    out = dict(base)
    for key, value in over.items():
        if key not in base:
            raise RuntimeError(
                f"{where}: key {key!r} is not in its base config; an override "
                f"changes only the keys its base declares ({sorted(base)})."
            )
        if isinstance(value, dict) and isinstance(base[key], dict):
            out[key] = _override(base[key], value, f"{where}: {key}")
        else:
            out[key] = value
    return out


def _read_config(p: Path, chain: tuple[Path, ...]) -> tuple[dict, tuple[Path, ...]]:
    import yaml  # lazy; only required for config runs

    if p in chain:
        raise RuntimeError(f"{p}: base chain loops: {[str(c) for c in (*chain, p)]}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    base = data.pop("base", None)
    if base is None:
        return data, (*chain, p)
    base_path = (p.parent / str(base)).resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"{p}: base config {base!r} not found at {base_path}")
    base_data, full = _read_config(base_path, (*chain, p))
    return _override(base_data, data, str(p)), full


def resolve_config(path: str | Path | None) -> ResolvedConfig:
    """Read a run config and every config its ``base:`` names.

    A config either holds every key itself (``configs/citynav.yaml``, the
    control) or names ``base: <path relative to this file>`` and holds only
    the keys it changes. Bases chain; each override merges onto the base it
    names, nested blocks key by key."""
    if not path:
        raise RuntimeError(
            "a --config YAML is required; sim setup is YAML-authoritative. "
            "Pass --config configs/citynav.yaml (the shipped benchmark "
            "profile: the 100-150 m start band and the 200-action budget over "
            "the upstream view square, the paper's headline arm)."
        )
    candidates = [Path(path)]
    if not candidates[0].is_absolute():
        # Resolve against cwd first, then against the repo root so
        # ``--config configs/citynav.yaml`` works from the root and from
        # elsewhere.
        candidates.append(REPO_ROOT / path)
    for p in candidates:
        if p.exists():
            mapping, chain = _read_config(p.resolve(), ())
            return ResolvedConfig(mapping=mapping, chain=chain)
    raise FileNotFoundError(f"Config not found: tried {[str(p) for p in candidates]}")


def load_config(path: str | Path | None) -> RunConfig:
    """The run config at ``path``, its ``base:`` chain merged in
    (:func:`resolve_config`), checked and loaded, with its env-read knobs
    exported (``setdefault``: a shell setting wins).

    Refuses a key the config does not know, at the top level and in the
    ``flight_model``, ``compact`` and ``ensemble`` blocks, and a required
    key the chain does not supply, naming each and the file."""
    resolved = resolve_config(path)
    p = resolved.chain[0]
    data = dict(resolved.mapping)
    # Name unknown keys explicitly (with the config path) so the
    # dataclass splat does not raise a bare TypeError.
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
    # A block key no consumer reads would ride the config's sha into
    # the manifest while changing nothing; name it instead.
    for _block, _known in (("compact", _COMPACT_YAML_TO_ENV), ("ensemble", _ENSEMBLE_YAML_TO_ENV)):
        _stray = set(data.get(_block) or {}) - set(_known)
        if _stray:
            raise RuntimeError(
                f"{p}: unknown {_block} key(s) {sorted(_stray)}; this "
                f"release reads {sorted(_known)}."
            )
    cfg = RunConfig(**data)
    _validate_required(cfg, str(p))
    _export_yaml_env(data)
    return cfg
