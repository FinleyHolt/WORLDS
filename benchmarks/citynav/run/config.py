"""The run config: one YAML, its ``base:`` chain merged, read once per process.

``configs/citynav.yaml`` is the control and declares every key; none has a
default. Every other config names ``base: <path relative to the file>`` and holds only the keys its
arm changes (:func:`resolve_config`). :func:`load_config` refuses a key nothing
reads and a key the chain does not supply, and exports the keys the
method reads from the environment (the compiler, the compactor and
``SearchLoopConfig.from_env``) under their env names; a shell or ``.env``
setting wins. :data:`POLICIES` names every method a config may select.
"""

from __future__ import annotations

import dataclasses
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from benchmarks.citynav.paths import REPO_ROOT


@dataclass
class RunConfig:
    """Every key a run config sets. None has a default: the control
    (``configs/citynav.yaml``) declares each one, an override inherits it
    through ``base:``, and :func:`load_config` refuses a config that leaves
    one out."""

    # The method that fills the seam between "episode loaded" and "stops
    # flown, target committed" (worlds/README.md §7). "worlds" is the paper's
    # engine; a baseline name routes the episode to ``baselines/<name>``.
    policy: str
    # The replay's budget per episode, in CityNav's discrete actions
    # (5 m forward / 30 deg turn / 2 m altitude).
    max_steps: int
    # The flight harness's cruise altitude; a CityNav stop flies at the
    # episode's start altitude.
    altitude_m: float
    # SAM 3.1 detect-client knobs, forwarded verbatim to
    # ``SamDetectClient`` (see ``episode.make_perception``). ``color_palette`` is
    # the exception: it selects a module-global colour calibration.
    sam: dict
    # A registered sensor's name (``perception.sensor_spec.list_sensors``).
    # Its ``description`` is patched into the Reasoner system prompts by
    # ``episode.build_compiler``, so it shapes the prompts even though the
    # ortho observation ignores the intrinsics.
    sensor: str
    # The reasoning effort every reasoning call sends, a named rung or a
    # number (``0.99``); exported as ``SEARCH_SAMPLING_REASONING_EFFORT``,
    # which a shell setting overrides.
    reasoning_effort: str | float
    success_radius_m: float
    # Hard physical flight ceiling (paper caps at 200 m). The start altitude
    # (upstream's start z) and every stop's altitude are held to
    # [GROUND_LEVEL[map] + 1, altitude_cap_m].
    altitude_cap_m: float
    # Model-input size for the ortho crop. The native crop spans
    # ``10 * side_m`` pixels at 0.1 m/px (1799 px at 100 m over
    # birmingham_block_1, capped at 2048), then resamples to this square
    # size before SAM / overlays / VLM. 2016 is 2 x SAM 3.1's 1008 encoder
    # input, so the SAHI tiler feeds a 3x3 grid of native 1008 tiles 1:1.
    # Geometry is untouched (pixel->world keys off normalised coords).
    # ``null`` = the native crop at whatever size the altitude gives.
    rgb_upscale_px: int | None
    # Examiner knobs, exported to the ``SEARCH_EXAMINER*`` env vars
    # ``SearchLoopConfig.from_env`` reads (see ``_export_yaml_env``).
    examiner_enabled: bool
    examiner_timeout_s: float
    # Tool-turn ceiling per reasoner-agent stop round. Forwarded as
    # ``SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP``.
    agent_max_tool_turns_per_stop: int
    # Runtime examiner LLM calls in flight per tour stop. Forwarded as
    # ``SEARCH_EXAMINER_MAX_CONCURRENT``; a shell setting wins.
    runtime_examiner_max_concurrent: int
    # End-of-tour judge: max ``request_second_pass`` returns
    # tolerated before the next call uses the forced-commit tool
    # surface (``submit_final_target`` only). Forwarded as
    # ``SEARCH_JUDGE_MAX_EXTENSIONS``.
    judge_max_extensions: int
    # A whole-stop-round ceiling, so a legitimately long run isn't
    # truncated; the per-call LLM timeout is the inner-call gate.
    stop_round_deadline_s: float
    # Autocompact (LLM-summary context compaction). Per-stage budgets are
    # input-token caps; calls under budget pass through identity. Values get
    # exported as ``SEARCH_COMPACT_*`` env vars at startup so every LLM call
    # site sees them; a shell setting wins.
    compact: dict
    # Reasoner-wait knobs. The compiler reads ``SEARCH_LAUNCH_L``,
    # ``SEARCH_KEEP_M`` and ``SEARCH_{INTERPRET,GROUND_AND_ASK}_DEADLINE_S``
    # directly from env, so the YAML keys translate to those env names via
    # ``_export_yaml_env`` when the config is loaded. Shell overrides win.
    ensemble: dict


# The two budgets a call site reads, each named for the role it budgets: the
# Reasoner's transcript (``reasoner_budget``) and the Examiner's
# (``examiner_budget``).
_COMPACT_YAML_TO_ENV: dict[str, str] = {
    "reasoner_budget": "SEARCH_COMPACT_REASONER_BUDGET",
    "examiner_budget": "SEARCH_COMPACT_EXAMINER_BUDGET",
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
    "reasoning_effort": "SEARCH_SAMPLING_REASONING_EFFORT",
}


def _fmt_env(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _positive(raw: str) -> float:
    """Seconds a wait can take: above zero and at most
    ``threading.TIMEOUT_MAX`` (refuses NaN and infinity)."""
    value = float(raw)
    if not 0 < value <= threading.TIMEOUT_MAX:
        raise ValueError("must be a positive number of seconds, at most threading.TIMEOUT_MAX")
    return value


def _integer(floor: int | None = None):
    """An integer, at least ``floor`` when one is named."""
    words = "must be an integer" if floor is None else f"must be an integer >= {floor}"

    def parse(raw: str) -> int:
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(words) from None
        if floor is not None and value < floor:
            raise ValueError(words)
        return value
    return parse


def _switch(raw: str) -> bool:
    if raw.strip().lower() not in ("0", "1", "true", "false"):
        raise ValueError("must be one of 0, 1, true, false")
    return raw.strip().lower() in ("1", "true")


#: The named rungs of Inkling's ``reasoning_effort`` (``model_card``).
_EFFORT_RUNGS = ("none", "minimal", "low", "medium", "high", "max")


def _effort(raw: str) -> str:
    """An effort in one spelling, still a string (the serve parses it): a
    number in [0, 0.99] as Python writes the float (``"0.990"`` is
    ``"0.99"``), a named rung lowercased (``"None"`` is ``"none"``)."""
    text = raw.strip()
    try:
        effort = float(text)
    except ValueError:
        effort = None
    if effort is None and text.lower() in _EFFORT_RUNGS:
        return text.lower()
    if effort is None or not 0.0 <= effort <= 0.99:  # NaN fails the range too
        raise ValueError(f"must be {'|'.join(_EFFORT_RUNGS)} or a number in [0, 0.99]")
    return repr(effort + 0.0)  # -0.0 + 0.0 is 0.0


#: How each arm flag must parse, checked at load so no value flies under a
#: stamp that differs from what runs, and written back as it parsed so one
#: value has one spelling. The ranges of L, M and the Examiner concurrency
#: are checked by their own readers (``ensemble_sizes``, ``SearchLoopConfig``).
_ARM_FLAG_PARSERS = {
    "SEARCH_LAUNCH_L": _integer(),
    "SEARCH_KEEP_M": _integer(),
    "SEARCH_EXAMINER_MAX_CONCURRENT": _integer(),
    "SEARCH_SEED_BASE": _integer(),
    "SEARCH_REASONER_TIMEOUT_S": _positive,
    "SEARCH_EXAMINER_TIMEOUT_S": _positive,
    "SEARCH_INTERPRET_DEADLINE_S": _positive,
    "SEARCH_GROUND_AND_ASK_DEADLINE_S": _positive,
    "SEARCH_JUDGE_MAX_EXTENSIONS": _integer(0),
    "SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP": _integer(1),
    "SEARCH_EXAMINER": _switch,
    "SEARCH_COMPACT_REASONER_BUDGET": _integer(1),
    "SEARCH_COMPACT_EXAMINER_BUDGET": _integer(1),
    "PERCEPTION_MIN_VALID_DEPTH_PIXELS": _integer(1),
    "SEARCH_SAMPLING_REASONING_EFFORT": _effort,
}


def _export_yaml_env(data: dict) -> None:
    """Export YAML-set knobs to the env vars their consumers read.

    The compiler (``SEARCH_LAUNCH_L``, ``SEARCH_KEEP_M`` and the deadlines),
    the compactor (``SEARCH_COMPACT_*``) and ``SearchLoopConfig.from_env`` read env
    vars directly, so the YAML values must land in the environment
    before the compiler / loop are built. ``setdefault`` preserves the
    shell-overrides-win contract. A key set to ``null`` is not exported.
    Runs after ``_missing_keys``, so both blocks are dicts.
    """
    blocks: tuple[tuple[dict, dict[str, str]], ...] = (
        (data["ensemble"], _ENSEMBLE_YAML_TO_ENV),
        (data["compact"], _COMPACT_YAML_TO_ENV),
        (data, _SCALAR_YAML_TO_ENV),
    )
    for src, mapping in blocks:
        for key, env_name in mapping.items():
            val = src.get(key)
            if val is not None:
                os.environ.setdefault(env_name, _fmt_env(val))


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


def _missing_keys(data: dict) -> list[str]:
    """The keys a config leaves out: every :class:`RunConfig` field, and
    every key of the ``compact`` and ``ensemble`` blocks."""
    missing = [f.name for f in dataclasses.fields(RunConfig) if f.name not in data]
    for block, known in (("compact", _COMPACT_YAML_TO_ENV), ("ensemble", _ENSEMBLE_YAML_TO_ENV)):
        have = data.get(block) if isinstance(data.get(block), dict) else {}
        missing += [f"{block}.{k}" for k in known if k not in have]
    return missing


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
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(f"{p}: {type(exc).__name__}: {' '.join(str(exc).split())}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"{p}: holds a YAML {type(data).__name__}, not a mapping of config keys")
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

    A config either declares its keys itself (``configs/citynav.yaml``, the
    control) or names ``base: <path relative to this file>`` and holds only
    the keys it changes. Bases chain; each override merges onto the base it
    names, nested blocks key by key."""
    if not path:
        raise RuntimeError(
            "a --config YAML is required; sim setup is YAML-authoritative. "
            "Pass --config configs/citynav.yaml (the shipped benchmark "
            "profile: the 200-action budget over the upstream view square, "
            "the paper's headline arm)."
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
    ``compact`` and ``ensemble`` blocks, and a key the chain does not
    supply, naming each and the file; and an effective M outside
    ``[1, L]`` or Examiner concurrency below one."""
    resolved = resolve_config(path)
    p = resolved.chain[0]
    data = dict(resolved.mapping)
    # Name unknown keys explicitly (with the config path) so the
    # dataclass splat does not raise a bare TypeError.
    _unknown = set(data) - {f.name for f in dataclasses.fields(RunConfig)}
    if _unknown:
        raise RuntimeError(
            f"{p}: unknown config key(s) {sorted(_unknown)}; RunConfig "
            "(benchmarks/citynav/run/config.py) reads none of them, so "
            "remove them."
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
    missing = _missing_keys(data)
    if missing:
        raise RuntimeError(
            f"{p}: missing key(s) {missing}; every key is the config's: add them "
            "to it, or name configs/citynav.yaml as its base."
        )
    cfg = RunConfig(**data)
    if cfg.policy not in POLICIES:
        raise RuntimeError(f"{p}: policy={cfg.policy!r} is not one of {list(POLICIES)}.")
    try:
        _positive(cfg.stop_round_deadline_s)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{p}: stop_round_deadline_s={cfg.stop_round_deadline_s!r}: {exc}") from None
    _export_yaml_env(data)
    # The effective values, shell overrides included, as the compiler and
    # the loop read them: refused here rather than flown under a stamp
    # that differs from what runs.
    from worlds.search.loop_state import SearchLoopConfig
    from worlds.search.reasoning.compiler import ensemble_sizes

    for name, parse in _ARM_FLAG_PARSERS.items():
        raw = os.environ.get(name)
        if raw is not None:
            try:
                os.environ[name] = _fmt_env(parse(raw))
            except ValueError as exc:
                raise RuntimeError(f"{p}: {name}={raw!r}: {exc}") from None
    try:
        ensemble_sizes()
        SearchLoopConfig.from_env()
    except ValueError as exc:
        raise RuntimeError(f"{p}: {exc}") from None
    return cfg


def compacting_roles(cfg: RunConfig) -> tuple[str, ...]:
    """The roles whose transcripts compact under ``cfg``, as the loop reads
    the Examiner switch: none for a baseline, the Reasoner under WORLDS, and
    the Examiner too when it runs."""
    if cfg.policy != "worlds":
        return ()
    from worlds.search.loop_state import SearchLoopConfig

    return ("reasoner", "examiner") if SearchLoopConfig.from_env().examiner_enabled else ("reasoner",)
