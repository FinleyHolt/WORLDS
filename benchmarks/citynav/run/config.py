"""The run config: one YAML, its ``base:`` chain merged, read once per process.

``configs/citynav.yaml`` is the control and declares every key; every other
config names ``base: <path relative to the file>`` and holds only the keys
its arm changes. :func:`load_config` exports the keys the method reads from
the environment under their env names; a shell or ``.env`` setting wins.
"""

from __future__ import annotations

import dataclasses
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from benchmarks.citynav.paths import REPO_ROOT
from worlds.llm.model_card import CARDS


@dataclass
class RunConfig:
    """Every key a run config sets; none has a default."""

    # A :data:`POLICIES` name: "worlds", or a baseline (worlds/README.md §7).
    policy: str
    # The replay's budget per episode, in CityNav's discrete actions
    # (5 m forward / 30 deg turn / 2 m altitude).
    max_steps: int
    # The flight harness's cruise altitude; a CityNav stop flies at the
    # episode's start altitude.
    altitude_m: float
    # SAM 3.1 detect-client knobs, forwarded verbatim to ``SamDetectClient``.
    sam: dict
    # A registered sensor's name (``perception.sensor_spec.list_sensors``).
    # Its ``description`` goes into the Reasoner system prompts; the ortho
    # observation ignores its intrinsics.
    sensor: str
    # The reasoning effort every reasoning call sends, a named rung or a
    # number (``0.99``).
    reasoning_effort: str | float
    success_radius_m: float
    # Hard physical flight ceiling (paper caps at 200 m). The start altitude
    # (upstream's start z) and every stop's altitude are held to
    # [GROUND_LEVEL[map] + 1, altitude_cap_m].
    altitude_cap_m: float
    # Model-input side, in px, the ortho crop (0.1 m/px native) is resampled
    # to before SAM, overlays and the VLM. 2016 is 2 x SAM 3.1's 1008 encoder
    # input, so the SAHI tiler feeds a 3x3 grid of native 1008 tiles 1:1.
    # At least one tile, so every tile is fed 1:1.
    rgb_upscale_px: int
    examiner_enabled: bool
    examiner_timeout_s: float
    # Tool-turn ceiling per Reasoner stop round.
    agent_max_tool_turns_per_stop: int
    # Examiner calls in flight per tour stop.
    runtime_examiner_max_concurrent: int
    # The Judge's ``request_second_pass`` returns before it may only commit.
    judge_max_extensions: int
    # A whole-stop-round ceiling; the per-call LLM timeout is the inner gate.
    stop_round_deadline_s: float
    # Compaction: per-role input-token budgets (``_COMPACT_YAML_TO_ENV``).
    compact: dict
    # L, M and the pre-flight deadlines (``_ENSEMBLE_YAML_TO_ENV``).
    ensemble: dict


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

#: ``SamDetectClient``'s knobs, the ``sam`` block's keys.
_SAM_KEYS = ("score_threshold", "min_area_px", "max_per_step", "sahi_overlap", "sahi_nms_iou")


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
    """Above zero and at most ``threading.TIMEOUT_MAX``, the longest a wait
    can take in seconds (refuses NaN and infinity)."""
    value = float(raw)
    if not 0 < value <= threading.TIMEOUT_MAX:
        raise ValueError("must be a positive number, at most threading.TIMEOUT_MAX")
    return value


def _fraction(raw: float) -> float:
    """A number in [0, 1] (refuses NaN)."""
    value = float(raw)
    if not 0 <= value <= 1:
        raise ValueError("must be a number in [0, 1]")
    return value


def _overlap(raw: float) -> float:
    """A number in [0, 1): at 1 the SAHI tiler steps one pixel per tile."""
    value = _fraction(raw)
    if value == 1:
        raise ValueError("must be a number in [0, 1)")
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


#: The named rungs of Inkling's ``reasoning_effort`` and of every card that
#: names its own; discovery refuses one the served model's card does not
#: take (``model_card``).
_EFFORT_RUNGS = tuple(dict.fromkeys((
    "none", "minimal", "low", "medium", "high", "max",
    *(rung for card in CARDS.values() for rung in card.efforts or ()))))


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


#: How each arm flag must parse, checked at load and written back as parsed
#: so one value has one spelling. L, M and the Examiner concurrency ranges
#: are checked by their readers (``ensemble_sizes``, ``SearchLoopConfig``).
_ARM_FLAG_PARSERS = {
    "SEARCH_LAUNCH_L": _integer(),
    "SEARCH_KEEP_M": _integer(),
    "SEARCH_EXAMINER_MAX_CONCURRENT": _integer(),
    "SEARCH_REASONER_TIMEOUT_S": _positive,
    "SEARCH_EXAMINER_TIMEOUT_S": _positive,
    "SEARCH_INTERPRET_DEADLINE_S": _positive,
    "SEARCH_GROUND_AND_ASK_DEADLINE_S": _positive,
    "SEARCH_JUDGE_MAX_EXTENSIONS": _integer(0),
    "SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP": _integer(1),
    "SEARCH_EXAMINER": _switch,
    "SEARCH_COMPACT_REASONER_BUDGET": _integer(1),
    "SEARCH_COMPACT_EXAMINER_BUDGET": _integer(1),
    "SEARCH_SAMPLING_REASONING_EFFORT": _effort,
}


def _export_yaml_env(data: dict) -> None:
    """Export YAML-set knobs to the env vars their consumers read, before
    the compiler and loop are built (``setdefault``: a shell setting wins;
    a ``null`` is not exported)."""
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


#: Every method a config may select, and the ``"module:function"`` that
#: flies an episode under it (``None``: the runner flies ``worlds`` itself).
#: A baseline is named, not imported, since the baselines import the runner.
POLICIES: dict[str, str | None] = {
    "worlds": None,
    "geonav": "baselines.seam:run_baseline_episode",
    "visa": "baselines.seam:run_baseline_episode",
}


def _key_problem(data: dict, p: Path) -> str | None:
    """Why the config at ``p`` is refused (a key nothing reads, at the top
    level or in the ``compact``, ``ensemble`` and ``sam`` blocks, one of
    those blocks that is not a mapping, or a key the chain does not supply),
    or ``None``."""
    fields = [f.name for f in dataclasses.fields(RunConfig)]
    blocks = (("compact", _COMPACT_YAML_TO_ENV), ("ensemble", _ENSEMBLE_YAML_TO_ENV), ("sam", _SAM_KEYS))
    unknown = set(data) - set(fields)
    if unknown:
        return (f"{p}: unknown config key(s) {sorted(unknown)}; RunConfig "
                "(benchmarks/citynav/run/config.py) reads none of them, so remove them.")
    for block, known in blocks:
        if block in data and not isinstance(data[block], dict):
            return f"{p}: {block} must be a mapping of {sorted(known)}, not {data[block]!r}"
        stray = set(data.get(block, {})) - set(known)
        if stray:
            return f"{p}: unknown {block} key(s) {sorted(stray)}; this release reads {sorted(known)}."
    missing = [name for name in fields if name not in data]
    for block, known in blocks:
        missing += [f"{block}.{k}" for k in known if k not in data.get(block, {})]
    if missing:
        return (f"{p}: missing key(s) {missing}; every key is the config's: add them "
                "to it, or name configs/citynav.yaml as its base.")
    return None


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
    """``over`` merged onto ``base`` key by key, nested blocks included; a
    key the base does not declare is refused."""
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


def resolve_config(path: str | Path) -> ResolvedConfig:
    """Read a run config and every config its ``base:`` chain names."""
    candidates = [Path(path)]
    if not candidates[0].is_absolute():
        # cwd first, then the repo root.
        candidates.append(REPO_ROOT / path)
    for p in candidates:
        if p.exists():
            mapping, chain = _read_config(p.resolve(), ())
            return ResolvedConfig(mapping=mapping, chain=chain)
    raise FileNotFoundError(f"Config not found: tried {[str(p) for p in candidates]}")


def load_config(path: str | Path) -> RunConfig:
    """The run config at ``path``, merged, checked and loaded, with its
    env-read knobs exported. Refuses an unknown or missing key
    (:func:`_key_problem`); the policy, the replay budget, the success
    radius, the altitudes, the model-input side, the stop-round deadline and
    the ``sam`` values out of their readers' range or written as a string, a
    bool, or a fraction where an integer is read; and an arm flag's
    effective value (shell overrides included) its reader would refuse."""
    resolved = resolve_config(path)
    p = resolved.chain[0]
    data = dict(resolved.mapping)
    problem = _key_problem(data, p)
    if problem:
        raise RuntimeError(problem)
    cfg = RunConfig(**data)
    from worlds.perception.sam.detect_client import SAM_INPUT_SIZE

    if cfg.policy not in POLICIES:
        raise RuntimeError(f"{p}: policy={cfg.policy!r} is not one of {list(POLICIES)}.")
    if type(cfg.rgb_upscale_px) is not int or cfg.rgb_upscale_px < SAM_INPUT_SIZE:
        raise RuntimeError(
            f"{p}: rgb_upscale_px={cfg.rgb_upscale_px!r}: the model-input side is a whole "
            f"number of px, at least one SAM tile ({SAM_INPUT_SIZE})."
        )
    for key, value, parse in [
        ("stop_round_deadline_s", cfg.stop_round_deadline_s, _positive),
        ("max_steps", cfg.max_steps, _integer(1)),
        ("success_radius_m", cfg.success_radius_m, _positive),
        ("altitude_m", cfg.altitude_m, _positive),
        ("altitude_cap_m", cfg.altitude_cap_m, _positive),
        ("sam.score_threshold", cfg.sam["score_threshold"], _fraction),
        ("sam.sahi_overlap", cfg.sam["sahi_overlap"], _overlap),
        ("sam.sahi_nms_iou", cfg.sam["sahi_nms_iou"], _fraction),
        ("sam.min_area_px", cfg.sam["min_area_px"], _integer(0)),
        ("sam.max_per_step", cfg.sam["max_per_step"], _integer(1)),
    ]:
        try:
            if isinstance(value, (str, bool)) or parse(value) != value:
                raise ValueError("must be a number in the config, not a string, a bool, "
                                 "or a fraction where an integer is read")
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError(f"{p}: {key}={value!r}: {exc}") from None
    _export_yaml_env(data)
    # The effective values, shell overrides included, as their readers parse them.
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
