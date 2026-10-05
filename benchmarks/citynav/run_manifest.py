"""The run's ONE machine-written record: ``run_manifest.json`` at the run root.

A config authored before a run is a promise; this manifest is evidence. It is
emitted at flight start -- after argv, endpoint discovery and episode selection
have resolved, before the first episode flies -- and its identity fields are
MEASURED, not copied from declarations: the served model and window come off
``/v1/models`` through the installed endpoint spec, the tile bake off its own
bytes. The record is self-contained (the config YAML is inlined, every path
resolved), so an appendix cites ``(manifest, git sha)`` and a reader chases
nothing.

Write-once semantics: the first emit writes the file; every re-entry into the
same run root (a resume, a second shard) verifies the current resolution
against it and REFUSES on identity drift -- a resumed run under a different
bake, model, config or selection is two runs wearing one run id. Git-sha drift
on resume is recorded, not refused: a mid-campaign fix is routine and the entry
makes it visible.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from pathlib import Path

from benchmarks import repo_provenance

SCHEMA = "worlds.run_manifest/v1"
MANIFEST_NAME = "run_manifest.json"

# The replay flies every stop the reasoner saw, in tour order, then the
# commit leg; the budget cuts wherever it cuts, and the pose it cuts at is
# the pose scored. A run flown under a replay that reserved or dropped legs
# answers a different question, so the ledger refuses to pair the two.
REPLAY_METHOD = {"replay_walk": "every_stop"}


class ManifestIdentityError(RuntimeError):
    """Two runs are wearing one run id, or a replay does not reproduce one."""


# Arm auditability: the load-bearing launcher pins must be readable off the
# run itself, never inferred from side-effect artifacts. Set-only (an unset
# flag stays absent), except the tile bake, which is RESOLVED -- a default-bake
# run has to prove its bake, not read as "unrecorded".
ARM_ENV_FLAGS = (
    "SEARCH_CITYNAV_TILES",
    # The perfect sensor hands the model every ground-truth footprint, so a
    # gt_perfect run is a diagnostic upper bound and never a headline. The
    # config refuses to load without this flag (``run_citynav
    # ._GT_DIAGNOSTIC_ACK_ENV``); stamping it here is what stops the resulting
    # number from later being quoted as one, because the manifest is where the
    # reader looks and a run that carries it says so in its own receipt.
    "SEARCH_ALLOW_GT_DIAGNOSTIC",
    # A baseline flown from a fixed height above ground (baselines/seam.py):
    # a diagnostic arm, never comparable to the protocol band.
    "BASELINE_START_AGL_M",
    "SEARCH_EXAMINER",
    "REASONER_COUNT",
    "SEARCH_N_LAUNCH",
    "SEARCH_STAGE2_KEEP_M",
    "SEARCH_DISABLE_WORLD_STATE",
    "SEARCH_FREEZE_GRAPH",
    "SEARCH_SKIP_RUNTIME",
    "SEARCH_PRIOR_DROPOUT_FRAC",
    "SEARCH_NAMES_ONLY_WORLD_STATE",
    "SEARCH_SAMPLING_TEMPERATURE",
    "SEARCH_SAMPLING_PRESENCE_PENALTY",
    "SEARCH_SAMPLING_REASONING_EFFORT",
    # A call that outruns its timeout is re-sent and resampled, so the
    # timeouts change what the reasoners answer on a slow serve.
    "SEARCH_REASONER_TIMEOUT_S",
    "SEARCH_EXAMINER_TIMEOUT_S",
)
# Set keys under these prefixes join the stamp the same way: a compaction
# budget changes what the reasoner sees, so it changes the arm.
ARM_ENV_PREFIXES = ("SEARCH_COMPACT_",)

# The audited ambient-env inventory: vars that select WHAT runs, toggle an arm,
# or place the work. Argv-selected facts (split, seed, limit, workers) are
# explicit manifest fields and do not ride this map.
AUDITED_ENV = (
    "BENCH_SAMPLE_SEED",
    "BENCH_SAMPLE_OFFSET",
    "CITYNAV_ROOT",
    "SEARCH_AGENTIC_PYTHON",
    "SEARCH_ALLOW_GT_DIAGNOSTIC",
    "SEARCH_CITYNAV_DATA",
    "SEARCH_CITYNAV_RGBD_DIR",
    "SEARCH_CITYNAV_TILES",
    "SEARCH_ENDPOINT_OFFLINE",
    "SEARCH_ENDPOINT_SPEC_OVERRIDE",
    "SEARCH_REASONER_URL",
    "SAM_SERVER_URL",
    "SAM_VIDEO_SERVER_URL",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "SITE_NAME",
    "SLURM_JOB_ID",
    "SLURM_JOB_NODELIST",
    "CUDA_VISIBLE_DEVICES",
)
AUDITED_ENV_PREFIXES = ("SEARCH_COMPACT_", "SEARCH_STAGE", "PERCEPTION_")
# Never recorded. An unverifiable field is a place the appendix can lie; a
# secret is a leak.
SECRET_ENV = frozenset({"LLM_API_KEY", "HF_TOKEN"})

# What two manifests must agree on to be the same run. Everything else (host,
# git sha, wall clock) may differ across a resume.
IDENTITY_KEYS: tuple[tuple[str, ...], ...] = (
    ("config_sha256",),
    ("split",),
    ("selection", "sample_seed"),
    ("selection", "sample_offset"),
    ("selection", "limit"),
    ("selection", "selection_sha"),
    ("endpoints", "model_id"),
    ("perception", "bake_sha256"),
    ("prompts", "prompt_sha256"),
    ("method", "replay_walk"),
    ("method", "phase_b"),
    ("method", "target_universe"),
    ("method", "examiner_view"),
    ("method", "stop_packet"),
    ("method", "prior_match"),
    ("method", "prior_percept"),
    ("method", "policy"),
)

# The modules whose bodies reach the model. Hashed as SOURCE, because the
# packets are assembled by code rather than declared as constants: a change
# anywhere in these files is a change the freeze claim has to admit.
# ponytail: file-granular, so an unrelated edit in one of these moves the hash.
# It never reports "unchanged" for a changed prompt, which is the direction
# that matters; narrow it by extracting the packets into data if the churn bites.
_PROMPT_SOURCES = (
    "worlds/search/reasoning/stage_prompts.py",
    "worlds/search/reasoning/examiner_agent.py",
    "worlds/search/reasoning/judge.py",
)


def arm_env_stamp() -> dict:
    """The set arm flags, plus the one resolution the comparability class
    stands on: the tile bake."""
    stamp = {k: os.environ[k] for k in ARM_ENV_FLAGS if os.environ.get(k, "") != ""}
    stamp.update(
        {k: v for k, v in os.environ.items()
         if k.startswith(ARM_ENV_PREFIXES) and v != ""}
    )
    if "SEARCH_CITYNAV_TILES" not in stamp:
        from benchmarks.citynav import paths

        stamp["SEARCH_CITYNAV_TILES"] = str(paths.TILES_DIR)
    return stamp


def _audited_env() -> dict:
    keys = set(AUDITED_ENV)
    keys.update(k for k in os.environ if k.startswith(AUDITED_ENV_PREFIXES))
    return {
        k: os.environ[k]
        for k in sorted(keys - SECRET_ENV)
        if os.environ.get(k) is not None
    }


def _policy_of(cfg) -> str:
    """The method behind the run: the config's ``policy``, ``worlds`` when the
    config predates the key."""
    return str(getattr(cfg, "policy", None) or "worlds")


def _reasoning_effort_of(policy: str) -> str:
    """What the policy sends as ``reasoning_effort``; ``server_default`` when
    it sends nothing. A serve-side dial is invisible to the argv, so the
    request-side one is the manifest's to stamp."""
    env = os.environ.get("SEARCH_SAMPLING_REASONING_EFFORT", "").strip()
    if policy == "worlds":
        return env or "server_default"
    from baselines.seam import REASONING_EFFORT

    # The arm's rung rides every call as the top-level field, over a policy's
    # own chat-template dial, so it is the effort the serve reads.
    return env or REASONING_EFFORT.get(policy) or "server_default"


def prompt_sha256(sensor_description: str = "", policy: str = "worlds") -> str:
    """One hash over every prompt body the model is served this run.

    A baseline's prompts live in ``baselines/<policy>/prompts.py`` and are
    hashed in place of the engine's.

    Prompts change in this fork -- the sensor string and the OSM prior packet
    both differ from the release -- so the freeze claim is a stamped hash, not
    a test that would have to be rewritten each time a packet moves.
    """
    from benchmarks.citynav.paths import REPO_ROOT

    h = hashlib.sha256()
    if policy == "worlds":
        sources: tuple[str, ...] = _PROMPT_SOURCES
    else:
        from baselines.seam import PROMPT_SOURCES

        sources = (PROMPT_SOURCES[policy],)
    for rel in sources:
        h.update(rel.encode())
        h.update(b"\0")
        try:
            h.update((REPO_ROOT / rel).read_bytes())
        except OSError:
            h.update(b"<missing>")
        h.update(b"\0")
    h.update(sensor_description.encode())
    return h.hexdigest()


def _endpoint_section() -> dict:
    """The installed endpoint spec: served facts as validated at startup.

    Empty when nothing was discovered -- a run that never probed says so
    rather than inventing a served model.
    """
    from worlds.llm.endpoint_spec import spec, spec_installed

    if not spec_installed():
        return {"discovered": False}
    s = spec()
    return {
        "discovered": True,
        "base_url": s.base_url,
        "model_id": s.model_id,
        "max_model_len": s.max_model_len,
        "server_declared_window": s.server_declared_window,
        "tokenizer": s.tokenizer_name,
        "output_reserve": s.output_reserve,
        "input_budget": s.input_budget,
        "max_output_tokens": s.max_output_tokens,
        "sam_url": s.sam_url,
    }


def _perception_section() -> dict:
    """Which bake this run flew, by path AND by content.

    Every other provenance check compares names. ``bake_sha256`` is the one
    content check, so a reader can tell two same-named bakes apart after the
    fact -- a retired bake once scored the same episodes 0.351 where the
    current one scored 0.169, and nothing failed.
    """
    from benchmarks.citynav import paths

    prior_sha = None
    try:
        prior_sha = json.loads(
            (Path(paths.TILES_DIR) / "bake.json").read_text()
        ).get("features_set_sha256")
    except Exception:  # noqa: BLE001 -- a bake without the stamp reads as unknown, never as passing
        prior_sha = None
    return {
        "tiles_dir_resolved": str(paths.TILES_DIR),
        "tile_bake": Path(paths.TILES_DIR).name,
        "bake_sha256": paths.bake_sha256(),
        # The prior's own identity: the sha over the source osm feature rows
        # the bake was built from, shared with the v2 bake it was baked from.
        "prior_sha256": prior_sha,
        "sam_url": os.environ.get("SAM_SERVER_URL") or os.environ.get(
            "SAM_VIDEO_SERVER_URL"
        ),
    }


def _method_section(cfg=None) -> dict:
    """What this engine does that the released one did not.

    Each entry is a measurement change, so a number carrying a different value
    here answers a different question and the ledger refuses to pair the two.
    """
    return {
        **REPLAY_METHOD,
        # The per-leaf image Examiner is gone; the stop feed is tour order.
        "phase_b": "deleted",
        # Which fids the Judge may commit and a reasoner may rank. Every
        # fid the runtime graph grounds, detections included; the
        # release closed the universe to the receipt's binding
        # candidates, which under an OSM-only prior held no car.
        "target_universe": "runtime_grounded",
        # What the examiner sees: one marked view per wedge, every mask on
        # the candidate's ground outlined and badged, a legend in the text,
        # and a verdict that may name the mark that IS the target.
        "examiner_view": "marked",
        # The stop packet lists every object segmented at the stop.
        "stop_packet": "detections_listed",
        # No detection is matched to or folded into a map feature.
        "prior_match": "none",
        # A map feature's colour is read off its projected footprint.
        "prior_percept": "projected_footprint",
        # How the segmenter's input is oriented at each stop. Heading rotation
        # lost the target row at two of five yaws, so the frame renders
        # north-up while the pose keeps its own heading for the replay. Read
        # off the run config, because the config is what the runner obeyed.
        "render_yaw": getattr(cfg, "render_yaw", "north_up"),
        # How the Find/Inspect tools answer a relation. ``baked`` means the
        # block's edges were built offline into the tile sidecars and the tools
        # read them; ``call_time`` means the geometry is computed per call. The
        # prior is the same either way and only the mechanism differs, but a
        # number is not comparable across the two, so it rides the manifest.
        "relations": os.environ.get("SEARCH_RELATIONS_MODE") or "baked",
        # The method behind the row. A baseline's number answers the
        # baseline's question, so two policies never pair as one arm.
        "policy": _policy_of(cfg),
        # The request-side thinking dial the policy sends on every call.
        "reasoning_effort": _reasoning_effort_of(_policy_of(cfg)),
    }


def build_manifest(
    *,
    out_root: Path,
    config_path: Path,
    split: str,
    sample_seed: int,
    sample_offset: int,
    limit: int,
    workers: int,
    run_id: str | None = None,
    episode_ids: list[str] | None = None,
    sensor_description: str = "",
    cfg=None,
    skip_done: list[str] | None = None,
    log=print,
) -> Path:
    """Compose the resolved record and land it (write-once, verify on resume).

    Every field is committed config, argv selection, runtime measurement, or
    derived -- never a bare ambient copy; ambient values appear only in the
    ``env`` map.
    """
    arm = arm_env_stamp()
    endpoints = _endpoint_section()
    ids = list(episode_ids or [])
    prov = repo_provenance(
        config_path=str(config_path),
        split=split,
        seed=sample_seed,
        limit=limit,
        search_flags=arm,
        served_model=endpoints.get("model_id"),
        served_build=endpoints.get("tokenizer"),
    )
    try:
        config_yaml = Path(config_path).read_text(encoding="utf-8")
    except OSError:
        config_yaml = None
    manifest = {
        "schema": SCHEMA,
        "created_ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        # The run's name is its out root; a manifest never carries a None id.
        "run_id": run_id or Path(out_root).name,
        "out_root": str(out_root),
        **prov,
        "config_yaml": config_yaml,
        "selection": {
            "sample_seed": sample_seed,
            "sample_offset": sample_offset,
            "limit": limit,
            "workers": workers,
            "episodes_n": len(ids),
            "selection_sha": hashlib.sha1("\n".join(ids).encode()).hexdigest()[:12],
        },
        "endpoints": endpoints,
        "perception": _perception_section(),
        "prompts": {
            "prompt_sha256": prompt_sha256(sensor_description, policy=_policy_of(cfg)),
            "sources": list(_PROMPT_SOURCES),
            "sensor_description": sensor_description or None,
        },
        "method": _method_section(cfg),
        "env": _audited_env(),
        "resumes": [],
    }
    # Roots whose finished episodes this run carries instead of re-flying.
    # Not an identity key: the slice is the identity, and which of it was
    # answered elsewhere is a fact about the campaign, recorded so the union
    # the readers take is written down where the rows are.
    manifest["skip_done"] = list(skip_done or [])
    return emit_or_verify(Path(out_root), manifest, log=log)


def _get(d: dict, keypath: tuple) -> object:
    cur: object = d
    for k in keypath:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def identity_drift(prior: dict, current: dict) -> list[str]:
    """The IDENTITY_KEYS on which two manifests disagree, named for the
    refusal message. Empty means the same run identity."""
    return [
        f"{'.'.join(kp)}: manifest={_get(prior, kp)!r} now={_get(current, kp)!r}"
        for kp in IDENTITY_KEYS
        if _get(prior, kp) != _get(current, kp)
    ]


def load_manifest(path: str | Path) -> dict:
    """A stored manifest, schema-checked. Loud on anything else -- a reader fed
    a random JSON must not half-work."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ManifestIdentityError(
            f"{path} is not a run manifest (schema="
            f"{data.get('schema') if isinstance(data, dict) else None!r}, "
            f"expected {SCHEMA!r})"
        )
    return data


def _write_atomic(path: Path, text: str) -> None:
    """Rename a complete file into place. Prepares run concurrently against one
    out_root, and a reader must never catch a half-written manifest."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def emit_or_verify(out_root: Path, manifest: dict, log=print) -> Path:
    """First entry writes the manifest; re-entry verifies identity and appends
    a ``resumes`` entry. Raises on drift -- the caller refuses the run."""
    path = Path(out_root) / MANIFEST_NAME
    if not path.exists():
        _write_atomic(path, json.dumps(manifest, indent=2, default=str) + "\n")
        log(f"run_manifest: wrote {path}")
        return path
    prior = load_manifest(path)
    drift = identity_drift(prior, manifest)
    if drift:
        raise ManifestIdentityError(
            "run_manifest identity drift -- a resumed run under a different "
            "bake, model, config or selection is two runs wearing one run id. "
            "Reconcile by hand (a new out_root for a new identity):\n  "
            + "\n  ".join(drift)
            + f"\n  manifest: {path}"
        )
    prior.setdefault("resumes", []).append(
        {
            "ts": manifest["created_ts"],
            "git_commit": manifest.get("git_commit"),
            "git_dirty": manifest.get("git_dirty"),
            "hostname": manifest.get("hostname"),
        }
    )
    _write_atomic(path, json.dumps(prior, indent=2, default=str) + "\n")
    log(f"run_manifest: identity verified, resume #{len(prior['resumes'])} recorded")
    return path
