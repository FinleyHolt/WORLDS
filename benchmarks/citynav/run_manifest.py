"""The run's ONE machine-written record: ``run_manifest.json`` at the run root.

Emitted before the first episode flies, its identity fields MEASURED rather
than copied from declarations: the served model and window off
``/v1/models``, the tile bake off its own bytes; the resolved config is
inlined. Write-once: a resume into the same root verifies the current
resolution against it and refuses on drift in :data:`IDENTITY_KEYS`; git-sha
drift is recorded in the resume's entry, not refused.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import socket
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

from benchmarks import repo_provenance
from benchmarks.citynav.episodes import EPISODES_JSONL
from worlds.search.reasoning.workdir import write_json_atomic

SCHEMA = "worlds.run_manifest/v1"
MANIFEST_NAME = "run_manifest.json"


class ManifestIdentityError(RuntimeError):
    """Two runs are wearing one run id, or a run's inputs cannot be named."""


# The arm's settings as the run resolved them (``search_env_flags``); an
# unset flag stays absent.
ARM_ENV_FLAGS = (
    "SEARCH_EXAMINER",
    "SEARCH_LAUNCH_L",
    "SEARCH_KEEP_M",
    "SEARCH_SAMPLING_REASONING_EFFORT",
    "SEARCH_SEED_BASE",
    "SEARCH_REASONER_TIMEOUT_S",
    "SEARCH_EXAMINER_TIMEOUT_S",
    "SEARCH_INTERPRET_DEADLINE_S",
    "SEARCH_GROUND_AND_ASK_DEADLINE_S",
    "SEARCH_JUDGE_MAX_EXTENSIONS",
    "SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP",
    "SEARCH_EXAMINER_MAX_CONCURRENT",
    "SEARCH_COMPACT_REASONER_BUDGET",
    "SEARCH_COMPACT_EXAMINER_BUDGET",
    "PERCEPTION_MIN_VALID_DEPTH_PIXELS",
)

# The ambient environment the run records (``env``), where set.
AUDITED_ENV = (
    "CITYNAV_ROOT",
    "SEARCH_CITYNAV_RGBD_DIR",
    "SEARCH_CITYNAV_TILES",
    "SEARCH_COMPACT_TOKENIZER_NAME",
    "SEARCH_ENDPOINT_SPEC_OVERRIDE",
    "SEARCH_REASONER_URL",
    "SAM_SERVER_URL",
    "SLURM_JOB_ID",
    "SLURM_JOB_NODELIST",
    "CUDA_VISIBLE_DEVICES",
    # run/cli.py::WORKER_THREAD_ENV
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENCV_FOR_THREADS_NUM",
    "RAYON_NUM_THREADS",
    "MALLOC_ARENA_MAX",
)

# What two manifests must agree on to be the same run. Everything else (host,
# git sha, wall clock) may differ across a resume.
IDENTITY_KEYS: tuple[tuple[str, ...], ...] = (
    ("config_sha256",),
    ("scoring_sha256",),
    ("split",),
    ("selection", "sample_seed"),
    ("selection", "sample_offset"),
    ("selection", "limit"),
    ("selection", "selection_sha"),
    ("endpoints", "model_id"),
    ("endpoints", "wire_model_id"),
    ("endpoints", "max_model_len"),
    ("endpoints", "sam_model_id"),
    ("endpoints", "tokenizer_sha256"),
    ("packages", "ortools"),
    ("packages", "opencv"),
    ("perception", "bake_sha256"),
    ("inputs", "split_sha256"),
    ("inputs", "ortho_rasters"),
    ("prompts", "prompt_sha256"),
    ("search_env_flags",),
    ("method", "policy"),
)


#: The method's trees a baseline serves through: the LLM client builds its
#: request bodies and message content (``worlds/llm``), and perception crops
#: its frames and segments the masks it marks (``worlds/perception``, with the
#: mask codec in ``worlds/util`` and the prior's categories and grid in
#: ``worlds/sws``).
SUBSTRATE_TREES = ("worlds/llm", "worlds/perception", "worlds/util", "worlds/sws")
#: The search modules the seam reads a tour stop and writes a commit
#: through.
SEAM_METHOD_SOURCES = (
    "worlds/search/feature_tour.py",
    "worlds/search/commit_decision.py",
    "worlds/search/reasoning/workdir.py",
)

#: The harness modules whose code decides what reaches a model, beside the
#: trees that build the served text itself. Every other harness module runs
#: before or after the model, or its input is hashed by content elsewhere.
HARNESS_PROMPT_SOURCES = (
    "benchmarks/citynav/dataset.py",
    "benchmarks/citynav/run/block.py",
    "benchmarks/citynav/run/config.py",
    "benchmarks/citynav/run/episode.py",
    "benchmarks/citynav/run/episode_setup.py",
    "benchmarks/citynav/run/preflight.py",
    "benchmarks/citynav/run/pass_sweep.py",
    "benchmarks/citynav/run/perceive.py",
    "benchmarks/citynav/run/stop_round.py",
    "benchmarks/citynav/run/adjudicate.py",
    "benchmarks/flight/harness.py",
)


#: The harness modules that turn the method's commit into a score; their
#: hash is ``scoring_sha256``, since a constant there moves every score and
#: no config.
SCORING_SOURCES = (
    "benchmarks/citynav/run/replay.py",
    "benchmarks/citynav/run/action_snap.py",
    "benchmarks/citynav/run/finish.py",
    "benchmarks/citynav/scoring.py",
)


def _git_checkout() -> bool:
    """Whether the repo root is the top of a git checkout."""
    from benchmarks.citynav.paths import REPO_ROOT

    try:
        top = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return top.returncode == 0 and Path(top.stdout.strip()).resolve() == Path(REPO_ROOT).resolve()


def _tracked(trees: Sequence[str]) -> list[str]:
    """Every file under ``trees`` (repo-relative), as git tracks it; outside a
    git checkout, every file on disk but bytecode (:func:`prompt_sources_listed_by`)."""
    from benchmarks.citynav.paths import REPO_ROOT

    if _git_checkout():
        listed = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--", *trees],
                                capture_output=True, timeout=30, check=True)
        return sorted(f for f in listed.stdout.decode("utf-8").split("\0") if f)
    return sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for tree in trees for p in (REPO_ROOT / tree).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )


def prompt_sources_listed_by() -> str:
    """How :func:`prompt_sources` listed the trees' files, as the manifest
    records it: git's tracked files, or, outside a git checkout, every file
    on disk, where an untracked file moves the hash too."""
    if _git_checkout():
        return "git ls-files"
    return "every file on disk: not a git checkout"


def prompt_sources(policy: str) -> tuple[str, ...]:
    """The source files whose bodies can reach the model under ``policy``,
    hashed as source because the prompts are assembled by code: for the
    engine, every tracked file under ``worlds/``; for a baseline, its
    ``baselines/<policy>/`` tree, ``baselines/seam.py``, and the method code
    it serves through (:data:`SUBSTRATE_TREES`, :data:`SEAM_METHOD_SOURCES`);
    for both, :data:`HARNESS_PROMPT_SOURCES`. An unrelated edit moves the
    hash too, the safe direction.
    """
    from benchmarks.citynav.paths import REPO_ROOT

    if policy == "worlds":
        if not (REPO_ROOT / "worlds").is_dir():
            raise ValueError(f"policy {policy!r} has no source tree at {REPO_ROOT / 'worlds'}")
        files = _tracked(["worlds"])
    else:
        root = REPO_ROOT / "baselines" / policy
        if not root.is_dir():
            raise ValueError(f"policy {policy!r} has no source tree at {root}")
        files = _tracked([f"baselines/{policy}"]) + ["baselines/seam.py", *SEAM_METHOD_SOURCES]
        files += _tracked(SUBSTRATE_TREES)
    files += list(HARNESS_PROMPT_SOURCES)
    return tuple(files)


def arm_env_stamp() -> dict:
    """The arm's settings as the run resolved them: every set
    :data:`ARM_ENV_FLAGS` key, and ``SEARCH_REASONER_TIMEOUT_S`` always, as
    the transport resolves it, so a run that names the default and one that
    leaves it unset stamp the same arm."""
    from worlds.llm.http import reasoner_timeout_s

    stamp = {k: os.environ[k] for k in ARM_ENV_FLAGS if os.environ.get(k, "") != ""}
    stamp["SEARCH_REASONER_TIMEOUT_S"] = f"{reasoner_timeout_s():g}"
    return dict(sorted(stamp.items()))


def _audited_env() -> dict:
    return {k: os.environ[k] for k in AUDITED_ENV if k in os.environ}


def _reasoning_effort() -> str:
    """The reasoning effort every reasoning call of the run sends, as the
    config's load exported it or the shell overrode it."""
    effort = os.environ.get("SEARCH_SAMPLING_REASONING_EFFORT", "").strip()
    if not effort:
        raise ManifestIdentityError(
            "SEARCH_SAMPLING_REASONING_EFFORT is unset: load the run config, which "
            "declares `reasoning_effort`, before writing the manifest"
        )
    return effort


def prompt_sha256(sensor_description: str, policy: str) -> str:
    """One hash over :func:`prompt_sources` and the sensor string patched
    into the prompts."""
    return _sources_sha256(prompt_sources(policy), sensor_description.encode())


def scoring_sha256() -> str:
    """One hash over the replay and scoring modules (:data:`SCORING_SOURCES`)."""
    return _sources_sha256(SCORING_SOURCES)


def _sources_sha256(files: Sequence[str], tail: bytes = b"") -> str:
    """sha256 over each repo-relative file's name and bytes, then ``tail``."""
    from benchmarks.citynav.paths import REPO_ROOT

    h = hashlib.sha256()
    for rel in files:
        h.update(rel.encode())
        h.update(b"\0")
        try:
            h.update((REPO_ROOT / rel).read_bytes())
        except OSError:
            h.update(b"<missing>")
        h.update(b"\0")
    h.update(tail)
    return h.hexdigest()


#: The packages whose loaded versions the manifest records, by module.
_PACKAGE_MODULES = {
    "numpy": "numpy", "opencv": "cv2", "pillow": "PIL", "ortools": "ortools",
    "scipy": "scipy", "shapely": "shapely", "transformers": "transformers",
    "tokenizers": "tokenizers", "httpx": "httpx",
}


def packages_section() -> dict:
    """The Python and package versions this process loaded. ortools and
    opencv are identity (:data:`IDENTITY_KEYS`): CP-SAT's covers differ
    between ortools releases, and OpenCV 4's ``warpAffine`` differs from 5's
    on about half the pixels of an ortho crop."""
    versions = {"python": platform.python_version()}
    for name, module in _PACKAGE_MODULES.items():
        versions[name] = str(importlib.import_module(module).__version__)
    return versions


def _endpoint_section() -> dict:
    """The installed endpoint spec, as validated at startup; empty when
    nothing was discovered."""
    from worlds.llm.endpoint_spec import spec, spec_installed

    if not spec_installed():
        return {}
    s = spec()
    return {
        "model_id": s.model_id,
        # The id every request is sent under: an operator's LLM_MODEL wins
        # over the served id discovery exports.
        "wire_model_id": os.environ.get("LLM_MODEL") or s.model_id,
        "max_model_len": s.max_model_len,
        "tokenizer": s.tokenizer_name,
        "tokenizer_sha256": s.tokenizer_sha256,
        "sam_model_id": s.sam_model_id,
    }


def _perception_section() -> dict:
    """Which bake this run flew, by path AND by content: two bakes of one
    name score the same episodes differently, and ``bake_sha256`` tells them
    apart where a name cannot."""
    from benchmarks.citynav import paths

    tiles_dir = paths.tiles_dir()
    return {
        "tiles_dir_resolved": str(tiles_dir),
        "tile_bake": tiles_dir.name,
        "bake_sha256": paths.bake_sha256(tiles_dir),
    }


def _file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


#: Beside the rasters: ``sha256sum *.png *.tif``, as ``scripts/bake_data.sh``
#: step 1 writes it.
RASTER_SUMS = "SHA256SUMS"


def blocks_of(episode_ids) -> set[str]:
    """The blocks ``episode_ids`` fly over (``<block>::<ann>#<row>``)."""
    return {str(eid).split("::", 1)[0] for eid in episode_ids}


def ortho_raster_sums(rgbd: Path, blocks: set[str] | None = None) -> dict[str, str]:
    """Each raster's sha256 by file name, read off :data:`RASTER_SUMS` in
    ``rgbd`` (hashed once, when bake step 1 writes them), over the rasters of
    ``blocks`` (every raster when ``None``); ``{}`` when there are none.
    Raises :class:`ManifestIdentityError` when the sums are missing or do
    not list exactly those rasters.
    """

    def counted(name: str) -> bool:
        return blocks is None or Path(name).stem in blocks

    rasters = sorted(
        f.name for f in rgbd.iterdir() if f.suffix in (".png", ".tif") and counted(f.name)
    ) if rgbd.is_dir() else []
    if not rasters:
        return {}
    sums_file = rgbd / RASTER_SUMS
    fix = (f"run scripts/bake_data.sh step 1, or write them where the rasters are: "
           f"(cd {rgbd} && sha256sum *.png *.tif > {RASTER_SUMS})")
    try:
        lines = sums_file.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ManifestIdentityError(
            f"no {RASTER_SUMS} beside the rasters in {rgbd}: the manifest names the rasters "
            f"by their checksums; {fix}") from exc
    sums = {}
    for line in lines:
        digest, _, name = line.strip().partition(" ")
        name = name.strip().lstrip("*")
        if digest and counted(name):
            sums[name] = digest
    unlisted, gone = sorted(set(rasters) - set(sums)), sorted(set(sums) - set(rasters))
    if unlisted or gone:
        raise ManifestIdentityError(
            f"{sums_file} does not list the rasters beside it (unlisted: {unlisted}; "
            f"listed but absent: {gone}); {fix}")
    return dict(sorted(sums.items()))


def inputs_section(split: str, *, blocks: set[str] | None = None, strict: bool = False) -> dict:
    """What the run scores against besides the bake, by content: the split's
    sha256 and the rasters' sums (:func:`ortho_raster_sums`). An absent
    split reads as ``None``; rasters without sums are ``None`` too, or
    refused when ``strict``.
    """
    from benchmarks.citynav import paths

    split_file = paths.split_path(split)
    split_sha = _file_sha256(split_file)
    upstream_sha = paths.UPSTREAM_SPLIT_SHA256.get(split)
    rgbd = paths.rgbd_dir()
    try:
        rasters = ortho_raster_sums(rgbd, blocks)
    except ManifestIdentityError:
        if strict:
            raise
        rasters = None
    return {
        "split_file": str(split_file),
        "split_sha256": split_sha,
        # Whether the selection is the paper's: ``None`` for a split the
        # paper drew no selection from.
        "split_upstream_sha256": upstream_sha,
        "split_matches_upstream": None if upstream_sha is None else split_sha == upstream_sha,
        "ortho_rasters_dir": str(rgbd),
        "ortho_rasters": rasters,
    }


def _method_section(cfg) -> dict:
    """What the run measures with: the policy and the reasoning effort (whose
    identity is its flag in ``search_env_flags``)."""
    return {
        "policy": cfg.policy,
        "reasoning_effort": _reasoning_effort(),
    }


def build_manifest(*, out_root: Path, log=print, **run) -> None:
    """Compose the run's record (:func:`compose_manifest`) and land it
    (write-once, verify on resume)."""
    emit_or_verify(Path(out_root), compose_manifest(log=log, **run), log=log)


def compose_manifest(
    *,
    config_path: Path,
    split: str,
    sample_seed: int,
    sample_offset: int,
    limit: int,
    episode_ids: list[str] | None = None,
    cfg,
    sensor_description: str = "",
    log=print,
) -> dict:
    """The run's resolved record; ambient values appear only in ``env``."""
    from benchmarks.citynav.run.config import resolve_config

    config = resolve_config(config_path)
    ids = list(episode_ids or [])
    split_check = inputs_section(split, blocks=blocks_of(ids), strict=True)
    git = repo_provenance()
    manifest = {
        "schema": SCHEMA,
        "created_ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "git_commit": git["git_commit"],
        "git_dirty": git["git_dirty"],
        "config_sha256": config.sha256,
        "config_resolved": config.mapping,
        "scoring_sha256": scoring_sha256(),
        "split": split,
        "selection": {
            "sample_seed": sample_seed,
            "sample_offset": sample_offset,
            "limit": limit,
            "episodes_n": len(ids),
            "selection_sha": hashlib.sha1("\n".join(ids).encode()).hexdigest()[:12],
            # The readers check the scored set against these, id by id.
            "episode_ids": ids,
        },
        "endpoints": _endpoint_section(),
        "perception": _perception_section(),
        "inputs": {k: split_check[k] for k in ("split_sha256", "ortho_rasters")},
        "prompts": {
            "prompt_sha256": prompt_sha256(sensor_description, policy=cfg.policy),
            "sources_listed_by": prompt_sources_listed_by(),
        },
        "search_env_flags": arm_env_stamp(),
        "method": _method_section(cfg),
        "env": _audited_env(),
        "packages": packages_section(),
        "resumes": [],
    }
    if split_check["split_matches_upstream"] is False:
        log(
            f"run_manifest: WARNING -- {split_check['split_file']} (sha256 "
            f"{str(split_check['split_sha256'])[:12]}) is NOT the split the paper drew from "
            f"({split_check['split_upstream_sha256'][:12]}): this (seed, offset, limit) "
            "selects other episodes than the paper's."
        )
    return manifest


def manifest_value(d: dict, keypath: tuple) -> object:
    """The value at ``keypath`` in a manifest, ``None`` where any step is
    missing."""
    cur: object = d
    for k in keypath:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


_UNSET = object()


def _differences(name: str, prior: object, now: object) -> list[str]:
    """``name: manifest=... now=...`` for each value that differs, a dict
    compared key by key."""
    if isinstance(prior, dict) and isinstance(now, dict):
        return [
            line
            for key in sorted(set(prior) | set(now), key=str)
            for line in _differences(f"{name}.{key}", prior.get(key, _UNSET), now.get(key, _UNSET))
        ]
    if prior == now:
        return []

    def shown(value: object) -> str:
        return "unset" if value is _UNSET else repr(value)

    return [f"{name}: manifest={shown(prior)} now={shown(now)}"]


def identity_drift(prior: dict, current: dict) -> list[str]:
    """Where two manifests disagree on the IDENTITY_KEYS, one line per
    differing value, named for the refusal message. Empty means the same
    run identity."""
    return [
        line
        for kp in IDENTITY_KEYS
        for line in _differences(".".join(kp), manifest_value(prior, kp), manifest_value(current, kp))
    ]


def load_manifest(path: str | Path) -> dict:
    """A stored manifest, schema-checked."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ManifestIdentityError(
            f"{path} is not a run manifest (schema="
            f"{data.get('schema') if isinstance(data, dict) else None!r}, "
            f"expected {SCHEMA!r})"
        )
    return data


def unknown_identity(out_root: Path) -> str | None:
    """The refusal for a root that holds episodes (a ledger or an attempt
    directory) but no manifest: the rows there were flown under an identity
    nothing records. ``None`` for any other root."""
    root = Path(out_root)
    if (root / MANIFEST_NAME).exists() or not (
            (root / EPISODES_JSONL).exists() or any(root.glob("citynav_*"))):
        return None
    return (f"{root} holds episodes but no {MANIFEST_NAME}; its identity is unknown, "
            "give the run a new --out-dir")


def emit_or_verify(out_root: Path, manifest: dict, log=print) -> None:
    """First entry writes the manifest; re-entry verifies identity and appends
    a ``resumes`` entry. Raises :class:`ManifestIdentityError` on drift, on a
    manifest that does not read, and on a root holding episodes but no
    manifest."""
    path = Path(out_root) / MANIFEST_NAME
    unknown = unknown_identity(out_root)
    if unknown:
        raise ManifestIdentityError(unknown)
    if not path.exists():
        write_json_atomic(path, manifest)
        log(f"run_manifest: wrote {path}")
        return
    try:
        prior = load_manifest(path)
    except (OSError, ValueError) as exc:
        raise ManifestIdentityError(f"{path}: {type(exc).__name__}: {exc}") from exc
    drift = identity_drift(prior, manifest)
    if drift:
        raise ManifestIdentityError(
            "run_manifest identity drift -- a resumed run under a different "
            "bake, model, config or selection is two runs wearing one run id. "
            "Reconcile by hand (a new --out-dir for a new identity):\n  "
            + "\n  ".join(drift)
            + f"\n  manifest: {path}"
        )
    prior.setdefault("resumes", []).append(
        {
            "ts": manifest["created_ts"],
            "git_commit": manifest.get("git_commit"),
            "git_dirty": manifest.get("git_dirty"),
            "hostname": manifest.get("hostname"),
            "endpoints": manifest.get("endpoints"),
            "env": manifest.get("env"),
            "packages": manifest.get("packages"),
        }
    )
    write_json_atomic(path, prior)
    log(f"run_manifest: identity verified, resume #{len(prior['resumes'])} recorded")
