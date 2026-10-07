"""CityNav benchmark CLI -- the ``worlds-bench`` entry point (``cli:main``).

Runs a policy (the config's ``policy:``, WORLDS by default) over a CityNav
split and writes the run's ledger. Reuses the per-episode engine in
:mod:`benchmarks.citynav.run.episode`; this module is the split loop, the
workdir, and the row.

Outputs under ``--out-dir``, the run root:

    episodes.jsonl                       one row per ATTEMPT, appended under a
                                         flock so K workers share one ledger
    citynav_<stamp>_<slug>_<pid>-<nonce>/
                                         one attempt's directory
        flight/commit_decision.json      the commit, and which tier made it
        run/compliant_trajectory.json    the replay

``benchmarks.citynav.analysis.run_report`` reads that tree; nothing hand-parses
it. An episode already carrying a non-infra row is skipped, so re-running the
same command continues coverage rather than restarting. An episode whose
attempts landed infra ``--max-infra-attempts`` times (default 3) is skipped
too, and reported as persistent infra with its errors rather than re-flown
forever.

``--workers K`` fans episodes across K worker processes (each builds its own
compiler; an episode is orchestration plus HTTP calls with no in-process model,
so the workers do not contend for a GPU), at most K in flight
(:func:`_run_pool`). A worker that dies (a cgroup OOM's SIGKILL) breaks the
pool: the episodes in flight then land infra and each flies again alone, so
an episode whose worker dies while it flies alone lands infra ``WorkerDied``,
charged to it; nothing hangs, and after four breaks in a row with no episode
finishing the run stops. ``--sample-seed``
shuffles the split BEFORE ``--sample-offset``/``--limit``, so a given (seed,
offset, limit) names the same episodes on every site and two sites carve
disjoint slices of one subset. ``--workers 1`` flies the episodes in this process, one at a time.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import logging
import multiprocessing as mp
import os
import signal
import sys
import time
from collections import Counter, deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.dataset import load_split, parse_episode
from benchmarks.citynav.paths import (
    REPO_ROOT,
    SPLIT_FILES,
    assert_available,
    load_env,
    require_checkout,
    split_path,
)
from benchmarks.citynav.run import record
from benchmarks.citynav.run.config import compacting_roles, load_config
from benchmarks.citynav.run.episode import block_asset_problems, build_compiler
from benchmarks.citynav.run.episode_runner import run_episode
from benchmarks.citynav.run.episode_setup import sensor_description
from benchmarks.citynav.run_manifest import (
    MANIFEST_NAME,
    ManifestIdentityError,
    build_manifest,
    compose_manifest,
    identity_drift,
    inputs_section,
    load_manifest,
    unknown_identity,
    ortho_raster_sums,
)
from worlds.llm.endpoint_spec import EndpointDiscoveryError, discover_and_install, install_spec
from worlds.llm.http import episode_usage
from worlds.llm.tokenizer import load_tokenizer
from worlds.search.llm.compactor import refuse_budgets_past

log = logging.getLogger(__name__)

_DEFAULT_CONFIG = REPO_ROOT / "configs" / "citynav.yaml"
#: How many infra attempts an episode gets before a resume leaves it out
#: (``--max-infra-attempts``).
_DEFAULT_MAX_INFRA_ATTEMPTS = 3
#: The run root's lock file, held exclusively for a run's lifetime.
RUN_LOCK_NAME = ".worlds-bench.lock"
#: The environment ``--workers K`` spawns its workers under: one thread each
#: for BLAS (OpenMP, OpenBLAS, MKL), OpenCV and the tokenizer (Rayon), and two
#: malloc arenas. Uncapped, every pool starts a thread per core in every
#: worker (about 1,000 per worker on a 256-thread host), and a thread that
#: fails to start crashes its episode; the crops and the segmenter's wire
#: bytes are the same either way. A value the shell set wins.
WORKER_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENCV_FOR_THREADS_NUM": "1",
    "RAYON_NUM_THREADS": "1",
    "MALLOC_ARENA_MAX": "2",
}


def _hold_run_root(out_dir: Path):
    """Take the run root's exclusive lock for this run's lifetime; the open
    file holding it, or ``None`` when another run holds it or the root's
    filesystem cannot lock.

    Two runs into one root fly the same episodes twice, and the pick lets a
    later ``ok`` supersede an earlier ``crashed``: the duplicates would turn
    crashes into successes. The lock is ``flock``'d, so it lifts with the
    process that held it, however it ended.
    """
    try:
        lock = (out_dir / RUN_LOCK_NAME).open("a+")
    except OSError as exc:
        print(f"refusing to fly: --out-dir {out_dir}: {exc}")
        return None
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.seek(0)
        holder = lock.read().strip() or "unknown"
        lock.close()
        print(f"refusing to fly: another worlds-bench run holds {out_dir} ({holder}). Two runs "
              "into one root fly the same episodes twice; wait for it to end, or give this "
              "one its own --out-dir.")
        return None
    except OSError as exc:
        lock.close()
        print(f"refusing to fly: {out_dir} cannot be locked ({exc}); the run root needs flock: "
              "local disk, NFS with locking, or Lustre mounted -o flock/localflock.")
        return None
    lock.seek(0)
    lock.truncate()
    lock.write(f"pid {os.getpid()} on {os.uname().nodename}\n")
    lock.flush()
    return lock


def _selected(split: str, seed: int, offset: int, limit: int) -> list[tuple[int, dict]]:
    """The ``(row index, row)`` pairs this shard flies.

    The pairs, not the ids: ``_attempt`` needs the row it flies and the index
    that disambiguates its episode_id. The SELECTION is
    ``episodes.select_shard``, so a ``(seed, offset, limit)`` shard names the
    identical episodes on every host and an interrupted run resumes in place.
    Raises ``ValueError`` on a selected row whose start pose carries no
    heading: the drone starts facing it.
    """
    selected = _episodes.select_shard(
        list(enumerate(load_split(split_path(split)))),
        seed=seed, offset=offset, limit=limit,
    )
    for i, row in selected:
        episode = parse_episode(row, row_index=i)
        if episode.start_heading_deg is None:
            raise ValueError(
                f"{episode.episode_id}: trajectory[0] carries no start heading "
                "([x, y, z, yaw, pitch] or [x, y, z, dx, dy, dz], as upstream CityNav's rows do)"
            )
    return selected


def _short_selection(args, selected: list) -> str | None:
    """Why ``selected`` is not the slice ``args`` asks for (empty, or short
    of ``--limit`` past the split's end), else None."""
    if selected and len(selected) >= args.limit:
        return None
    size = len(load_split(split_path(args.split)))
    return (f"--sample-offset {args.sample_offset} --limit {args.limit} "
            f"selects {len(selected)} of the {args.split} split's {size} episodes")


def _ledger_rows(out_dir: Path) -> list[dict]:
    """The root's ledger rows, read as the readers read them (a cut line is
    skipped, and its episode flies again)."""
    ledger = out_dir / _episodes.EPISODES_JSONL
    if not ledger.exists():
        return []
    rows, _undecodable = _rows.read_ledger(ledger)
    return rows


#: The error an attempt lands under when a worker's death broke the pool
#: under it.
_POOL_BREAK_ERROR = BrokenProcessPool.__qualname__


def _persistent_infra(out_dir: Path, episode_ids, cap: int) -> dict[str, Counter]:
    """Of ``episode_ids``, the ones not done whose infra attempts reached
    ``cap``, each with its errors counted: the episodes a resume leaves out
    rather than fly forever.

    An attempt a broken pool took counts toward no episode's cap: the parent
    cannot tell which of the episodes in flight killed the worker, and
    charging all of them would leave the killer's healthy siblings out of SR.
    Each then flies alone, and a death there lands ``WorkerDied``, which
    counts.
    """
    rows = _ledger_rows(out_dir)
    done = {eid for eid in map(_rows.done_qualify, rows) if eid is not None}
    history = _rows.infra_history(rows)

    def charged(eid: str) -> int:
        return sum(n for error, n in history.get(eid, Counter()).items()
                   if error != _POOL_BREAK_ERROR)

    return {eid: history[eid] for eid in episode_ids if eid not in done and charged(eid) >= cap}


def _persistent_infra_line(persistent: dict[str, Counter], cap: int) -> str:
    errors: Counter = Counter()
    for hist in persistent.values():
        errors.update(hist)
    del errors[_POOL_BREAK_ERROR]  # the cap does not count a broken pool's attempts
    return (f"{len(persistent)} episode(s) left as persistent infra after {cap} or more infra "
            f"attempts each ({_rows.histogram_text(dict(errors.most_common()))}); "
            f"--max-infra-attempts above {cap} flies them again")


def _done_ids(out_dir: Path) -> set[str]:
    """Episodes this run root already answered, so a resume into the same root
    continues coverage.

    The predicate is ``analysis.rows.done_qualify``: an episode is done once it
    has a row whose status is not ``infra`` (the attempt never got a fair run:
    the next pass re-attempts it), so a resume re-queues exactly the episodes
    the readers drop.
    Excluded rows stay as an audit trail.
    """
    # The readers' own read of the ledger: a cut line is skipped (its episode
    # flies again) exactly as they skip it.
    return {eid for eid in map(_rows.done_qualify, _ledger_rows(out_dir)) if eid is not None}


def _attempt(compiler, cfg, out_dir: Path, orig_idx: int,
             row: dict, idx: int, total: int) -> tuple[dict | None, str | None]:
    """Fly one episode into its own attempt directory and land its row:
    ``(landed row, None)``, or ``(None, infra error)`` for an attempt that
    never got a fair run.

    The flight and the landing are ``episode_runner``'s; what is
    here is this loop's own accounting for an attempt that produced nothing.
    """
    episode_id = parse_episode(row, row_index=orig_idx).episode_id
    workdir = record.mint_workdir(out_dir, episode_id)
    rec, infra = run_episode(
        row, cfg, compiler, out_dir,
        orig_idx=orig_idx, idx=idx, total=total, workdir=workdir,
    )
    if rec is None:
        # No record: an infra abort (CUDA/CuPy contention, a serve that died
        # under the episode). Excluded from SR and re-queued; never a scored zero. What its calls
        # spent rides on the row, and leaves the transport's per-attempt
        # record, as a scored row's does.
        record.infra_row(episode_id, workdir=workdir, out_root=out_dir, error=str(infra),
                         llm_usage=episode_usage(str(workdir), clear=True))
        return None, str(infra)
    return rec, None


def _outcome(rec: dict | None) -> dict | None:
    """What the run keeps of a landed row: its status and SR, for the
    progress line and the summary. The row itself is on the ledger."""
    return None if rec is None else {"status": rec["status"], "SR": rec["metrics"]["SR"]}


# --- worker-process state (one compiler per process; built post-fork) ---
_W: dict = {}


#: The sensor every CityNav arm flies (``configs/citynav.yaml``); a config
#: under another is the flight harness's (``benchmarks.flight``).
CITYNAV_SENSOR = "nadir_1008_90"


def _citynav_config(config_path: str):
    """:func:`load_config`, refusing a config whose sensor is not CityNav's."""
    cfg = load_config(config_path)
    if cfg.sensor != CITYNAV_SENSOR:
        raise RuntimeError(
            f"{config_path} flies sensor {cfg.sensor}, a flight-harness config "
            f"(benchmarks.flight); worlds-bench flies CityNav under {CITYNAV_SENSOR}")
    return cfg


def _winit(config_path: str, out_dir_str: str, spec) -> None:
    # The serve the run discovered, so a worker reads the same window and
    # model card as the manifest records rather than probing on its own.
    install_spec(spec)
    # Loaded once as the worker starts, so the first compile pays no load. A
    # load that fails raises here: the pool breaks and its episodes re-fly
    # as infrastructure casualties.
    load_tokenizer(spec.model_id)
    cfg = load_config(config_path)
    _W["cfg"] = cfg
    _W["compiler"] = build_compiler(cfg)
    _W["out_dir"] = Path(out_dir_str)


def _wtask(item: tuple) -> tuple[dict | None, str | None]:
    orig_idx, row, idx, total = item
    rec, infra = _attempt(
        _W["compiler"], _W["cfg"], _W["out_dir"],
        orig_idx, row, idx, total,
    )
    return _outcome(rec), infra


def _check(args) -> int:
    """Probe every leg a run needs and report each one, with the fix for a
    broken one: the config, the data (the split, the bake, the rasters, that
    their ortho cache directory is writable, their SHA256SUMS entries, and the run's own
    block checks over every block the split flies over), the split's hash,
    the selection (the run's own test that it is the slice asked for),
    every SAM replica and the reasoning endpoint (the discovery a run does).
    When ``args.out_dir`` holds a run's manifest, a resume row compares this
    argv's identity to it, as the run does, naming each drifted key; it
    fails when another run holds the root or the root's lock file cannot be
    locked. A fresh root has no lock file, so its filesystem's flock support
    shows only when the run takes the lock. An out-dir row fails when the
    nearest existing part of ``args.out_dir`` is not a directory this user
    can write.
    Exits non-zero when any fails."""
    import httpx

    from benchmarks.citynav.paths import rgbd_dir, tiles_dir
    from worlds.perception.sam.detect_client import sam_endpoints

    # The probes below are the output; httpx's per-request INFO lines
    # interleave with the report and read like part of it.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    config_path, split = args.config, args.split

    rows: list[tuple[str, bool, str]] = []

    def set_this(var: str) -> str:
        """What an endpoint failure needs: the variable, and where it goes."""
        if (REPO_ROOT / ".env").is_file():
            return f"(set {var} in {REPO_ROOT / '.env'})"
        return f"(set {var}; there is no .env: copy .env.example to .env)"

    # Config first: loading it exports the YAML knobs the rest read from env.
    cfg = None
    try:
        cfg = _citynav_config(config_path)
        rows.append(("config", True, config_path))
    except Exception as exc:  # noqa: BLE001
        rows.append(("config", False, f"{type(exc).__name__}: {exc}"))

    # Data: the splits assert_available covers, then the two baked artifacts it
    # deliberately does not (a skipped bake is the failure that surfaces late).
    bake = f"python -m benchmarks.citynav.bake_osm_tiles --force --out {tiles_dir()}"
    rasterize = "scripts/bake_data.sh (step 1, needs the rasterize env)"
    try:
        assert_available(split)
        if not any(tiles_dir().glob("*_graph.npz")):
            raise FileNotFoundError(
                f"no *_graph.npz under {tiles_dir()}; bake it: {bake}, or point "
                "SEARCH_CITYNAV_TILES at your bake"
            )
        if not any(rgbd_dir().glob("*.png")):
            raise FileNotFoundError(f"no rasters under {rgbd_dir()}; run {rasterize}")
        # The ortho cache is written under ortho/, made beside the rasters
        # when it is missing.
        ortho = rgbd_dir() / "ortho"
        probed = ortho if ortho.is_dir() else rgbd_dir()
        if not os.access(probed, os.W_OK):
            raise PermissionError(
                f"{probed} is not writable: every worker would build its own ortho"
            )
        # The manifest names the rasters by the checksums step 1 writes
        # beside them, and a run is refused without them.
        flown = list(enumerate(load_split(split_path(split))))
        ortho_raster_sums(rgbd_dir(), {parse_episode(r, row_index=i).map_name for i, r in flown})
        # The run refuses a block it would fail to load (a graph of another
        # schema, a missing raster): the same check, over the whole split.
        problems = _block_problems(flown)
        if problems:
            n_raster = sum(": raster " in problem for problem in problems)
            recipes = ([f"re-bake: {bake}"] if n_raster < len(problems) else []) + (
                [f"rasters: {rasterize}"] if n_raster else [])
            raise FileNotFoundError("\n".join([*problems, *recipes]))
        rows.append(("data", True, str(tiles_dir())))
    except Exception as exc:  # noqa: BLE001
        rows.append(("data", False, str(exc)))

    # Split: the file a selection is drawn from. Any other file selects other
    # episodes under the same (seed, offset, limit), and nothing else fails.
    inputs = inputs_section(split)
    if inputs["split_sha256"] is None:
        rows.append(("split", False, f"{inputs['split_file']} is missing"))
    elif inputs["split_matches_upstream"] is False:
        rows.append(("split", False,
                     f"{inputs['split_file']} sha256 {inputs['split_sha256'][:12]} is not the "
                     f"paper's {inputs['split_upstream_sha256'][:12]}: a (seed, offset, limit) "
                     "selects other episodes"))
    else:
        rows.append(("split", True, f"{inputs['split_file']} (the paper's)"))

    # Selection: the slice the run would fly, refused as the run refuses it.
    try:
        selected = _selected(split, args.sample_seed, args.sample_offset, args.limit)
        short = _short_selection(args, selected)
        rows.append(("selection", not short, short or f"{len(selected)} episodes"))
    except Exception as exc:  # noqa: BLE001
        rows.append(("selection", False, f"{type(exc).__name__}: {exc}"))

    # SAM: every replica must answer, since the runtime load-balances across them.
    try:
        sam_urls = sam_endpoints()
    except ValueError as exc:
        sam_urls = []
        rows.append(("sam", False, f"{exc} {set_this('SAM_SERVER_URL')}"))
    for url in sam_urls:
        try:
            r = httpx.get(f"{url}/health", timeout=10.0)
            r.raise_for_status()
            rows.append(("sam", True, f"{url} -> {r.json().get('model_id', '?')}"))
        except Exception as exc:  # noqa: BLE001
            rows.append(("sam", False, f"{url}: {type(exc).__name__}: {exc} {set_this('SAM_SERVER_URL')}"))

    # LLM: the same discovery a run does, so --check answers the question a
    # run will ask -- which model is actually served, at which window.
    try:
        spec = discover_and_install()
        refuse_budgets_past(spec, compacting_roles(cfg) if cfg is not None else ())
        rows.append(("llm", True,
                     f"{spec.base_url} -> {spec.model_id} "
                     f"(window {spec.max_model_len}, tokenizer {spec.tokenizer_name})"))
    except Exception as exc:  # noqa: BLE001
        # Only a serve not reached is a URL problem; one that answered and
        # refused names its own fix.
        unreached = str(exc).startswith(
            ("endpoint unreachable", "endpoint returned non-JSON", "no reasoning endpoint"))
        hint = f" {set_this('SEARCH_REASONER_URL')}" if unreached else ""
        rows.append(("llm", False, f"{type(exc).__name__}: {exc}{hint}"))

    out_dir = Path(args.out_dir).expanduser().resolve()
    # The run creates the root and writes in it: the nearest part of the
    # path that exists must be a directory this user can write.
    nearest = next(p for p in (out_dir, *out_dir.parents) if p.exists())
    if not nearest.is_dir():
        rows.append(("out-dir", False, f"{nearest} exists and is not a directory"))
    elif not os.access(nearest, os.W_OK | os.X_OK):
        rows.append(("out-dir", False, f"{nearest} is not writable by this user"))
    held = None
    if (out_dir / RUN_LOCK_NAME).is_file():
        # Opened for writing as the run opens it: NFS takes a flock only on
        # a file open for writing.
        try:
            with (out_dir / RUN_LOCK_NAME).open("a+") as lock:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)  # closing lifts it
                except BlockingIOError:
                    lock.seek(0)
                    held = f"another worlds-bench run holds {out_dir} ({lock.read().strip() or 'unknown'})"
        except OSError as exc:
            held = f"{out_dir} cannot be locked ({exc})"
    manifest = out_dir / MANIFEST_NAME
    unknown = unknown_identity(out_dir)
    if held or unknown:
        rows.append(("resume", False, held or unknown))
    elif manifest.is_file():
        try:
            if cfg is None or any(name in ("selection", "llm") and not ok for name, ok, _ in rows):
                raise RuntimeError("compared once the config, selection and llm probes pass")
            now = compose_manifest(log=lambda *_: None, **_manifest_run(args, cfg, selected))
            drift = identity_drift(load_manifest(manifest), now)
            rows.append(("resume", not drift, "\n".join(drift) or f"{manifest}: the same run identity"))
        except Exception as exc:  # noqa: BLE001
            rows.append(("resume", False, f"{manifest}: {type(exc).__name__}: {exc}"))

    width = max(len(name) for name, _, _ in rows)
    for name, ok, detail in rows:
        head, *rest = detail.splitlines() or [""]
        print(f"  {'OK  ' if ok else 'FAIL'}  {name:{width}s}  {head}")
        for line in rest:  # keep the recipe-bearing errors readable
            print(f"  {'':4}  {'':{width}s}  {line}")
    failed = [name for name, ok, _ in rows if not ok]
    if failed:
        print(f"\n{len(failed)} check(s) failed: {', '.join(sorted(set(failed)))}")
        return 1
    print("\nAll checks passed. `worlds-bench --workers 2 --limit 2 --out-dir output/smoke` "
          "flies two episodes end to end.")
    return 0


def _count(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{raw} is negative")
    return value


def _positive_count(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{raw} is below 1")
    return value


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="worlds-bench", description="Run the WORLDS CityNav benchmark."
    )
    p.add_argument("--split", default="test_unseen", choices=list(SPLIT_FILES),
                   help="CityNav split (default: test_unseen).")
    p.add_argument("--config", default=str(_DEFAULT_CONFIG),
                   help="Run config YAML (default: configs/citynav.yaml, the control).")
    p.add_argument("--limit", type=_count, default=0,
                   help="Fly at most N episodes of the shuffled selection (0 = all).")
    p.add_argument("--sample-seed", type=int, default=1234,
                   help="Seed the shuffle applied before --sample-offset/--limit "
                        "(default 1234). A given (seed, offset, limit) names the "
                        "same episodes on every site.")
    p.add_argument("--sample-offset", type=_count, default=0,
                   help="Drop the first N of the shuffled selection before --limit. "
                        "With a shared seed, (offset, limit) carves a disjoint slice.")
    p.add_argument("--workers", type=_positive_count, default=1,
                   help="Parallel worker processes (default 1 = serial).")
    p.add_argument("--out-dir", default="output/citynav",
                   help="Run root: episodes.jsonl plus one directory per attempt "
                        "(default: output/citynav).")
    p.add_argument("--max-infra-attempts", type=_positive_count, default=_DEFAULT_MAX_INFRA_ATTEMPTS,
                   help="Infra attempts an episode gets before a resume leaves it out and "
                        f"reports it as persistent infra (default {_DEFAULT_MAX_INFRA_ATTEMPTS}).")
    p.add_argument("--check", action="store_true",
                   help="Probe config/data/SAM/LLM and exit; run this first.")
    return p


def main(argv: list[str] | None = None) -> int:
    require_checkout()
    load_env()
    args = _parser().parse_args(argv)

    if args.check:
        return _check(args)

    try:
        assert_available(args.split)
    except FileNotFoundError as exc:
        # The recipe is the whole message: what is missing and how to fetch it.
        print(exc, file=sys.stderr)
        return 1
    out_dir = Path(args.out_dir).expanduser().resolve()
    if out_dir.exists() and not out_dir.is_dir():
        print(f"refusing to fly: --out-dir {out_dir} exists and is not a directory")
        return 1
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"refusing to fly: --out-dir {out_dir}: {exc}")
        return 1
    lock = _hold_run_root(out_dir)
    if lock is None:
        return 1
    try:
        return _run(args, out_dir)
    except (EndpointDiscoveryError, ManifestIdentityError) as exc:
        print(f"refusing to fly: {exc}", flush=True)
        return 1
    except PoolGaveUp as exc:
        print(f"stopping: {exc}", flush=True)
        return 1
    finally:
        lock.close()  # the flock lifts with it


def _run(args, out_dir: Path) -> int:
    """The run, once its root is held: load the config, select, check the
    blocks, discover, stamp the manifest, fly, sum up."""
    # First: loading the config exports the knobs every call reads.
    try:
        cfg = _citynav_config(args.config)
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"refusing to fly: {exc}")
        return 1
    try:
        selected = _selected(args.split, args.sample_seed, args.sample_offset, args.limit)
    except ValueError as exc:
        print(f"refusing to fly: {exc}")
        return 1
    short = _short_selection(args, selected)
    if short:
        print(f"refusing to fly: {short}")
        return 1
    done = _done_ids(out_dir)
    cap = args.max_infra_attempts
    selected_ids = [parse_episode(row, row_index=i).episode_id for i, row in selected]
    persistent = _persistent_infra(out_dir, selected_ids, cap)
    indexed = [
        (i, row) for (i, row), eid in zip(selected, selected_ids)
        if eid not in done and eid not in persistent
    ]
    total = len(indexed)
    print(f"[{args.split}] selected={len(selected)} done={len(done)} pending={total} "
          f"persistent_infra={len(persistent)} "
          f"seed={args.sample_seed} offset={args.sample_offset} limit={args.limit}",
          flush=True)
    if persistent:
        print("  " + _persistent_infra_line(persistent, cap), flush=True)

    # Every block a pending episode flies over must load, or the run would
    # spend its episodes landing infra rows for a partial bake.
    problems = _block_problems(indexed)
    if problems:
        print("refusing to fly: selected blocks are incomplete:\n  " + "\n  ".join(problems))
        return 1

    # Discovery first: the served model id is a measurement off /v1/models.
    # An unreachable serve or an unloadable tokenizer aborts here with the
    # endpoint named, before any episode flies.
    spec = discover_and_install()
    refuse_budgets_past(spec, compacting_roles(cfg))
    print(f"  serving {spec.model_id} at {spec.base_url} "
          f"(window {spec.max_model_len}, tokenizer {spec.tokenizer_name})")

    if args.workers > 1:
        # Before the manifest reads the environment and the pool spawns
        # workers into it.
        for name, value in WORKER_THREAD_ENV.items():
            os.environ.setdefault(name, value)
    # The manifest is the run's evidence, and a drifted resume is two runs
    # wearing one id -- so a failure to write it stops the run rather than
    # letting episodes fly unrecorded.
    build_manifest(out_root=out_dir, **_manifest_run(args, cfg, selected))

    t0 = time.monotonic()
    landed, infra_errors = _fly_pending(args, out_dir, indexed, spec)
    return _summary(args, out_dir, landed, infra_errors, total, time.monotonic() - t0,
                    persistent=_persistent_infra(out_dir, selected_ids, cap), cap=cap)


def _manifest_run(args, cfg, selected: list[tuple[int, dict]]) -> dict:
    """What the manifest stamps for this argv, config and selection."""
    return dict(
        config_path=Path(args.config), split=args.split,
        sample_seed=args.sample_seed, sample_offset=args.sample_offset,
        limit=args.limit,
        episode_ids=[parse_episode(r, row_index=i).episode_id for i, r in selected],
        sensor_description=sensor_description(cfg),
        cfg=cfg,
    )


def _block_problems(indexed: list[tuple[int, dict]]) -> list[str]:
    """Every piece of every block the pending episodes fly over that would
    fail to load (``episode.block_asset_problems``), one line each."""
    return [
        problem
        for block in sorted({parse_episode(r, row_index=i).map_name for i, r in indexed})
        for problem in block_asset_problems(block)
    ]


def _n_crashed(landed: list[dict]) -> int:
    return sum(1 for r in landed if r.get("status") == _episodes.STATUS_CRASHED)


def _fly_pending(args, out_dir: Path, indexed: list[tuple[int, dict]], spec) -> tuple[list[dict], list[str]]:
    """Fly every pending episode, serially or over ``--workers`` processes.
    Returns each landed row's status and SR (:func:`_outcome`) and the error
    of each episode left with no scored row (infra; a resume flies it
    again)."""
    total = len(indexed)
    landed: list[dict] = []
    infra_errors: list[str] = []
    t0 = time.monotonic()
    if args.workers <= 1:
        cfg = load_config(args.config)
        compiler = build_compiler(cfg)
        for i, (orig_idx, row) in enumerate(indexed):
            try:
                rec, infra = _attempt(compiler, cfg, out_dir, orig_idx, row, i, total)
            except Exception as exc:  # noqa: BLE001 - the harness lost the attempt, not the method
                # The method's own exceptions land scored inside the episode;
                # what reaches here is the landing (a row write past its
                # retries): the attempt is infra, and the run flies on.
                log.exception("episode row %d: its attempt was lost landing", orig_idx)
                infra = type(exc).__qualname__
                _land_lost(out_dir, orig_idx, row, infra)
                rec = None
            if rec is not None:
                landed.append(_outcome(rec))
            else:
                infra_errors.append(str(infra))
        return landed, infra_errors
    n_done = 0

    def progress() -> None:
        nonlocal n_done
        n_done += 1
        if n_done % 10 == 0 or len(landed) + len(infra_errors) == total:
            el = time.monotonic() - t0
            sr = 100.0 * sum(r["SR"] for r in landed) / max(1, len(landed))
            print(f"  ..{n_done} attempts  completed={len(landed)}/{total} "
                  f"(crashed={_n_crashed(landed)}) excluded={len(infra_errors)}  "
                  f"running SR={sr:.1f}%  ({el:.0f}s)",
                  flush=True)

    def on_result(item: tuple, result: tuple[dict | None, str | None]) -> None:
        rec, infra = result
        if rec is not None:
            landed.append(rec)
        else:
            infra_errors.append(str(infra))
        progress()

    def on_lost(item: tuple, exc: BaseException) -> None:
        # The worker never landed this attempt: a dead worker took it (the
        # pool broke under it and it flies again, or it flew alone and the
        # death is charged to it), or its row landing failed past its retries.
        orig_idx, row, _idx, _total = item
        error = type(exc).__qualname__
        _land_lost(out_dir, orig_idx, row, error)
        if not isinstance(exc, BrokenProcessPool):  # a break's episodes fly again
            infra_errors.append(error)
        progress()

    _run_pool(
        deque((orig_idx, row, i, total) for i, (orig_idx, row) in enumerate(indexed)),
        workers=args.workers, task=_wtask, initializer=_winit,
        initargs=(args.config, str(out_dir), spec),
        on_result=on_result, on_lost=on_lost,
    )
    return landed, infra_errors


def _land_lost(out_dir: Path, orig_idx: int, row: dict, error: str) -> None:
    """The infra row for an attempt its worker never landed, landed here."""
    episode_id = parse_episode(row, row_index=orig_idx).episode_id
    log.error("CITYNAV_EPISODE_INFRA_ABORT episode_id=%s type=%s (lost by its worker)",
              episode_id, error)
    record.infra_row(episode_id, workdir=None, out_root=out_dir, error=error)


#: Pool breaks in a row, with no episode finishing between them, one run
#: rides out; at the next it stops. Workers that die starting up would
#: otherwise break pool after pool.
_MAX_POOL_BREAKS = 3
#: ``prctl``'s option asking for a signal when the parent dies.
_PR_SET_PDEATHSIG = 1
#: Tasks the workers of the current pool began (:func:`_run_task`).
_STARTED = None


def _worker_start(parent_pid: int, started, initializer: Callable | None, initargs: tuple) -> None:
    """A pool worker's first act: die with the run that spawned it.

    A worker holds the call queue's write end, so it never sees its parent
    go; one that outlived a killed run would land its episode after the run
    root's lock lifted, beside a resume flying the same episode."""
    ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
    if os.getppid() != parent_pid:  # the parent died before the request took
        os._exit(1)
    global _STARTED
    _STARTED = started
    if initializer is not None:
        initializer(*initargs)


def _run_task(task: Callable, item: object) -> object:
    _STARTED.value += 1
    return task(item)


class WorkerDied(RuntimeError):
    """An item's worker died under it while it flew alone: the death is its own."""


class PoolGaveUp(RuntimeError):
    """The worker pool broke more than :data:`_MAX_POOL_BREAKS` times in a
    row with no item finishing."""


def _run_pool(
    queue: deque,
    *,
    workers: int,
    task: Callable,
    on_result: Callable[[object, object], None],
    on_lost: Callable[[object, BaseException], None],
    initializer: Callable | None = None,
    initargs: tuple = (),
) -> None:
    """Run ``task`` over ``queue`` on ``workers`` spawned processes, at most
    ``workers`` in flight, until the queue is empty.

    ``on_result(item, result)`` takes each answer. ``on_lost(item, exc)``
    takes each item whose task raised instead. An exception escaping one
    task loses that item only. A worker that dies (SIGKILLed by a cgroup
    OOM) breaks the pool. On a one-worker pool, the death is the begun
    item's own: it is lost with :class:`WorkerDied` and not flown again. On
    a wider one, each item in flight is lost with ``BrokenProcessPool`` and
    flies again alone, on a one-worker pool, before the rest of the queue
    goes on. Past :data:`_MAX_POOL_BREAKS` breaks in a row with no item
    finishing (answered, lost to its own task, or charged) it raises
    :class:`PoolGaveUp`.

    spawn, not fork: a CUDA context cannot survive fork(), and a worker that
    inherits one dies on "cudaErrorInitializationError" at its first device
    call. Every worker builds its own compiler in its initializer anyway, so
    there is no inherited state worth keeping; spawn only costs a re-import
    per worker at startup.
    """
    ctx = mp.get_context("spawn")
    breaks = finished = 0
    # A break's siblings fly one at a time; K workers' worth of episodes run
    # serially once per break.
    alone: deque = deque()
    while queue or alone:
        lane, width = (alone, 1) if alone else (queue, workers)
        # Each pool counts its own begun items, so a broken pool's worker
        # counting late never reaches a later pool. Lock-free: a worker killed
        # holding a shared lock would hang the parent at its next read. Only a
        # one-worker pool's count is read, so it has one writer.
        started = ctx.Value("i", 0, lock=False)
        settled = 0
        pool = ProcessPoolExecutor(
            max_workers=width, mp_context=ctx, initializer=_worker_start,
            initargs=(os.getpid(), started, initializer, initargs),
        )
        in_flight: dict[Future, object] = {}
        lost_to_break: list[tuple[object, BaseException]] = []

        def collect(fut: Future) -> None:
            nonlocal finished, settled, breaks
            item = in_flight.pop(fut)
            exc = fut.exception()
            if isinstance(exc, BrokenProcessPool):
                lost_to_break.append((item, exc))
                return
            settled += 1
            breaks = 0
            if exc is None:
                finished += 1
                on_result(item, fut.result())
            else:
                on_lost(item, exc)

        broken = False
        try:
            while (lane or in_flight) and not broken:
                while lane and len(in_flight) < width:
                    item = lane.popleft()
                    try:
                        in_flight[pool.submit(_run_task, task, item)] = item
                    except BrokenProcessPool:
                        lane.appendleft(item)  # never started
                        broken = True
                        break
                if not in_flight:
                    break
                done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
                for fut in done:
                    collect(fut)
                broken = broken or bool(lost_to_break)
            if broken:
                # Every future still in flight fails with the pool; collect them.
                done, _ = wait(list(in_flight))
                for fut in done:
                    collect(fut)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        if not broken:
            continue
        # On a one-worker pool the one item in flight, once begun, is the
        # one the worker died under. On a wider one the pool can notice the
        # death late, after a sibling's answer, so no item is singled out.
        if width == 1 and lost_to_break and started.value > settled:
            item, _exc = lost_to_break[0]
            on_lost(item, WorkerDied("its worker died while it flew alone"))
            breaks = 0
            print(f"  !! a worker died under an episode flying alone: landed infra WorkerDied, "
                  f"charged; {len(queue) + len(alone)} left to fly", flush=True)
            continue
        for item, exc in lost_to_break:
            on_lost(item, exc)
            alone.append(item)
        breaks += 1
        log.error("a worker process died and broke the pool; %d episode(s) left to fly",
                  len(queue) + len(alone))
        print(f"  !! a worker died (BrokenProcessPool): its pool's {len(lost_to_break)} in-flight "
              f"episode(s) landed infra and fly again, each alone; "
              f"{len(queue) + len(alone)} left to fly", flush=True)
        if breaks > _MAX_POOL_BREAKS:
            raise PoolGaveUp(
                f"the worker pool broke {breaks} times in a row with no episode finishing; "
                f"{len(queue) + len(alone)} episode(s) left to fly. "
                + ("Give the workers more memory, then resume into the same --out-dir: a resume "
                   "flies every episode a break took" if finished else
                   "No episode finished on any pool: the workers may die starting up (see the "
                   "worker log above); fix what the worker log names (a tokenizer, a module, "
                   "memory), then resume into the same --out-dir")
            )


def _summary(args, out_dir: Path, landed: list[dict], infra_errors: list[str], total: int,
             wall_s: float, *, persistent: dict[str, Counter], cap: int) -> int:
    """The run's closing lines, and its exit code: 1 when no pending
    episode flew to a scored end (every attempt infra, or every landed row
    crashed)."""
    crashed = _n_crashed(landed)
    excluded = len(infra_errors)
    infra_hist = _rows.histogram_text(dict(Counter(infra_errors).most_common()))
    print(f"\nWORLDS CityNav [{args.split}]  n={len(landed)}"
          f"{f' ({crashed} crashed, scored as failures)' if crashed else ''}"
          f"{f' (+{excluded} infra-excluded: {infra_hist})' if excluded else ''}  ({wall_s:.0f}s)")
    print(f"  ledger: {out_dir / _episodes.EPISODES_JSONL}")
    # The ledger is the number. Quoting an SR from this loop's own in-memory
    # tally would be a second definition of a question the canonical reader
    # already answers, and the two would drift.
    print(f"  read it: python -m benchmarks.citynav.analysis.run_report {out_dir}")
    if persistent:
        print("  " + _persistent_infra_line(persistent, cap))
    if total and not landed:
        # Nothing landed at all: every attempt was the infrastructure's.
        print(f"\nERROR: every attempt of the {total} pending landed infra ({infra_hist}):\n"
              "       none got a fair run.")
        resume = "same --out-dir" + (f" with --max-infra-attempts above {cap}" if persistent else "")
        if set(infra_errors) == {WorkerDied.__name__}:
            print("       Every worker died under its episode. Give the workers more memory,\n"
                  f"       then resume into the {resume}.")
        else:
            print("       The endpoints or the host failed under the run, not the method;\n"
                  "       `worlds-bench --check` probes both endpoints. Resume into the\n"
                  f"       {resume} once they answer.")
        return 1
    if total and len(landed) == crashed:
        # Every landed episode crashed: exit non-zero, since a summary of
        # scored zeros would read as a finished run. The usual cause is data
        # the harness can open but cannot use: tiles baked by a different
        # pipeline, or a partial bake.
        print(f"\nERROR: all {total} episode(s) failed; none flew to a scored end.\n"
              "       Check the traceback above (a crashed row carries its own).\n"
              "       If it names a missing key in a\n"
              "       tile archive, the tiles under SEARCH_CITYNAV_TILES were not\n"
              "       baked by this repo's scripts/bake_data.sh.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
