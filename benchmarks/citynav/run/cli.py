"""CityNav benchmark CLI -- the ``worlds-bench`` entry point (``cli:main``).

Runs a policy (the config's ``policy:``, WORLDS by default) over a CityNav
split and writes the run's ledger. Reuses the per-episode engine in
:mod:`benchmarks.citynav.run.episode`; this module is the split loop, the
workdir, and the row.

Outputs under ``--out-dir``, the run root:

    episodes.jsonl                       one row per ATTEMPT, appended under a
                                         flock so K workers share one ledger
    citynav_<stamp>_<slug>/              one attempt's directory
        episode.json                     that attempt's row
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
so the workers do not contend for a GPU). ``--sample-seed`` shuffles the split
BEFORE ``--sample-offset``/``--limit``, so a given (seed, offset, limit) names
the same episodes on every site and two sites carve disjoint slices of one
subset. With ``--workers 1`` the loop is byte-identical to the serial path.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path

from benchmarks import stamp_repo_provenance
from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.dataset import load_objects, load_split, parse_episode
from benchmarks.citynav.paths import REPO_ROOT, assert_available, load_env, objects_json, split_path
from benchmarks.citynav.run import record
from benchmarks.citynav.run.config import load_config
from benchmarks.citynav.run.episode import block_asset_problems, build_compiler
from benchmarks.citynav.run.episode_runner import run_episode
from benchmarks.citynav.run_manifest import build_manifest
from worlds.llm.endpoint_spec import discover_and_install, install_spec

_DEFAULT_CONFIG = REPO_ROOT / "configs" / "citynav.yaml"
#: How many infra attempts an episode gets before a resume leaves it out
#: (``--max-infra-attempts``).
_DEFAULT_MAX_INFRA_ATTEMPTS = 3


def _sensor_description(cfg) -> str:
    """The sensor string the reasoner prompts are patched with.

    It reaches the served bytes, so it belongs in the manifest's prompt hash: a
    sensor change is a prompt change, and the freeze claim has to admit it.
    """
    from worlds.perception.sensor_spec import resolve_sensor

    sensor = resolve_sensor(cfg.sensor) if cfg.sensor else None
    return sensor.description if sensor is not None else ""


def _selected(split: str, seed: int, offset: int, limit: int) -> list[tuple[int, dict]]:
    """The ``(row index, row)`` pairs this shard flies.

    The pairs, not the ids: ``_run_one`` needs the row it flies and the index
    that disambiguates its episode_id. The SELECTION is
    ``episodes.select_shard``, so a ``(seed, offset, limit)`` shard names the
    identical episodes on every host and an interrupted run resumes in place.
    """
    return _episodes.select_shard(
        list(enumerate(load_split(split_path(split)))),
        seed=seed, offset=offset, limit=limit,
    )


def _ledger_rows(out_dir: Path) -> list[dict]:
    """The root's ledger rows, read as the readers read them (a cut line is
    skipped, and its episode flies again)."""
    ledger = out_dir / _episodes.EPISODES_JSONL
    if not ledger.exists():
        return []
    rows, _undecodable = _rows.read_ledger(ledger)
    return rows


def _persistent_infra(out_dir: Path, episode_ids, cap: int) -> dict[str, Counter]:
    """Of ``episode_ids``, the ones not done whose infra attempts reached
    ``cap``, each with its errors counted: the episodes a resume leaves out
    rather than fly forever."""
    rows = _ledger_rows(out_dir)
    done = {eid for eid in map(_rows.done_qualify, rows) if eid is not None}
    history = _rows.infra_history(rows)
    return {
        eid: history[eid]
        for eid in episode_ids
        if eid not in done and sum(history.get(eid, Counter()).values()) >= cap
    }


def _persistent_infra_line(persistent: dict[str, Counter], cap: int) -> str:
    errors: Counter = Counter()
    for hist in persistent.values():
        errors.update(hist)
    return (f"{len(persistent)} episode(s) left as persistent infra after {cap} or more infra "
            f"attempts each ({_rows.histogram_text(dict(errors.most_common()))}); "
            f"--max-infra-attempts above {cap} flies them again")


def _done_ids(out_dir: Path) -> set[str]:
    """Episodes this run root already answered, so a resume into the same root
    continues coverage.

    The predicate is ``analysis.rows.done_qualify``: an episode is done once it
    has a row whose status is neither ``infra`` (the attempt never got a fair
    run: the next pass re-attempts it) nor ``flying`` (an un-flown pre-flight
    binding), so a resume re-queues exactly the episodes the readers drop.
    Excluded rows stay as an audit trail.
    """
    # The readers' own read of the ledger: a cut line is skipped (its episode
    # flies again) exactly as they skip it.
    return {eid for eid in map(_rows.done_qualify, _ledger_rows(out_dir)) if eid is not None}


def _attempt(compiler, objects_by_map, cfg, out_dir: Path, orig_idx: int,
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
        row, cfg, objects_by_map, compiler, out_dir,
        orig_idx=orig_idx, idx=idx, total=total, workdir=workdir,
    )
    if rec is None:
        # No record: an infra abort (CUDA/CuPy contention, a serve that died
        # under the episode) or an episode whose map carries no ground truth.
        # Excluded from SR and re-queued; never a scored zero.
        record.infra_row(episode_id, workdir=workdir, out_root=out_dir, error=str(infra))
        return None, str(infra)
    return rec, None


def _run_one(compiler, objects_by_map, cfg, out_dir: Path, orig_idx: int,
             row: dict, idx: int, total: int) -> dict | None:
    """:func:`_attempt`'s landed row, or ``None`` when the attempt landed infra."""
    return _attempt(compiler, objects_by_map, cfg, out_dir, orig_idx, row, idx, total)[0]


# --- worker-process state (one compiler per process; built post-fork) ---
_W: dict = {}


def _winit(config_path: str, out_dir_str: str, spec) -> None:
    # The serve the run discovered, so a worker reads the same window and
    # model card as the manifest records rather than probing on its own.
    install_spec(spec)
    cfg = load_config(config_path)
    _W["cfg"] = cfg
    _W["objects"] = load_objects(objects_json())
    _W["compiler"] = build_compiler(cfg)
    _W["out_dir"] = Path(out_dir_str)


def _wtask(item: tuple) -> tuple[dict | None, str | None]:
    orig_idx, row, total = item
    return _attempt(
        _W["compiler"], _W["objects"], _W["cfg"], _W["out_dir"],
        orig_idx, row, 0, total,
    )


def _check(config_path: str, split: str) -> int:
    """Probe every leg a run needs and report which one is broken.

    A run needs config + data + SAM + an LLM endpoint, but only the data is
    hard-checked up front (``assert_available``), and that check deliberately
    skips the baked artifacts. A wrong ``SAM_SERVER_URL``, a missing API
    key, or a skipped bake step therefore surface minutes later from inside an
    episode, where the traceback names neither the cause nor the fix. This
    exits non-zero on the first thing a reproducer would have to fix.
    """
    import logging

    import httpx

    from benchmarks.citynav.paths import rgbd_dir, tiles_dir
    from worlds.perception.sam.detect_client import sam_endpoints

    # The probes below are the output; httpx's per-request INFO lines
    # interleave with the report and read like part of it.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    rows: list[tuple[str, bool, str]] = []

    # Config first: loading it exports the YAML knobs the rest read from env.
    try:
        load_config(config_path)
        rows.append(("config", True, config_path))
    except Exception as exc:  # noqa: BLE001
        rows.append(("config", False, f"{type(exc).__name__}: {exc}"))

    # Data: the splits assert_available covers, then the two baked artifacts it
    # deliberately does not (a skipped bake is the failure that surfaces late).
    try:
        assert_available()
        if not any(tiles_dir().glob("*_graph.npz")):
            raise FileNotFoundError(
                f"no *_graph.npz under {tiles_dir()}; run scripts/bake_data.sh "
                "(step 2), or point SEARCH_CITYNAV_TILES at your bake"
            )
        if not any(rgbd_dir().glob("*.png")):
            raise FileNotFoundError(
                f"no rasters under {rgbd_dir()}; run "
                "scripts/bake_data.sh (step 1, needs the rasterize env)"
            )
        rows.append(("data", True, str(tiles_dir())))
    except Exception as exc:  # noqa: BLE001
        rows.append(("data", False, str(exc)))

    # Split: the file a selection is drawn from. Any other file selects other
    # episodes under the same (seed, offset, limit), and nothing else fails.
    from benchmarks.citynav.run_manifest import inputs_section

    inputs = inputs_section(split)
    if inputs["split_sha256"] is None:
        rows.append(("split", False, f"{inputs['split_file']} is missing"))
    elif inputs["split_matches_upstream"] is False:
        rows.append(("split", False,
                     f"{inputs['split_file']} sha256 {inputs['split_sha256'][:12]} is not the "
                     f"paper's {inputs['split_upstream_sha256'][:12]}: a (seed, offset, limit) "
                     "selects other episodes"))
    else:
        pinned = "the paper's" if inputs["split_matches_upstream"] else "no pinned upstream hash"
        rows.append(("split", True, f"{inputs['split_file']} ({pinned})"))

    # SAM: every replica must answer, since the runtime load-balances across them.
    for url in sam_endpoints():
        try:
            r = httpx.get(f"{url}/health", timeout=10.0)
            r.raise_for_status()
            rows.append(("sam", True, f"{url} -> {r.json().get('model_id', '?')}"))
        except Exception as exc:  # noqa: BLE001
            rows.append(("sam", False, f"{url}: {type(exc).__name__}: {exc}"))

    # LLM: the same discovery a run does, so --check answers the question a
    # run will ask -- which model is actually served, at which window.
    try:
        spec = discover_and_install()
        rows.append(("llm", True,
                     f"{spec.base_url} -> {spec.model_id} "
                     f"(window {spec.max_model_len}, tokenizer {spec.tokenizer_name})"))
    except Exception as exc:  # noqa: BLE001
        rows.append(("llm", False, f"{type(exc).__name__}: {exc}"))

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
    print("\nAll checks passed. `worlds-bench --limit 1` verifies an episode end to end.")
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="worlds-bench", description="Run the WORLDS CityNav benchmark."
    )
    p.add_argument("--split", default="test_unseen", help="CityNav split (default: test_unseen).")
    p.add_argument("--config", default=str(_DEFAULT_CONFIG), help="Run config YAML.")
    p.add_argument("--limit", type=int, default=0,
                   help="Fly at most N episodes of the shuffled selection (0 = all).")
    p.add_argument("--sample-seed", type=int,
                   default=int(os.environ.get("BENCH_SAMPLE_SEED", "1234")),
                   help="Seed the shuffle applied before --sample-offset/--limit "
                        "(default 1234). A given (seed, offset, limit) names the "
                        "same episodes on every site.")
    p.add_argument("--sample-offset", type=int,
                   default=int(os.environ.get("BENCH_SAMPLE_OFFSET", "0")),
                   help="Drop the first N of the shuffled selection before --limit. "
                        "With a shared seed, (offset, limit) carves a disjoint slice.")
    p.add_argument("--workers", type=int, default=1,
                   help="Parallel worker processes (default 1 = serial).")
    p.add_argument("--out-dir", default="output/citynav",
                   help="Run root: episodes.jsonl plus one directory per attempt.")
    p.add_argument("--max-infra-attempts", type=int, default=_DEFAULT_MAX_INFRA_ATTEMPTS,
                   help="Infra attempts an episode gets before a resume leaves it out and "
                        f"reports it as persistent infra (default {_DEFAULT_MAX_INFRA_ATTEMPTS}).")
    p.add_argument("--check", action="store_true",
                   help="Probe config/data/SAM/LLM and exit; run this first.")
    return p


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = _parser().parse_args(argv)

    if args.check:
        return _check(args.config, args.split)

    assert_available()  # loud, recipe-bearing error when the data isn't fetched
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = _selected(
        args.split, args.sample_seed, args.sample_offset, args.limit
    )
    done = _done_ids(out_dir)
    cap = max(1, int(args.max_infra_attempts))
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
    problems = _block_problems(args.config, indexed)
    if problems:
        print("refusing to fly: selected blocks are incomplete:\n  " + "\n  ".join(problems))
        return 1

    # Discovery first: the served model id is a MEASUREMENT off /v1/models,
    # and the config's llm_model is a card label. An unreachable serve or an
    # unloadable tokenizer aborts here with the endpoint named, rather than
    # surfacing minutes later from inside an episode.
    spec = discover_and_install()
    print(f"  serving {spec.model_id} at {spec.base_url} "
          f"(window {spec.max_model_len}, tokenizer {spec.tokenizer_name})")

    stamp_repo_provenance(
        config_path=args.config, split=args.split,
        seed=args.sample_seed, limit=args.limit, served_model=spec.model_id,
    )
    # The manifest is the run's evidence, and a drifted resume is two runs
    # wearing one id -- so a failure to write it stops the run rather than
    # letting episodes fly unrecorded.
    manifest_cfg = load_config(args.config)
    build_manifest(
        out_root=out_dir, config_path=Path(args.config), split=args.split,
        sample_seed=args.sample_seed, sample_offset=args.sample_offset,
        limit=args.limit, workers=args.workers,
        episode_ids=[parse_episode(r, row_index=i).episode_id for i, r in selected],
        sensor_description=_sensor_description(manifest_cfg),
        cfg=manifest_cfg,
    )

    t0 = time.monotonic()
    landed, infra_errors = _fly_pending(args, out_dir, indexed, spec)
    return _summary(args, out_dir, landed, infra_errors, total, time.monotonic() - t0,
                    persistent=_persistent_infra(out_dir, selected_ids, cap), cap=cap)


def _block_problems(config_path: str, indexed: list[tuple[int, dict]]) -> list[str]:
    """Every piece of every block the pending episodes fly over that would
    fail to load (``episode.block_asset_problems``), one line each."""
    block_cfg = load_config(config_path)
    return [
        problem
        for block in sorted({parse_episode(r, row_index=i).map_name for i, r in indexed})
        for problem in block_asset_problems(
            block, block_cfg.cell_size_m, reads_mask_cache=block_cfg.perception_resume_mask_cache
        )
    ]


def _n_crashed(landed: list[dict]) -> int:
    return sum(1 for r in landed if r.get("status") == _episodes.STATUS_CRASHED)


def _fly_pending(args, out_dir: Path, indexed: list[tuple[int, dict]], spec) -> tuple[list[dict], list[str]]:
    """Fly every pending episode, serially or over ``--workers`` processes.
    Returns the landed rows and the error of each attempt that landed none
    (infra, re-queued)."""
    total = len(indexed)
    landed: list[dict] = []
    infra_errors: list[str] = []
    excluded = 0
    t0 = time.monotonic()
    if args.workers <= 1:
        cfg = load_config(args.config)
        objects_by_map = load_objects(objects_json())
        compiler = build_compiler(cfg)
        for i, (orig_idx, row) in enumerate(indexed):
            rec, infra = _attempt(
                compiler, objects_by_map, cfg, out_dir, orig_idx, row, i, total
            )
            if rec is not None:
                landed.append(rec)
            else:
                infra_errors.append(str(infra))
        return landed, infra_errors
    # spawn, not fork: a CUDA context cannot survive fork(), and a worker
    # that inherits one dies on "cudaErrorInitializationError" at its first
    # device call. Every worker builds its own compiler in _winit anyway,
    # so there is no inherited state worth keeping; spawn only costs a
    # re-import per worker at startup.
    ctx = mp.get_context("spawn")
    tasks = [(orig_idx, row, total) for orig_idx, row in indexed]
    n_done = 0
    with ctx.Pool(processes=args.workers, initializer=_winit,
                  initargs=(args.config, str(out_dir), spec)) as pool:
        for rec, infra in pool.imap_unordered(_wtask, tasks, chunksize=1):
            n_done += 1
            if rec is not None:
                landed.append(rec)
            else:
                excluded += 1
                infra_errors.append(str(infra))
            if n_done % 10 == 0 or n_done == total:
                el = time.monotonic() - t0
                sr = 100.0 * sum(
                    r["metrics"]["SR"] for r in landed
                ) / max(1, len(landed))
                print(f"  ..{n_done}/{total} done  completed={len(landed)} "
                      f"(crashed={_n_crashed(landed)}) excluded={excluded}  "
                      f"running SR={sr:.1f}%  ({el:.0f}s)",
                      flush=True)
    return landed, infra_errors


def _summary(args, out_dir: Path, landed: list[dict], infra_errors: list[str], total: int,
             wall_s: float, *, persistent: dict[str, Counter] | None = None,
             cap: int = _DEFAULT_MAX_INFRA_ATTEMPTS) -> int:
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
              "       none got a fair run. The endpoints or the host failed under the\n"
              "       run, not the method; `worlds-bench --check` probes both endpoints.\n"
              "       Resume into the same --out-dir once they answer.")
        return 1
    if total and len(landed) == crashed:
        # Every episode failed. Without this the run prints n=0 and exits 0,
        # which reads as success. The usual cause is data the harness can open
        # but cannot use: tiles baked by a different pipeline, or a partial bake.
        print(f"\nERROR: all {total} episode(s) failed; none flew to a scored end.\n"
              "       Check the traceback above (a crashed row carries its own).\n"
              "       If it names a missing key in a\n"
              "       tile archive, the tiles under SEARCH_CITYNAV_TILES were not\n"
              "       baked by this repo's scripts/bake_data.sh.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
