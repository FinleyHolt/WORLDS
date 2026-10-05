"""CityNav benchmark CLI -- the ``worlds-bench`` entry point (``cli:main``).

Runs the WORLDS pipeline over a CityNav split and writes the run's ledger.
Reuses the per-episode machinery in ``run_citynav`` (the byte-identical
correctness oracle); this module is the split loop, the workdir, and the row.

Outputs under ``--out-dir``, the run root:

    episodes.jsonl                       one row per ATTEMPT, appended under a
                                         flock so K workers share one ledger
    citynav_<stamp>_<slug>/              one attempt's directory
        episode.json                     that attempt's row
        flight/commit_decision.json      the commit, and which tier made it
        run/compliant_trajectory.json    the replay

``benchmarks.citynav.analysis.run_report`` reads that tree; nothing hand-parses
it. An episode already carrying a non-infra row is skipped, so re-running the
same command continues coverage rather than restarting.

``--workers K`` fans episodes across K worker processes (each builds its own
compiler; an episode is orchestration plus HTTP calls with no in-process model,
so the workers do not contend for a GPU). ``--sample-seed`` shuffles the split
BEFORE ``--sample-offset``/``--limit``, so a given (seed, offset, limit) names
the same episodes on every site and two sites carve disjoint slices of one
subset. With ``--workers 1`` the loop is byte-identical to the serial path.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

try:  # optional: load repo-root .env (LLM_*, SAM_SERVER_URL, CITYNAV_ROOT)
    from dotenv import load_dotenv

    load_dotenv(_REPO_ROOT / ".env", override=False)
except Exception:  # noqa: BLE001
    pass

from benchmarks import stamp_repo_provenance
from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.run_manifest import build_manifest
from worlds.llm.endpoint_spec import discover_and_install
from benchmarks.citynav.run_benchmark import record
from benchmarks.citynav.run_benchmark.episode_runner import run_episode
from worlds.bench.adapter import load_objects, load_split, parse_episode
from worlds.bench.paths import OBJECTS_JSON, assert_available, split_path
from worlds.bench.run_citynav import _build_compiler, _load_config

_DEFAULT_CONFIG = _REPO_ROOT / "configs" / "citynav.yaml"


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


def _done_ids(out_dir: Path) -> set[str]:
    """Episodes this run root already answered, so a resume continues coverage.

    The predicate is ``analysis.rows.done_qualify``, the one every reader
    shares: an episode is done once it has a row whose status is neither ``infra`` (the attempt
    never got a fair run: the next pass re-attempts it) nor ``flying`` (an
    un-flown pre-flight binding). Excluded rows stay as an audit trail.
    """
    done: set[str] = set()
    ledger = out_dir / _episodes.EPISODES_JSONL
    if not ledger.exists():
        return done
    with ledger.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            eid = _rows.done_qualify(row)
            if eid is not None:
                done.add(eid)
    return done


def _run_one(compiler, objects_by_map, cfg, out_dir: Path, orig_idx: int,
             row: dict, idx: int, total: int) -> tuple[dict | None, bool]:
    """Fly one episode into its own attempt directory and land its row.

    The flight and the landing are ``run_benchmark.episode_runner``'s; what is
    here is this loop's own accounting for an attempt that produced nothing.
    """
    episode_id = parse_episode(row, row_index=orig_idx).episode_id
    workdir = record.mint_workdir(out_dir, episode_id)
    rec, failed_oom = run_episode(
        row, cfg, objects_by_map, compiler, out_dir,
        orig_idx=orig_idx, idx=idx, total=total, workdir=workdir,
    )
    if rec is None:
        # No record: an infra abort (CUDA/CuPy contention, a serve that died
        # under the episode) or an episode whose map carries no ground truth.
        # Excluded from SR and re-queued; never a scored zero.
        record.infra_row(
            episode_id,
            workdir=workdir,
            out_root=out_dir,
            error="cuda_oom" if failed_oom else "no_record",
        )
        return None, bool(failed_oom)
    return rec, False


# --- worker-process state (one compiler per process; built post-fork) ---
_W: dict = {}


def _winit(config_path: str, out_dir_str: str) -> None:
    cfg = _load_config(config_path)
    _W["cfg"] = cfg
    _W["objects"] = load_objects(OBJECTS_JSON)
    _W["compiler"] = _build_compiler(cfg)
    _W["out_dir"] = Path(out_dir_str)


def _wtask(item: tuple) -> tuple[dict | None, bool]:
    orig_idx, row, total = item
    return _run_one(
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

    from worlds.bench.paths import CITYNAV_NATIVE_RGBD_DIR, TILES_DIR
    from worlds.perception.sam.detect_client import _endpoints

    # The probes below are the output; httpx's per-request INFO lines
    # interleave with the report and read like part of it.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    rows: list[tuple[str, bool, str]] = []

    # Config first: loading it exports the YAML knobs the rest read from env.
    try:
        _load_config(config_path)
        rows.append(("config", True, config_path))
    except Exception as exc:  # noqa: BLE001
        rows.append(("config", False, f"{type(exc).__name__}: {exc}"))

    # Data: the splits assert_available covers, then the two baked artifacts it
    # deliberately does not (a skipped bake is the failure that surfaces late).
    try:
        assert_available()
        if not any(TILES_DIR.glob("*_graph.npz")):
            raise FileNotFoundError(
                f"no *_graph.npz under {TILES_DIR}; run scripts/bake_data.sh "
                "(step 2), or point SEARCH_CITYNAV_TILES at your bake"
            )
        if not any(CITYNAV_NATIVE_RGBD_DIR.glob("*.png")):
            raise FileNotFoundError(
                f"no rasters under {CITYNAV_NATIVE_RGBD_DIR}; run "
                "scripts/bake_data.sh (step 1, needs the rasterize env)"
            )
        rows.append(("data", True, str(TILES_DIR)))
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
    for url in _endpoints():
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


def main(argv: list[str] | None = None) -> int:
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
    p.add_argument("--skip-done", nargs="*", default=[], metavar="ROOT",
                   help="Other run roots whose scored episodes this run does not "
                        "fly again (a restart onto a new root or a re-cut slice "
                        "carries every finished episode forward; their rows stay "
                        "in those roots). Recorded in the manifest.")
    p.add_argument("--check", action="store_true",
                   help="Probe config/data/SAM/LLM and exit; run this first.")
    args = p.parse_args(argv)

    if args.check:
        return _check(args.config, args.split)

    assert_available()  # loud, recipe-bearing error when the data isn't fetched
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = _selected(
        args.split, args.sample_seed, args.sample_offset, args.limit
    )
    done = _done_ids(out_dir)
    skip_roots = [Path(r).expanduser().resolve() for r in args.skip_done]
    carried = set().union(*(_done_ids(r) for r in skip_roots)) if skip_roots else set()
    done |= carried
    indexed = [
        (i, row) for i, row in selected
        if parse_episode(row, row_index=i).episode_id not in done
    ]
    total = len(indexed)
    print(f"[{args.split}] selected={len(selected)} done={len(done)} "
          f"(carried from --skip-done: {len(carried)}) pending={total} "
          f"seed={args.sample_seed} offset={args.sample_offset} limit={args.limit}",
          flush=True)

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
    manifest_cfg = _load_config(args.config)
    build_manifest(
        out_root=out_dir, config_path=Path(args.config), split=args.split,
        sample_seed=args.sample_seed, sample_offset=args.sample_offset,
        limit=args.limit, workers=args.workers,
        episode_ids=[parse_episode(r, row_index=i).episode_id for i, r in selected],
        sensor_description=_sensor_description(manifest_cfg),
        cfg=manifest_cfg,
        skip_done=[str(r) for r in skip_roots],
    )

    landed: list[dict] = []
    excluded = 0
    t0 = time.monotonic()

    def _crashed() -> int:
        return sum(1 for r in landed if r.get("status") == _episodes.STATUS_CRASHED)

    if args.workers <= 1:
        cfg = _load_config(args.config)
        objects_by_map = load_objects(OBJECTS_JSON)
        compiler = _build_compiler(cfg)
        for i, (orig_idx, row) in enumerate(indexed):
            rec, failed_oom = _run_one(
                compiler, objects_by_map, cfg, out_dir, orig_idx, row, i, total
            )
            if rec is not None:
                landed.append(rec)
            elif failed_oom:
                excluded += 1
    else:
        # spawn, not fork: a CUDA context cannot survive fork(), and a worker
        # that inherits one dies on "cudaErrorInitializationError" at its first
        # device call. Every worker builds its own compiler in _winit anyway,
        # so there is no inherited state worth keeping; spawn only costs a
        # re-import per worker at startup.
        ctx = mp.get_context("spawn")
        tasks = [(orig_idx, row, total) for orig_idx, row in indexed]
        n_done = 0
        with ctx.Pool(processes=args.workers, initializer=_winit,
                      initargs=(args.config, str(out_dir))) as pool:
            for rec, failed_oom in pool.imap_unordered(_wtask, tasks, chunksize=1):
                n_done += 1
                if rec is not None:
                    landed.append(rec)
                elif failed_oom:
                    excluded += 1
                if n_done % 10 == 0 or n_done == total:
                    el = time.monotonic() - t0
                    sr = 100.0 * sum(
                        r["metrics"]["SR"] for r in landed
                    ) / max(1, len(landed))
                    print(f"  ..{n_done}/{total} done  completed={len(landed)} "
                          f"(crashed={_crashed()}) excluded={excluded}  "
                          f"running SR={sr:.1f}%  ({el:.0f}s)",
                          flush=True)
    wall_s = time.monotonic() - t0

    crashed = _crashed()
    print(f"\nWORLDS CityNav [{args.split}]  n={len(landed)}"
          f"{f' ({crashed} crashed, scored as failures)' if crashed else ''}"
          f"{f' (+{excluded} infra-excluded)' if excluded else ''}  ({wall_s:.0f}s)")
    print(f"  ledger: {out_dir / _episodes.EPISODES_JSONL}")
    # The ledger is the number. Quoting an SR from this loop's own in-memory
    # tally would be a second definition of a question the canonical reader
    # already answers, and the two would drift.
    print(f"  read it: python -m benchmarks.citynav.analysis.run_report {out_dir}")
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
