"""CityNav benchmark CLI -- the ``worlds-bench`` entry point (``cli:main``).

Runs the WORLDS pipeline over a CityNav split and reports SR / NE / OSR. Reuses
the per-episode machinery in ``run_citynav`` (the byte-identical correctness
oracle); this module is just the split loop + aggregation.

``--workers K`` fans episodes across K worker processes (each builds its own
compiler; an episode is orchestration plus HTTP calls with no in-process model,
so the workers do not contend for a GPU), and
``--sample N`` selects N evenly-spaced episodes across the split for a
representative subset. With ``--workers 1`` the loop is byte-identical to the
serial path.
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

try:  # optional: load repo-root .env (LLM_*, SAM_VIDEO_SERVER_URL, CITYNAV_ROOT)
    from dotenv import load_dotenv

    load_dotenv(_REPO_ROOT / ".env", override=False)
except Exception:  # noqa: BLE001
    pass

from worlds.bench.adapter import load_objects, load_split
from worlds.bench.eval import aggregate
from worlds.bench.paths import OBJECTS_JSON, assert_available, split_path
from worlds.bench.run_citynav import _build_compiler, _dispatch_one, _load_config

_DEFAULT_CONFIG = _REPO_ROOT / "configs" / "citynav.yaml"


def _select(indexed: list, sample: int, limit: int) -> list:
    """Pick the episode subset. ``--sample`` (evenly-spaced, representative
    across all maps) takes precedence over ``--limit`` (first N)."""
    if sample > 0 and sample < len(indexed):
        step = len(indexed) / sample
        pick = sorted({int(i * step) for i in range(sample)})
        return [indexed[i] for i in pick]
    if limit > 0:
        return indexed[:limit]
    return indexed


def _run_one(compiler, objects_by_map, cfg, out_dir: Path, orig_idx: int, row: dict,
             idx: int, total: int, pred_fh) -> tuple[dict | None, bool]:
    """Set the per-episode workdir and dispatch one episode."""
    ep_workdir = out_dir / "episodes" / f"{orig_idx:06d}"
    ep_workdir.mkdir(parents=True, exist_ok=True)
    os.environ["SEARCH_COMPILE_WORKDIR"] = str(ep_workdir)
    compiler.workdir = ep_workdir  # compiler captured workdir at build; refresh per episode
    per_episode: list[dict] = []
    _rec, failed_oom = _dispatch_one(
        row=row, orig_idx=orig_idx, idx=idx, total=total, compiler=compiler,
        objects_by_map=objects_by_map, cfg=cfg,
        profile_enabled=False, pred_fh=pred_fh, per_episode=per_episode,
    )
    return (per_episode[0] if per_episode else None), bool(failed_oom)


# --- worker-process state (one compiler per process; built post-fork) ---
_W: dict = {}


def _winit(config_path: str, out_dir_str: str) -> None:
    cfg = _load_config(config_path)
    _W["cfg"] = cfg
    _W["objects"] = load_objects(OBJECTS_JSON)
    _W["compiler"] = _build_compiler(cfg)
    _W["out_dir"] = Path(out_dir_str)
    _W["shard"] = open(_W["out_dir"] / f"pred_shard_{os.getpid()}.jsonl", "a")


def _wtask(item: tuple) -> tuple[dict | None, bool]:
    orig_idx, row, total = item
    metrics, failed_oom = _run_one(
        _W["compiler"], _W["objects"], _W["cfg"], _W["out_dir"],
        orig_idx, row, 0, total, _W["shard"],
    )
    _W["shard"].flush()
    return metrics, failed_oom


def _check(config_path: str) -> int:
    """Probe every leg a run needs and report which one is broken.

    A run needs config + data + SAM + an LLM endpoint, but only the data is
    hard-checked up front (``assert_available``), and that check deliberately
    skips the baked artifacts. A wrong ``SAM_VIDEO_SERVER_URL``, a missing API
    key, or a skipped bake step therefore surface minutes later from inside an
    episode, where the traceback names neither the cause nor the fix. This
    exits non-zero on the first thing a reproducer would have to fix, and costs
    one LLM token.
    """
    import logging

    import httpx

    from worlds.bench.paths import CITYNAV_NATIVE_RGBD_DIR, TILES_DIR
    from worlds.perception.sam3_1_video_adapter import _endpoints

    # The probes below are the output; httpx's per-request INFO lines
    # interleave with the report and read like part of it.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    rows: list[tuple[str, bool, str]] = []

    # Config first: loading it exports the YAML knobs the rest read from env.
    cfg = None
    try:
        cfg = _load_config(config_path)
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
                "(step 3), or point SEARCH_CITYNAV_TILES at your bake"
            )
        if not any(CITYNAV_NATIVE_RGBD_DIR.glob("*.png")):
            raise FileNotFoundError(
                f"no rasters under {CITYNAV_NATIVE_RGBD_DIR}; run "
                "scripts/bake_data.sh (step 1, needs the rasterize env)"
            )
        rows.append(("data", True, str(TILES_DIR)))
    except Exception as exc:  # noqa: BLE001
        rows.append(("data", False, str(exc)))

    # cupy: required to run episodes, though not to bake. The runtime detection
    # merge takes a device-resident view of the mask cache with no numpy path,
    # so without cupy an episode dies partway through, after the LLM calls have
    # already been paid for. Catch it here instead.
    try:
        import cupy  # noqa: F401

        n_dev = cupy.cuda.runtime.getDeviceCount()
        if n_dev < 1:
            raise RuntimeError("cupy imported but reports no CUDA device")
        # Actually compute. Importing cupy and counting devices both succeed on
        # an install whose CUDA libraries are incomplete (a missing libnvrtc.so
        # only surfaces when a kernel is built), which would make this check
        # pass and the run fail anyway. Exercise both paths the merge uses:
        # elementwise, which JITs via NVRTC, and matmul, which needs cuBLAS.
        _a = cupy.arange(4, dtype=cupy.uint8).reshape(2, 2)
        if int((_a + 1).sum()) != 10 or int((_a @ _a.T).sum()) != 20:
            raise RuntimeError("cupy returned wrong results for a trivial kernel")
        rows.append(("cupy", True, f"{cupy.__version__}, {n_dev} CUDA device(s), kernels OK"))
    except Exception as exc:  # noqa: BLE001
        rows.append(("cupy", False,
                     f"{type(exc).__name__}: {exc}; episodes need cupy "
                     "(the bake does not). Install the build matching your CUDA, "
                     "e.g. `pip install cupy-cuda12x`."))

    # SAM: every replica must answer, since the runtime load-balances across them.
    for url in _endpoints():
        try:
            r = httpx.get(f"{url}/health", timeout=10.0)
            r.raise_for_status()
            rows.append(("sam", True, f"{url} -> {r.json().get('model_id', '?')}"))
        except Exception as exc:  # noqa: BLE001
            rows.append(("sam", False, f"{url}: {type(exc).__name__}: {exc}"))

    # LLM: a bounded 1-token completion. Reports the model actually sent on the
    # wire, since a shell/.env LLM_MODEL overrides the config's llm_model and
    # silently reproducing against the wrong model is the costly failure here.
    base = os.environ.get("LLM_BASE_URL", "")
    model = os.environ.get("LLM_MODEL") or (getattr(cfg, "llm_model", None) or "")
    key = os.environ.get("LLM_API_KEY", "")
    if not base:
        rows.append(("llm", False, "LLM_BASE_URL unset; cp .env.example .env"))
    elif not model:
        rows.append(("llm", False, "no model: set LLM_MODEL or the config's llm_model"))
    else:
        for ep in [u.strip() for u in base.split(",") if u.strip()]:
            headers = {"Content-Type": "application/json"}
            if key and key != "EMPTY":
                headers["Authorization"] = f"Bearer {key}"
            try:
                r = httpx.post(
                    ep.rstrip("/") + "/chat/completions",
                    headers=headers,
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": "ping"}],
                        "max_tokens": 1,
                    },
                    timeout=60.0,
                )
                r.raise_for_status()
                rows.append(("llm", True, f"{ep} -> {model}"))
            except Exception as exc:  # noqa: BLE001
                detail = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, httpx.HTTPStatusError):
                    detail = f"HTTP {exc.response.status_code}: {exc.response.text[:200]}"
                rows.append(("llm", False, f"{ep} ({model}) {detail}"))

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
    p.add_argument("--limit", type=int, default=0, help="Only the first N episodes (0 = all).")
    p.add_argument("--sample", type=int, default=0,
                   help="Evenly-spaced N episodes across the split (representative subset; 0 = off).")
    p.add_argument("--workers", type=int, default=1,
                   help="Parallel worker processes (default 1 = serial).")
    p.add_argument("--out-dir", default="output/citynav", help="Output directory.")
    p.add_argument("--check", action="store_true",
                   help="Probe config/data/SAM/LLM and exit; run this first.")
    args = p.parse_args(argv)

    if args.check:
        return _check(args.config)

    assert_available()  # loud, recipe-bearing error when the data isn't fetched
    indexed = _select(list(enumerate(load_split(split_path(args.split)))), args.sample, args.limit)
    total = len(indexed)

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "predictions.jsonl"

    per_episode: list[dict] = []
    excluded = 0
    t0 = time.monotonic()

    if args.workers <= 1:
        cfg = _load_config(args.config)
        objects_by_map = load_objects(OBJECTS_JSON)
        compiler = _build_compiler(cfg)
        with open(preds_path, "w") as pred_fh:
            for i, (orig_idx, row) in enumerate(indexed):
                metrics, failed_oom = _run_one(
                    compiler, objects_by_map, cfg, out_dir, orig_idx, row, i, total, pred_fh
                )
                if metrics is not None:
                    per_episode.append(metrics)
                elif failed_oom:
                    excluded += 1
    else:
        # clear stale shards from a prior run in this out-dir
        for f in glob.glob(str(out_dir / "pred_shard_*.jsonl")):
            os.remove(f)
        # spawn, not fork: a CUDA context cannot survive fork(), and the
        # runtime detection merge is CUDA-only, so forked workers die on
        # "cudaErrorInitializationError: initialization error" at the first
        # merge. Every worker builds its own compiler in _winit anyway, so
        # there is no inherited state worth keeping; spawn only costs a
        # re-import per worker at startup.
        ctx = mp.get_context("spawn")
        tasks = [(orig_idx, row, total) for orig_idx, row in indexed]
        done = 0
        with ctx.Pool(processes=args.workers, initializer=_winit,
                      initargs=(args.config, str(out_dir))) as pool:
            for metrics, failed_oom in pool.imap_unordered(_wtask, tasks, chunksize=1):
                done += 1
                if metrics is not None:
                    per_episode.append(metrics)
                elif failed_oom:
                    excluded += 1
                if done % 10 == 0 or done == total:
                    el = time.monotonic() - t0
                    sr = 100.0 * sum(m["SR"] for m in per_episode) / max(1, len(per_episode))
                    print(f"  ..{done}/{total} done  completed={len(per_episode)} "
                          f"excluded={excluded}  running SR={sr:.1f}%  ({el:.0f}s)", flush=True)
        # merge worker shards into predictions.jsonl
        with open(preds_path, "w") as out:
            for f in sorted(glob.glob(str(out_dir / "pred_shard_*.jsonl"))):
                out.write(Path(f).read_text())
    wall_s = time.monotonic() - t0

    summary = aggregate(per_episode)
    summary["split"] = args.split
    summary["wall_s"] = round(wall_s, 1)
    summary["n_completed"] = len(per_episode)
    summary["n_excluded_infra"] = excluded
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print(f"\nWORLDS CityNav [{args.split}]  n={len(per_episode)}"
          f"{f' (+{excluded} infra-excluded)' if excluded else ''}  ({wall_s:.0f}s)")
    # SPL is quarantined to null under the byte-faithful canonical key; the
    # paper-comparable Anderson SPL is emitted under spl_pos (worlds/bench/eval.py).
    for key in ("SR", "NE", "OSR", "spl_pos", "SR_pct", "OSR_pct", "spl_pos_pct"):
        if key in summary and isinstance(summary[key], (int, float)):
            print(f"  {key:10s} {summary[key]}")
    print(f"  predictions: {preds_path}")
    print(f"  summary:     {out_dir / 'summary.json'}")
    if total and not per_episode:
        # Every episode failed. Without this the run prints n=0, writes a
        # summary of nothing, and exits 0, which reads as success. The usual
        # cause is data the harness can open but cannot use: tiles baked by a
        # different pipeline, or a partial bake.
        print(f"\nERROR: all {total} episode(s) failed; no metrics were produced.\n"
              "       Check the traceback above. If it names a missing key in a\n"
              "       tile archive, the tiles under SEARCH_CITYNAV_TILES were not\n"
              "       baked by this repo's scripts/bake_data.sh.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
