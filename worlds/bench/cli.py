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
    args = p.parse_args(argv)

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
        ctx = mp.get_context("fork")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
