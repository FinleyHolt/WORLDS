#!/usr/bin/env python3
"""Prebake feature graphs and enrichments for existing tiles.

Builds the ObjectGraph and enrichment (zones, places, corridors) for each
tile and saves them as a binary ``{stem}_graph.npz`` plus a companion
``{stem}_nodes.json``.  This avoids expensive O(n²) graph construction and
enrichment computation at compile time.

Usage:
    python -m worlds.sws.ingest.bake_graphs --tiles-dir tiles/ao_2000m --workers 16

GPU placement: when multiple GPUs are visible the bake distributes worker
processes round-robin across them by setting ``CUDA_VISIBLE_DEVICES`` per
worker. Without this, every cupy worker defaults to GPU 0 and the other
GPUs sit idle. Override via ``--gpus`` (comma-separated indices) or
``--no-gpu-pool`` to inherit the parent's CUDA_VISIBLE_DEVICES unchanged.
"""

from __future__ import annotations


import argparse
import json
import logging
import multiprocessing as mp
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from pathlib import Path

try:  # optional: load repo-root .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[3] / ".env", override=False)
except Exception:  # noqa: BLE001 — .env loading is a convenience, not required
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("bake_graphs")


def _bake_one(tile_stem: str, tiles_dir: str) -> tuple[str, float, int]:
    """Build and save graph + enrichment for one tile.

    Returns (tile_name, elapsed, n_nodes).
    """
    from worlds.sws.graph import (
        build_object_graph,
        save_graph,
    )

    tiles = Path(tiles_dir)
    feat_path = tiles / f"{tile_stem}_features.json"
    meta_path = tiles / f"{tile_stem}_meta.json"

    with open(feat_path) as f:
        features = json.load(f)

    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}; cannot determine cell_size_m for {tile_stem}."
        )
    with open(meta_path) as f:
        meta = json.load(f)
    if "cell_size_m" not in meta:
        raise ValueError(
            f"{meta_path} has no 'cell_size_m' key; re-generate the tile metadata."
        )
    cell_size_m = float(meta["cell_size_m"])

    t0 = time.monotonic()

    graph = build_object_graph(features, cell_size_m=cell_size_m)
    path_stem = str(tiles / tile_stem)
    save_graph(graph, path_stem)

    elapsed = time.monotonic() - t0
    return tile_stem, elapsed, len(graph.nodes)


def _resolve_gpu_pool(arg: str | None, no_gpu_pool: bool) -> list[str] | None:
    """Resolve the per-worker GPU index list.

    Returns ``None`` when the parent's ``CUDA_VISIBLE_DEVICES`` should be
    inherited unchanged (single-GPU case or ``--no-gpu-pool``). Otherwise
    returns a list of strings; workers cycle through these via
    ``CUDA_VISIBLE_DEVICES`` set in the spawn initialiser.
    """
    if no_gpu_pool:
        return None
    if arg is not None:
        return [s.strip() for s in arg.split(",") if s.strip()]
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    if inherited:
        parts = [s.strip() for s in inherited.split(",") if s.strip()]
        return parts if len(parts) > 1 else None
    # Probe nvidia-smi for visible GPUs. Fall back to no-pool on failure
    # so the bake still runs in CPU-only / single-GPU envs.
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--list-gpus"], stderr=subprocess.DEVNULL, timeout=2
        ).decode()
        n = sum(1 for line in out.splitlines() if line.strip())
        if n > 1:
            return [str(i) for i in range(n)]
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        pass
    return None


def _worker_init(gpu_pool: list[str], counter) -> None:
    """ProcessPool initialiser. Pin this worker to one GPU via
    ``CUDA_VISIBLE_DEVICES`` round-robin assignment so cupy contexts
    spread across the visible devices instead of all stacking on GPU 0.
    """
    with counter.get_lock():
        idx = counter.value
        counter.value += 1
    gpu = gpu_pool[idx % len(gpu_pool)]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu


def main():
    parser = argparse.ArgumentParser(
        description="Prebake feature graphs and enrichments for tiles"
    )
    parser.add_argument(
        "--tiles-dir",
        default="tiles/ao_2000m",
        help="Directory containing tile .npz and _features.json files",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Parallel workers for graph building",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebake even if sidecar files already exist",
    )
    parser.add_argument(
        "--filter",
        default=None,
        help="Only bake tiles matching this substring (e.g. 'austin_downtown')",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help=(
            "Comma-separated GPU indices to round-robin workers across "
            "(e.g. '0,1,2,3'). Default: detect from CUDA_VISIBLE_DEVICES "
            "or nvidia-smi."
        ),
    )
    parser.add_argument(
        "--no-gpu-pool",
        action="store_true",
        help=(
            "Disable per-worker GPU pinning. All workers inherit the "
            "parent's CUDA_VISIBLE_DEVICES (cupy will default to GPU 0)."
        ),
    )
    args = parser.parse_args()

    tiles_dir = Path(args.tiles_dir)
    feat_files = sorted(tiles_dir.glob("*_features.json"))

    # Derive tile stems (e.g. "chicago_loop_5m_400")
    stems = [f.name.replace("_features.json", "") for f in feat_files]

    if args.filter:
        stems = [s for s in stems if args.filter in s]

    if not args.force:
        stems = [s for s in stems if not (tiles_dir / f"{s}_graph.json").exists()]

    if not stems:
        log.info("All graphs up to date, nothing to bake")
        return

    gpu_pool = _resolve_gpu_pool(args.gpus, args.no_gpu_pool)
    if gpu_pool:
        log.info(
            "Baking %d graphs (workers=%d, GPU pool=%s)",
            len(stems),
            args.workers,
            ",".join(gpu_pool),
        )
    else:
        log.info(
            "Baking %d graphs (workers=%d, single-GPU / inherit)",
            len(stems),
            args.workers,
        )
    t_start = time.monotonic()

    pool_kwargs: dict = {"max_workers": args.workers}
    if gpu_pool:
        # ``mp.get_context("spawn")`` ensures children inherit a clean env;
        # ``initializer`` runs once per worker process, before any cupy
        # import, so the pin lands before device 0 is grabbed.
        ctx = mp.get_context("spawn")
        counter = ctx.Value("i", 0)
        pool_kwargs["mp_context"] = ctx
        pool_kwargs["initializer"] = _worker_init
        pool_kwargs["initargs"] = (gpu_pool, counter)

    with ProcessPoolExecutor(**pool_kwargs) as pool:
        futures = {pool.submit(_bake_one, s, str(args.tiles_dir)): s for s in stems}
        done = 0
        for fut in as_completed(futures):
            done += 1
            stem = futures[fut]
            try:
                tile_name, elapsed, n_nodes = fut.result()
                log.info(
                    "  [%d/%d] %s: %d nodes, %.1fs",
                    done,
                    len(stems),
                    tile_name,
                    n_nodes,
                    elapsed,
                )
            except Exception as e:
                log.error("  [%d/%d] %s FAILED: %s", done, len(stems), stem, e)

    total = time.monotonic() - t_start
    log.info("Done: %d tiles baked in %.1fs", len(stems), total)


if __name__ == "__main__":
    main()
