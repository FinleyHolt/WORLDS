#!/usr/bin/env python3
"""Bake the OSM-only prior into the tile sidecars the runner loads.

The prior is the tags-verbatim OSM bake: one ``<block>_features.json`` per
block holding ``{"prior": [row, ...]}`` with the raw OSM tags flat on each
row. This baker groups those rows by tag family into the nine category lists
``worlds.sws.graph.build_object_graph`` consumes (``worlds.sws.osm_prior``)
and writes, into a sibling tile dir, everything the runner
(:mod:`benchmarks.citynav.run.block`, :mod:`benchmarks.citynav.run.episode_setup`)
reads per block:

  ``<block>_features.json``   the same rows, grouped by category
  ``<block>_graph.npz`` + ``<block>_nodes.json``   the SWS graph (edges baked)
  ``<block>_mask_cache.npz``  the prebake footprints, for the runtime matcher
  ``<block>_meta.json``       the source meta plus the ``bake.v1_graph`` stamp

Node ids are ``<category>_<i>`` (the row's index within its category list),
so the graph, the runner's feature index, and the mask-cache hints key the
same way by construction. The rows themselves are written verbatim; the
prior's content is the source bake's, and ``bake.v1_graph`` stamps the
sha over the source features set so a run can say which prior it flew.

Everything above is a function of the source prior, so two bakes of one
prior hash equal (``benchmarks.citynav.paths.bake_sha256``). When, from
where and at which commit a block was baked is provenance, not content: it
lands in ``bake_provenance.json`` beside the blocks, which the hash skips.

Edges are computed on the GPU when cupy finds one, else in numpy, with
identical results (``worlds.sws.graph.builder``). Run inside the ``worlds``
env::

    python -m benchmarks.citynav.bake_osm_tiles \\
        --src tiles/citynav_2m_osmv3 --out tiles/citynav_2m_osmv3_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmarks.citynav.paths import PROVENANCE_SIDECAR, REPO_ROOT
from worlds.sws.graph import build_object_graph, load_graph, save_graph
from worlds.sws.graph.io import GRAPH_SCHEMA_VERSION
from worlds.sws.graph.mask_cache import build_mask_cache, save_mask_cache
from worlds.sws.osm_prior import split_by_category

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("bake_osm_tiles")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features_set_sha256(src: Path) -> str:
    """One hash over every ``*_features.json`` in ``src`` (names and bytes)."""
    h = hashlib.sha256()
    for f in sorted(src.glob("*_features.json")):
        h.update(f.name.encode())
        h.update(b"\0")
        h.update(_sha256_file(f).encode())
    return h.hexdigest()


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode().strip()
    except (OSError, subprocess.SubprocessError):
        return None


def is_baked(block: str, out: Path) -> bool:
    """Whether ``out`` holds ``block``'s graph at this code's schema
    (``GRAPH_SCHEMA_VERSION``): a graph of another schema, or one that does
    not open, is baked again, since a run refuses to load it."""
    try:
        with np.load(out / f"{block}_graph.npz") as data:
            return int(data["schema_version"]) == GRAPH_SCHEMA_VERSION
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
        return False


def bake_block(block: str, src: Path, out: Path, *, set_sha: str) -> dict:
    """Bake one block's sidecars into ``out``. Returns the content stamp."""
    src_feat = src / f"{block}_features.json"
    src_meta = src / f"{block}_meta.json"
    meta = json.loads(src_meta.read_text())
    H, W = (int(v) for v in meta["grid_shape"])
    cell_size_m = float(meta["cell_size_m"])

    rows = json.loads(src_feat.read_text())["prior"]
    features = split_by_category(rows)

    t0 = time.monotonic()
    graph = build_object_graph(features, cell_size_m=cell_size_m, grid_shape=(H, W))
    # ``_extract_tags`` withholds the OSM ``source=`` tag; the bake's own
    # provenance channel rides the same key and the prior test reads it.
    for cat, cat_rows in features.items():
        for i, row in enumerate(cat_rows):
            node = graph.nodes.get(f"{cat}_{i}")
            if node is not None:
                node.tags["source"] = str(row["source"])
    n_edges = int(graph.__dict__["_edge_columns"]["src"].shape[0])

    out_stem = str(out / block)
    save_graph(graph, out_stem)
    cache = build_mask_cache(graph, (H, W), features=features)
    save_mask_cache(out_stem, cache)
    (out / f"{block}_features.json").write_text(json.dumps(features))

    # The written graph must read back as the graph that was built.
    reloaded = load_graph(out_stem)
    if set(reloaded.nodes) != set(graph.nodes):
        raise RuntimeError(f"{block}: graph round-trip lost nodes")

    stamp = {
        "features_set_sha256": set_sha,
        "features_sha256": _sha256_file(src_feat),
        "n_rows": len(rows),
        "n_nodes": len(graph.nodes),
        "n_edges": n_edges,
        "categories": {cat: len(v) for cat, v in features.items()},
    }
    meta.setdefault("bake", {})["v1_graph"] = stamp
    (out / f"{block}_meta.json").write_text(json.dumps(meta, indent=1))
    log.info(
        "  %s: %d rows -> %d nodes, %d edges in %.1fs (%s)",
        block,
        len(rows),
        len(graph.nodes),
        n_edges,
        time.monotonic() - t0,
        ", ".join(f"{k}={v}" for k, v in sorted(stamp["categories"].items())),
    )
    return stamp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--src", default="tiles/citynav_2m_osmv3",
                    help="the OSM prior: one <block>_features.json and <block>_meta.json per "
                         "block (default: %(default)s)")
    ap.add_argument("--out", default="tiles/citynav_2m_osmv3_v1",
                    help="where the baked blocks go; SEARCH_CITYNAV_TILES points the run at it "
                         "(default: %(default)s)")
    ap.add_argument("--filter", default=None, help="only blocks containing this substring")
    ap.add_argument("--force", action="store_true",
                    help="re-bake every block, including those already baked at this schema")
    args = ap.parse_args(argv)

    src = Path(args.src)
    out = Path(args.out)
    blocks = sorted(p.name[: -len("_features.json")] for p in src.glob("*_features.json"))
    if not blocks:
        log.error("no *_features.json under --src %s: no prior to bake", src)
        return 1
    if args.filter:
        blocks = [b for b in blocks if args.filter in b]
        if not blocks:
            log.error("no block under --src %s matches --filter %r", src, args.filter)
            return 1
    out.mkdir(parents=True, exist_ok=True)
    if not args.force:
        blocks = [b for b in blocks if not is_baked(b, out)]
    if not blocks:
        log.info("nothing to bake under %s", out)
        return 0

    set_sha = features_set_sha256(src)
    log.info("baking %d blocks from %s into %s (features set %s)", len(blocks), src, out, set_sha[:12])
    bake_path, provenance_path = out / "bake.json", out / PROVENANCE_SIDECAR
    stamps: dict[str, dict] = (
        json.loads(bake_path.read_text())["blocks"] if bake_path.is_file() else {}
    )
    provenance: dict[str, dict] = (
        json.loads(provenance_path.read_text())["blocks"] if provenance_path.is_file() else {}
    )
    git_sha = _git_sha()
    t_start = time.monotonic()
    for i, block in enumerate(blocks, 1):
        log.info("[%d/%d] %s", i, len(blocks), block)
        stamps[block] = bake_block(block, src, out, set_sha=set_sha)
        provenance[block] = {
            "source_dir": str(src),
            "baked_at_utc": datetime.fromtimestamp(time.time(), timezone.utc).isoformat(
                timespec="seconds"
            ),
            "bake_git_sha": git_sha,
        }
    bake_path.write_text(
        json.dumps({"features_set_sha256": set_sha, "blocks": stamps}, indent=1, sort_keys=True)
    )
    provenance_path.write_text(json.dumps({"blocks": provenance}, indent=1, sort_keys=True))
    log.info("done: %d blocks in %.1fs", len(blocks), time.monotonic() - t_start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
