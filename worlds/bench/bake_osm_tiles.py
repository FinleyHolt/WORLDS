#!/usr/bin/env python3
"""Bake the OSM-only prior into the tile sidecars the runner loads.

The prior is the tags-verbatim OSM bake: one ``<block>_features.json`` per
block holding ``{"prior": [row, ...]}`` with the raw OSM tags flat on each
row. This baker groups those rows by tag family into the nine category lists
``worlds.sws.graph.build_object_graph`` consumes and writes, into a sibling
tile dir, everything ``worlds.bench.run_citynav`` reads per block:

  ``<block>_features.json``   the same rows, grouped by category
  ``<block>_graph.npz`` + ``<block>_nodes.json``   the SWS graph (edges baked)
  ``<block>_mask_cache.npz``  the prebake footprints, for the runtime matcher
  ``<block>_scene.npz``       one label mask per category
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

Edges are computed on the GPU (cupy). Run inside the ``worlds`` env::

    python -m worlds.bench.bake_osm_tiles \\
        --src tiles/citynav_2m_osmv3 --out tiles/citynav_2m_osmv3_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from worlds.bench.adapter import save_scene
from worlds.sws.graph import build_object_graph, load_graph, save_graph
from worlds.sws.graph.mask_cache import build_mask_cache, save_mask_cache
from worlds.sws.scene import LabelMask

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("bake_osm_tiles")

#: The bake's provenance sidecar: per block, when, from where and at which
#: commit it was baked. Not content, so ``bake_sha256`` skips it.
PROVENANCE_SIDECAR = "bake_provenance.json"

# The category keys the tools and prompts name; ``search_features`` resolves
# ``category=`` against these as graph class names.
CATEGORIES: tuple[str, ...] = (
    "buildings",
    "roads",
    "water",
    "parking",
    "natural",
    "man_made",
    "leisure",
    "landuse",
    "pois",
)


def category_of(row: dict) -> str:
    """The category a tags-verbatim OSM row files under, by tag family.

    First match wins, in the order listed: a ``building=*`` row that also
    carries ``parking=*`` is a building.
    """
    if "building" in row:
        return "buildings"
    if "highway" in row:
        return "roads"
    if row.get("natural") == "water" or "waterway" in row or "water" in row:
        return "water"
    if row.get("amenity") == "parking" or "parking" in row:
        return "parking"
    if "natural" in row:
        return "natural"
    if "man_made" in row:
        return "man_made"
    if "leisure" in row:
        return "leisure"
    if "landuse" in row:
        return "landuse"
    return "pois"


def split_by_category(rows: list[dict]) -> dict[str, list[dict]]:
    """Group rows into ``{category: [row, ...]}``, source order kept."""
    out: dict[str, list[dict]] = {}
    for row in rows:
        out.setdefault(category_of(row), []).append(row)
    return out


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
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode().strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _scene_from_features(
    features: dict[str, list[dict]], grid_shape: tuple[int, int]
) -> list[LabelMask]:
    H, W = grid_shape
    scene: list[LabelMask] = []
    for cat in CATEGORIES:
        rows = features.get(cat) or []
        if not rows:
            continue
        mask = np.zeros((H, W), dtype=bool)
        for row in rows:
            for r, c in row.get("cells") or []:
                if 0 <= r < H and 0 <= c < W:
                    mask[r, c] = True
        if mask.any():
            scene.append(LabelMask(label=cat, mask=mask, source="osm"))
    return scene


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
    save_scene(out / f"{block}_scene.npz", _scene_from_features(features, (H, W)), (H, W))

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
    ap.add_argument("--src", default="tiles/citynav_2m_osmv3")
    ap.add_argument("--out", default="tiles/citynav_2m_osmv3_v1")
    ap.add_argument("--filter", default=None, help="only blocks containing this substring")
    ap.add_argument("--force", action="store_true", help="rebake blocks whose _graph.npz exists")
    args = ap.parse_args(argv)

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    blocks = sorted(p.name[: -len("_features.json")] for p in src.glob("*_features.json"))
    if args.filter:
        blocks = [b for b in blocks if args.filter in b]
    if not args.force:
        blocks = [b for b in blocks if not (out / f"{b}_graph.npz").exists()]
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
