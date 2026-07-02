"""Tile-querying tools for the parse-first reasoning engine's resolver.

Each tool operates on the tile's scene (``list[LabelMask]``) and spatial
graph. Tools are read-only and return JSON-serializable results.
"""

from __future__ import annotations
import heapq
import json as _json
import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import requests as _requests
from worlds.sws.geometry import ViewFrame, compute_view_frames
from worlds.sws.graph.model import (
    ObjectGraph,
    SpatialEdge,
)
from worlds.sws.graph import build_object_graph
from worlds.sws.graph.provenance import PRIOR_CONFIRMED, RUNTIME, build_confirmed_set, classify_node, iter_unified_nodes
from worlds.llm.http import pick_vllm_endpoint
from worlds.sws.scene import LabelMask
from worlds.sws.spatial import cardinal_direction as _cardinal_direction
from worlds.sws.spatial import oriented_frame, project_in_frame

# ---------------------------------------------------------------------------
# OpenAI function-calling format conversion
# ---------------------------------------------------------------------------


def _anthropic_to_openai(schema: dict) -> dict:
    """Convert Anthropic tool schema to OpenAI function-calling format."""
    return {
        "type": "function",
        "function": {
            "name": schema["name"],
            "description": schema["description"],
            "parameters": schema["input_schema"],
        },
    }


# ---------------------------------------------------------------------------
# Tool context
# ---------------------------------------------------------------------------

# Per-process graph cache — avoids redundant O(n²) graph builds for the same tile.
_GRAPH_CACHE: dict[str, ObjectGraph] = {}

# Per-process resolver-sidecar cache, keyed on ``tile_name``. The sidecar
# carries label percentages, top-K feature lists per label, a lowercased
# name lookup, and tokenised searchable text — everything we'd otherwise
# recompute per compile().
_RESOLVER_SIDECAR_CACHE: dict[str, dict | None] = {}


def _load_prebaked_resolver(tile_name: str) -> dict | None:
    """Load ``<city>_resolver.json`` from disk, cached per-process.

    ``tile_name`` looks like ``"citynav:birmingham"`` coming out of
    ``CompilerInput`` / the dashboard. The repo ships mosaic sidecars at
    ``tiles/citynav/<city>_resolver.json``; non-citynav tiles return None.
    """
    if tile_name in _RESOLVER_SIDECAR_CACHE:
        return _RESOLVER_SIDECAR_CACHE[tile_name]
    path = None
    if isinstance(tile_name, str) and tile_name.startswith("citynav:"):
        city = tile_name.split(":", 1)[1]
        from pathlib import Path as _Path

        repo_root = _Path(__file__).resolve().parents[4]
        candidate = repo_root / "tiles" / "citynav" / f"{city}_resolver.json"
        if candidate.exists():
            path = candidate
    doc: dict | None = None
    if path is not None:
        try:
            with open(path) as _f:
                doc = _json.load(_f)
        except (OSError, ValueError):
            doc = None
    _RESOLVER_SIDECAR_CACHE[tile_name] = doc
    return doc


_log = logging.getLogger(__name__)

_DEFAULT_VLLM_BASE_URL = "http://127.0.0.1:8001/v1"
_DEFAULT_LLM_MODEL = "qwen36-35b-a3b"


@dataclass
class ToolContext:
    """Shared state holding tile data that all tools query against.

    ``scene`` is the tile's labelled-mask raster; ``grid_shape`` is the
    ``(H, W)`` frame. The prior ObjectGraph is built once per tile
    (cached by ``tile_name``) and supplies the feature index the
    resolver searches against. Feature index construction iterates the
    graph's ``objects_by_class`` — no closed vocabulary is assumed.
    """

    scene: list[LabelMask]  # tile-scale labelled masks
    grid_shape: tuple[int, int]  # (H, W)
    features: dict = field(default_factory=dict)  # per-feature metadata
    # (name/tags/cells/cell_count/centroid/bbox/geo/orientation). Open-vocab:
    # any category key is allowed. Used by resolver tools and by the
    # executor's ``feature:<name>`` / ``features:ids=...`` source paths.
    tile_name: str | None = None  # stable key for cross-call caching
    enrichment: dict | None = None  # prebaked enrichment (zones/places/corridors)
    llm_base_url: str = field(
        default_factory=lambda: os.environ.get(
            "LLM_BASE_URL", _DEFAULT_VLLM_BASE_URL
        )
    )
    llm_model: str = field(
        default_factory=lambda: os.environ.get("LLM_MODEL", _DEFAULT_LLM_MODEL)
    )
    _feature_index: dict = field(default_factory=dict, repr=False)
    graph: ObjectGraph | None = field(default=None, repr=False)
    # The one world-state graph: prebake seed plus every in-flight detection.
    # Nodes carry ``provenance`` ("prebaked" / "detected"); the derived
    # PRIOR / PRIOR_CONFIRMED / RUNTIME state is computed via
    # ``world_state.graph.provenance`` against ``_prebake_confirmed`` below.
    _prebake_confirmed: set[str] = field(default_factory=set, repr=False)
    # Prebake ids that >= 1 detected node has matched (``matched_prebake_id``
    # inversion). Computed once in __post_init__; tools read it to tag each
    # result PRIOR vs PRIOR_CONFIRMED without rescanning the graph per call.
    robot_pose: object | None = None  # RobotPose; None when no pose available
    tile_origin_xy: tuple[float, float] = (0.0, 0.0)
    cell_size_m: float = 0.0  # required; caller passes the tile's true value
    view_frame_by_id: dict[str, ViewFrame] = field(default_factory=dict, repr=False)
    prebaked_resolver: dict | None = field(default=None, repr=False)
    satellite_view: object | None = None  # benchmark.citynav.satellite_view
    # SatelliteView; opaque so this module stays CityNav-agnostic. When
    # not None and SEARCH_SAM_DISABLE != "1", the union pre-segment in
    # ``parse_compile.compiler`` runs SAM 3.1 against this RGB.
    sam_concepts_hint: list[str] = field(default_factory=list)
    # Soft hint to the resolver — the union of all surviving reasoners'
    # ``sam_concepts`` lists. Surfaced via the system prompt so the LLM
    # knows which concepts the parser thought were worth running SAM
    # against on this turn.
    tool_result_cache: dict | None = field(default=None, repr=False)
    # Per-episode memo of (tile_name, tool_name, canonicalized_args_json)
    # -> already-serialised JSON return string for tools that read only
    # the prebake graph. ``None`` disables caching. Owned by the
    # ``WorldsCompiler`` and shared across all reasoners in a turn;
    # safe to mutate on the single compile worker thread.
    tool_cache_counters: dict | None = field(default=None, repr=False)
    # ``{"hits": int, "misses": int}`` shared with the compiler so the
    # per-turn aggregate covers every reasoner. ``None`` when caching
    # is off.
    _sam_turn_cache: dict[str, dict] = field(default_factory=dict, repr=False)
    # Per-turn dedup cache for ``_run_sam_for_concept`` calls in the
    # no-union fallback. Multiple reasoners asking for the same concept
    # share the result. Keyed by ``concept.lower()``; the compiler
    # shares this dict across reasoners (compiler.py:1700, 486-496) and
    # iterates it assuming string keys, so keep that contract.
    # Prebaked tile sidecar (``<city>_resolver.json``): label_pcts,
    # label_top_features, name_lookup, searchable_text. Loaded lazily by
    # ``tile_name`` in __post_init__ and cached per process.
    # Per-turn sidecar holding the body-frame projection of each prior-graph
    # node. Populated lazily in __post_init__ when ``robot_pose`` is set;
    # invalidated implicitly because a new ToolContext is built per compile()
    # call. Keeps the ``ObjectGraph`` itself frozen — annotations live here.

    def __post_init__(self) -> None:
        self._feature_index = _build_feature_index(self.features)
        if self.graph is not None:
            # Caller supplied a prior graph — use it as-is.
            pass
        elif self.tile_name and self.tile_name in _GRAPH_CACHE:
            self.graph = _GRAPH_CACHE[self.tile_name]
        else:
            self.graph = build_object_graph(self.features)
            if self.tile_name:
                _GRAPH_CACHE[self.tile_name] = self.graph
        if self.prebaked_resolver is None and self.tile_name:
            self.prebaked_resolver = _load_prebaked_resolver(self.tile_name)
        # Detected nodes already live in the one graph; fold them into the
        # feature index so text/id lookups, the executor's source
        # resolution, and search_features reach them alongside prebake
        # features.
        _augment_index_with_detected(self._feature_index, self.graph)
        # Invert ``matched_prebake_id`` once so every tool can tag a node
        # PRIOR vs PRIOR_CONFIRMED without rescanning the graph per call.
        self._prebake_confirmed = build_confirmed_set(self.graph)
        # Auto-populate view-frame annotations for every graph node.
        # Empty when no drone pose is available; recomputed each turn since a
        # fresh ToolContext is built per compile() call.
        if self.robot_pose is not None and self.graph is not None:
            self.view_frame_by_id = _build_view_frame_index(
                self.graph,
                robot_pose=self.robot_pose,
                tile_origin_xy=self.tile_origin_xy,
                cell_size_m=self.cell_size_m,
                grid_height=int(self.grid_shape[0]),
            )


def _build_view_frame_index(
    graph: ObjectGraph,
    *,
    robot_pose: object,
    tile_origin_xy: tuple[float, float],
    cell_size_m: float,
    grid_height: int,
) -> dict[str, ViewFrame]:
    """Project every node centroid into the drone's body frame."""
    fids = list(graph.nodes.keys())
    if not fids:
        return {}
    centroids = [graph.nodes[fid].centroid for fid in fids]
    drone_x = float(getattr(robot_pose, "x", 0.0))
    drone_y = float(getattr(robot_pose, "y", 0.0))
    yaw = float(getattr(robot_pose, "yaw_deg", 0.0))
    frames = compute_view_frames(
        centroids,
        drone_x_m=drone_x,
        drone_y_m=drone_y,
        yaw_deg=yaw,
        tile_origin_xy=tile_origin_xy,
        cell_size_m=cell_size_m,
        grid_height=grid_height,
    )
    return dict(zip(fids, frames))


# ---------------------------------------------------------------------------
# Feature indexing
# ---------------------------------------------------------------------------


def _build_feature_index(features: dict) -> dict[str, dict]:
    """Build a stable ID -> feature dict from the features mapping.

    Iterates the per-class lists the caller supplied — no closed
    vocabulary. Non-list entries (``bbox``, ``georef``, ``_tile_name``,
    ``nlcd_zones``) are skipped.

    Keying mirrors the graph builder's id scheme so
    ``ctx._feature_index.get(graph_node_id)`` always resolves:
      * CityRefer features (``feat["cityref_id"]`` set) → ``cityref_<cityref_id>``
        (e.g. ``cityref_birmingham_block_0_3``). The cityref_id is
        already block-namespaced in the city aggregate; per-block
        bakes use the bare integer.
      * OSM-derived features (no ``cityref_id``) → ``{category}_{i}``
        (legacy by-position fallback).

    Without this matching, the graph carries cityref-id keys but the
    feature index uses by-position keys; the whitelist + searchable-text
    paths can't reach cityref features at all and the reasoner sees only
    bare ``{id, category, name, cell_count}`` for them. Note that the
    CityRefer ``descriptions`` list is deliberately stripped from the
    bake and the runtime tool surface (see the denylist in
    ``_extract_searchable_text``);
    "rich catalogue text" here means OSM tags, names, object_type, etc.,
    not the per-object NL descriptions the benchmark instruction was
    drawn from.
    """
    index: dict[str, dict] = {}
    if not features:
        return index
    for category, items in features.items():
        if category in _NON_FEATURE_KEYS:
            continue
        if not isinstance(items, list):
            continue
        for i, feat in enumerate(items):
            if not isinstance(feat, dict):
                continue
            cityref_id = feat.get("cityref_id")
            if cityref_id:
                fid = f"cityref_{cityref_id}"
                feat.setdefault("source_tier", "cityref_prebake")
            else:
                fid = f"{category}_{i}"
                # Default OSM-derived features to the osm_prebake tier so
                # search_features results expose source provenance to the LLM.
                # SAM-derived feature dicts already carry source_tier from the
                # bake/upsert path; setdefault preserves it.
                feat.setdefault("source_tier", "osm_prebake")
            index[fid] = {"category": category, "feature": feat}
    return index


_NON_FEATURE_KEYS: frozenset[str] = frozenset(
    {"bbox", "georef", "_tile_name", "nlcd_zones"}
)


def _augment_index_with_detected(
    index: dict[str, dict], graph: ObjectGraph | None
) -> None:
    """Add runtime-detected graph nodes into the feature index in-place.

    Detected nodes live only in ``graph.nodes`` after ``upsert_detected`` —
    they never enter the OSM/CityRefer features dict. Without this, the
    executor's ``feature:NAME`` / ``features:ids=`` resolution and
    ``search_features`` text path cannot reach them. We inject a feature-shaped
    entry per detected node, with the centroid as a single cell so painters
    can mark its location, and the node's ``semantic_attributes`` flattened
    onto the entry so token search ("gray house") matches.

    Snapshots ``graph.nodes.items()`` to a list before iterating so a
    sibling concept thread inserting under the upsert lock does not
    invalidate the iterator with ``dictionary changed size during
    iteration``.
    """
    if graph is None:
        return
    # ``graph.nodes.copy()`` is one C-level call (no GIL releases between
    # element copies), so it produces an atomic snapshot even when a
    # sibling concept thread is inserting under the upsert lock.
    # ``list(graph.nodes.items())`` still iterates the live view via
    # Python-level steps and can hit ``dictionary changed size``.
    for fid, node in graph.nodes.copy().items():
        if getattr(node, "provenance", "prebaked") != "detected":
            continue
        if fid in index:
            continue
        # Surface the full sparse footprint when available so the painter
        # can paint a detected_N source as the actual SAM footprint, not
        # a single centroid cell. ``node.cells`` is the 2 m tile-grid
        # footprint (rasterised by the perception adapter); the painter
        # consumes 2 m cells directly.
        node_cells = getattr(node, "cells", None)
        if node_cells is not None and len(node_cells) > 0:
            cells = [[int(r), int(c)] for r, c in node_cells]
        else:
            cells = [[int(node.centroid[0]), int(node.centroid[1])]]
        tags = dict(node.tags) if node.tags else {}
        feat: dict[str, Any] = {
            "name": node.name,
            "tags": tags,
            "source_tier": tags.get("source_tier", "runtime_detection"),
            "matched_prebake_id": node.matched_prebake_id,
            "cells": cells,
            "centroid_row": int(node.centroid[0]),
            "centroid_col": int(node.centroid[1]),
            "cell_count": int(node.cell_count) or 1,
        }
        for key, counts in (node.semantic_attributes or {}).items():
            ranked = sorted(counts.items(), key=lambda kv: -kv[1])
            feat[key] = [v for v, _ in ranked]
        index[fid] = {"category": node.class_name, "feature": feat}


# ---------------------------------------------------------------------------
# Text matching
# ---------------------------------------------------------------------------


_SEARCHABLE_TEXT_DENYLIST: frozenset[str] = frozenset(
    {
        "cells",
        "cell",
        "centroid_row",
        "centroid_col",
        "centroid_lat",
        "centroid_lon",
        "lat",
        "lon",
        "cell_count",
        # ``descriptions`` is hard-walled out of the search-ranking blob.
        # CityRefer ships ~4-6 NL descriptions per object; the per-episode
        # operator instruction is one item of that list. Letting the
        # ranker match on descriptions turns search_features into a
        # label-matched GT oracle — the agent's query is its instruction
        # verbatim, the ranker would return the cityref whose
        # descriptions contain that instruction at rank 0. The bake
        # (worlds/bench/bake_citynav_features.py:145) strips
        # ``descriptions`` from the runtime features dict so today this
        # denylist entry is defence-in-depth, not the load-bearing wall.
        # Keep both barriers; one upstream regression should not be
        # enough to silently leak ground-truth labels into search
        # ranking. See "Ground-truth
        # labels stay out of the agent loop") for the full rule.
        "descriptions",
    }
)


def _extract_searchable_text(feat: dict) -> str:
    """Concatenate string-valued fields into a searchable blob.

    Walks top-level strings, lists of strings, and dict-of-strings (so
    nested ``tags={"object_type": "Building"}`` and any future
    string-keyed metadata become searchable). Also recurses one level
    into list-of-dicts. Keys in ``_SEARCHABLE_TEXT_DENYLIST`` are
    skipped; ``descriptions`` is on the denylist because matching the
    operator instruction against the catalogue's full description list
    is a ground-truth leak. See the denylist comment for details.
    """
    parts: list[str] = []
    for key, val in feat.items():
        if key in _SEARCHABLE_TEXT_DENYLIST:
            continue
        if isinstance(val, str):
            parts.append(val.lower())
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    parts.append(item.lower())
                elif isinstance(item, dict):
                    for v in item.values():
                        if isinstance(v, str):
                            parts.append(v.lower())
        elif isinstance(val, dict):
            for v in val.values():
                if isinstance(v, str):
                    parts.append(v.lower())
    return " ".join(parts)


def _matches(query: str, text: str) -> bool:
    """Check if all query tokens appear in the searchable text."""
    tokens = query.lower().split()
    return all(tok in text for tok in tokens)


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------------------
# Search-result ranking (field-weighted token coverage + IDF)
# ---------------------------------------------------------------------------

# Per-tile IDF over the feature catalogue. Computed lazily on first use,
# cached by ``tile_name``. Used by _score_candidate to weight matches on
# rare query tokens more heavily than common ones.
_TILE_IDF_CACHE: dict[str, dict[str, float]] = {}


def _tile_idf(ctx: "ToolContext") -> dict[str, float]:
    """Return {token -> idf} over every feature's searchable text for this tile.

    idf(t) = log((N + 1) / (df(t) + 1)) + 1. A token that appears in one
    feature on a tile of N=500 gets idf ~ log(501/2)+1 ≈ 6.5; a generic
    token that appears in 300 of them gets idf ~ log(501/301)+1 ≈ 1.5.
    """
    key = ctx.tile_name or f"id:{id(ctx)}"
    cached = _TILE_IDF_CACHE.get(key)
    if cached is not None:
        return cached
    df: dict[str, int] = {}
    n_docs = 0
    for info in ctx._feature_index.values():
        if not isinstance(info, dict):
            continue
        feat = info.get("feature")
        if not isinstance(feat, dict):
            continue
        n_docs += 1
        for tok in set(_tokenize(_extract_searchable_text(feat))):
            df[tok] = df.get(tok, 0) + 1
    if n_docs == 0:
        _TILE_IDF_CACHE[key] = {}
        return _TILE_IDF_CACHE[key]
    idf = {tok: math.log((n_docs + 1) / (v + 1)) + 1.0 for tok, v in df.items()}
    _TILE_IDF_CACHE[key] = idf
    return idf


# Relative weights. Exact-name match dominates; then phrase/prefix; then
# IDF-weighted token coverage in the name; then token coverage across the
# rest of the searchable text (tags, description, aliases). cell_count
# contributes only a small log-scaled tiebreaker so large unnamed features
# never drown a small named one.
_W_EXACT = 10.0
_W_PHRASE = 5.0
_W_PREFIX = 3.0
_W_NAME_TOK = 4.0
_W_TEXT_TOK = 1.5
_W_CELL = 0.05


def _score_candidate(
    q_tokens: list[str],
    q_norm: str,
    cand: dict,
    feat: dict | None,
    idf: dict[str, float],
) -> float:
    if not q_tokens:
        return 0.0

    name = str(cand.get("name") or "").lower()
    name_tokens = set(_tokenize(name))

    if feat is not None:
        full_text = _extract_searchable_text(feat)
    else:
        full_text = name
    full_tokens = set(_tokenize(full_text))
    rest_tokens = full_tokens - name_tokens

    q_idf_sum = sum(idf.get(tok, 1.0) for tok in q_tokens) or 1.0

    score = 0.0
    if name and name == q_norm:
        score += _W_EXACT
    elif q_norm and q_norm in name:
        score += _W_PHRASE
    elif q_norm and name.startswith(q_norm):
        score += _W_PREFIX

    matched_name_idf = sum(idf.get(tok, 1.0) for tok in q_tokens if tok in name_tokens)
    score += _W_NAME_TOK * (matched_name_idf / q_idf_sum)

    matched_rest_idf = sum(idf.get(tok, 1.0) for tok in q_tokens if tok in rest_tokens)
    score += _W_TEXT_TOK * (matched_rest_idf / q_idf_sum)

    cc = int(cand.get("cell_count") or 0)
    score += _W_CELL * math.log1p(cc)

    return score


# ---------------------------------------------------------------------------
# Fuzzy matching (for fallback resolution when _feature_id is missing)
# ---------------------------------------------------------------------------

_STREET_ABBREVS: dict[str, str] = {
    "st": "street",
    "ave": "avenue",
    "blvd": "boulevard",
    "rd": "road",
    "dr": "drive",
    "ln": "lane",
    "ct": "court",
    "pl": "place",
    "cir": "circle",
    "hwy": "highway",
    "pkwy": "parkway",
}

_GENERAL_ABBREVS: dict[str, str] = {
    "hlth": "health",
    "ctr": "center",
    "cntr": "center",
    "cntrl": "central",
    "hosp": "hospital",
    "med": "medical",
    "comm": "community",
    "pharm": "pharmacy",
    "univ": "university",
    "elem": "elementary",
    "lib": "library",
    "govt": "government",
    "dept": "department",
    "stn": "station",
    "sta": "station",
    "apt": "apartment",
    "bldg": "building",
    "pk": "park",
    "mt": "mount",
    "mtn": "mountain",
    "intl": "international",
    "natl": "national",
    "urbn": "urban",
    "gdn": "garden",
    "gdns": "gardens",
    "mem": "memorial",
    "acad": "academy",
    "sch": "school",
}

_FUZZY_ABBREVS: dict[str, str] = {**_GENERAL_ABBREVS, **_STREET_ABBREVS}

_OSM_SYNONYMS: dict[str, list[str]] = {
    "bookstore": ["books", "bookshop"],
    "drugstore": ["pharmacy", "chemist"],
    "gas station": ["fuel"],
    "movie theater": ["cinema"],
    "movie theatre": ["cinema"],
    "grocery store": ["supermarket", "grocery"],
    "grocery": ["supermarket"],
    "residential area": ["residential"],
    "commercial area": ["commercial"],
    "industrial area": ["industrial"],
    "parking lot": ["parking", "surface"],
    "trail": ["footway", "path", "track", "cycleway"],
    "lake": ["water", "reservoir"],
    "river": ["waterway", "stream"],
    "creek": ["stream", "waterway"],
}


def _fuzzy_normalize(text: str) -> str:
    """Lowercase, strip punctuation, expand abbreviations."""
    text = text.lower()
    text = re.sub(r"[_\-/]", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(_FUZZY_ABBREVS.get(t, t) for t in text.split())


def _singularize(word: str) -> str:
    """Simple English plural suffix stripping."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "ses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 2:
        return word[:-1]
    return word


def _fuzzy_expand_tokens(text: str) -> set[str]:
    """Token set after normalization + singularization."""
    tokens = set(_fuzzy_normalize(text).split())
    return tokens | {_singularize(t) for t in tokens} - tokens | tokens


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein edit distance."""
    if len(a) < len(b):
        return _edit_distance(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


def _fuzzy_prepare_query(query: str) -> tuple:
    """Pre-normalise a query once for re-use across many candidate scorings.

    Returns ``(q_norm, qt, qt_long, syn_targets)``:
      - ``q_norm``: normalised query string
      - ``qt``: expanded token set (with singularised variants)
      - ``qt_long``: tokens with len>=3 used for the edit-distance phase
      - ``syn_targets``: pre-resolved OSM synonym values to test on the
        candidate raw lowercase string, paired with the originating ``uq``
    """
    q_norm = _fuzzy_normalize(query)
    qt = _fuzzy_expand_tokens(query)
    qt_long = {t for t in qt if len(t) >= 3}
    syn_targets: list[tuple[str, tuple[str, ...]]] = []
    for uq in qt:
        for sk, svs in _OSM_SYNONYMS.items():
            if uq in set(sk.lower().split()):
                syn_targets.append((uq, tuple(svs)))
                break
    return q_norm, qt, qt_long, syn_targets


def _fuzzy_match_score_pre(q_data: tuple, candidate: str) -> float:
    """Score helper that takes pre-normalised query data.

    Equivalent to ``_fuzzy_match_score(query, candidate)`` but skips the
    repeat work of re-normalising the query each call. Hot path inside
    ``_fuzzy_search_features`` where we call this twice per feature
    against ~10k features.
    """
    q_norm, qt, qt_long, syn_targets = q_data
    c = _fuzzy_normalize(candidate)
    if not q_norm or not c:
        return 0.0
    if q_norm == c:
        return 1.0
    if q_norm in c or c in q_norm:
        shorter, longer = min(len(q_norm), len(c)), max(len(q_norm), len(c))
        short, long_ = (q_norm, c) if len(q_norm) <= len(c) else (c, q_norm)
        if re.search(r"\b" + re.escape(short) + r"\b", long_):
            return 0.7 + 0.3 * (shorter / longer) if longer else 0.0
        return 0.4 + 0.2 * (shorter / longer) if longer else 0.0
    if not qt:
        return 0.0
    ct = set(c.split())
    ct |= {_singularize(t) for t in ct}
    if not ct:
        return 0.0
    overlap = len(qt & ct)
    unmatched_long = qt_long - ct
    edit_matches, edit_sum = 0, 0.0
    if unmatched_long:
        ct_long = [uc for uc in ct if len(uc) >= 3]
        if ct_long:
            for uq in unmatched_long:
                best = max(
                    1.0 - _edit_distance(uq, uc) / max(len(uq), len(uc))
                    for uc in ct_long
                )
                if best >= 0.7:
                    edit_matches += 1
                    edit_sum += best
    syn_matches = 0
    if syn_targets:
        c_lower = candidate.lower()
        unmatched_all = qt - ct
        for uq, svs in syn_targets:
            if uq in unmatched_all and any(sv in c_lower for sv in svs):
                syn_matches += 1
    total = overlap + edit_matches + syn_matches
    if total == 0:
        return 0.0
    ratio = total / len(qt)
    quality = (edit_sum / edit_matches) if edit_matches else 1.0
    return ratio * (0.4 + 0.6 * quality)


def _fuzzy_match_score(query: str, candidate: str) -> float:
    """Score how well a query matches a candidate string [0, 1]."""
    return _fuzzy_match_score_pre(_fuzzy_prepare_query(query), candidate)


_FUZZY_THRESHOLD = 0.45
_FUZZY_MAX = 5


def _trigrams(text: str) -> set[str]:
    """3-grams over a normalised string. Empty for inputs shorter than 3 chars."""
    if len(text) < 3:
        return set()
    return {text[i : i + 3] for i in range(len(text) - 2)}


@dataclass
class _FuzzyTileCache:
    """Per-tile cache of normalised feature data + trigram inverted index.

    Built lazily on the first fuzzy fallback for a given ``tile_name`` and
    reused across turns and episodes. Memory cost is ~9k features ×
    (4 short strings + 2 token sets + ~40 trigrams) per tile — negligible.

    The trigram index lets us prune the candidate set from O(N_features)
    to features that share at least one 3-gram with the (possibly
    synonym-expanded) query, before the per-candidate scoring loop runs.
    """

    fids: list[str]
    cats: list[str]
    name_norm: list[str]
    name_tokens: list[set[str]]
    name_lower: list[str]
    text_norm: list[str]
    text_tokens: list[set[str]]
    text_lower: list[str]
    cell_counts: list[int]
    has_name: list[bool]
    feats: list[dict]
    tri_to_idx: dict[str, list[int]]


_FUZZY_TILE_CACHE: dict[str, _FuzzyTileCache] = {}


def _build_fuzzy_tile_cache(tile_name: str, features: dict) -> _FuzzyTileCache:
    fids: list[str] = []
    cats: list[str] = []
    name_norm: list[str] = []
    name_tokens: list[set[str]] = []
    name_lower: list[str] = []
    text_norm: list[str] = []
    text_tokens: list[set[str]] = []
    text_lower: list[str] = []
    cell_counts: list[int] = []
    has_name: list[bool] = []
    feats: list[dict] = []
    tri_to_idx: dict[str, list[int]] = {}

    for cat, items in features.items():
        if cat in _NON_FEATURE_KEYS or not isinstance(items, list):
            continue
        for i, feat in enumerate(items):
            if not isinstance(feat, dict):
                continue
            name = feat.get("name") or ""
            searchable = _extract_searchable_text(feat)
            n_norm = _fuzzy_normalize(name) if name else ""
            t_norm = _fuzzy_normalize(searchable) if searchable else ""
            n_toks = _fuzzy_expand_tokens(name) if name else set()
            t_toks = _fuzzy_expand_tokens(searchable) if searchable else set()

            idx = len(fids)
            fids.append(f"{cat}_{i}")
            cats.append(cat)
            name_norm.append(n_norm)
            name_tokens.append(n_toks)
            name_lower.append(name.lower())
            text_norm.append(t_norm)
            text_tokens.append(t_toks)
            text_lower.append(
                searchable
            )  # already lowercase from _extract_searchable_text
            cell_counts.append(len(feat["cells"]) if "cells" in feat else 0)
            has_name.append(bool(name))
            feats.append(feat)

            for tri in _trigrams(n_norm):
                tri_to_idx.setdefault(tri, []).append(idx)
            for tri in _trigrams(t_norm):
                bucket = tri_to_idx.setdefault(tri, [])
                if not bucket or bucket[-1] != idx:
                    bucket.append(idx)
    return _FuzzyTileCache(
        fids=fids,
        cats=cats,
        name_norm=name_norm,
        name_tokens=name_tokens,
        name_lower=name_lower,
        text_norm=text_norm,
        text_tokens=text_tokens,
        text_lower=text_lower,
        cell_counts=cell_counts,
        has_name=has_name,
        feats=feats,
        tri_to_idx=tri_to_idx,
    )


def _get_fuzzy_tile_cache(
    tile_name: str | None, features: dict
) -> _FuzzyTileCache | None:
    if not tile_name or not features:
        return None
    cached = _FUZZY_TILE_CACHE.get(tile_name)
    if cached is not None:
        return cached
    built = _build_fuzzy_tile_cache(tile_name, features)
    _FUZZY_TILE_CACHE[tile_name] = built
    return built


def _fuzzy_score_cached(
    q_data: tuple,
    cand_norm: str,
    cand_tokens: set[str],
    cand_lower: str,
) -> float:
    """Score a single candidate using fully pre-normalised query + candidate.

    Mirrors ``_fuzzy_match_score_pre`` exactly but skips the candidate-side
    ``_fuzzy_normalize`` and token-set construction since both come from
    the per-tile cache.
    """
    q_norm, qt, qt_long, syn_targets = q_data
    if not q_norm or not cand_norm:
        return 0.0
    if q_norm == cand_norm:
        return 1.0
    if q_norm in cand_norm or cand_norm in q_norm:
        shorter, longer = (
            min(len(q_norm), len(cand_norm)),
            max(len(q_norm), len(cand_norm)),
        )
        short, long_ = (
            (q_norm, cand_norm)
            if len(q_norm) <= len(cand_norm)
            else (cand_norm, q_norm)
        )
        if re.search(r"\b" + re.escape(short) + r"\b", long_):
            return 0.7 + 0.3 * (shorter / longer) if longer else 0.0
        return 0.4 + 0.2 * (shorter / longer) if longer else 0.0
    if not qt or not cand_tokens:
        return 0.0
    overlap = len(qt & cand_tokens)
    unmatched_long = qt_long - cand_tokens
    edit_matches, edit_sum = 0, 0.0
    if unmatched_long:
        ct_long = [uc for uc in cand_tokens if len(uc) >= 3]
        if ct_long:
            for uq in unmatched_long:
                best = max(
                    1.0 - _edit_distance(uq, uc) / max(len(uq), len(uc))
                    for uc in ct_long
                )
                if best >= 0.7:
                    edit_matches += 1
                    edit_sum += best
    syn_matches = 0
    if syn_targets:
        unmatched_all = qt - cand_tokens
        for uq, svs in syn_targets:
            if uq in unmatched_all and any(sv in cand_lower for sv in svs):
                syn_matches += 1
    total = overlap + edit_matches + syn_matches
    if total == 0:
        return 0.0
    ratio = total / len(qt)
    quality = (edit_sum / edit_matches) if edit_matches else 1.0
    return ratio * (0.4 + 0.6 * quality)


def _fuzzy_search_features(
    ctx: "ToolContext", query: str, category: str | None = None
) -> list[dict[str, Any]]:
    """Fuzzy search tile features by name/tags. Returns scored matches.

    Uses a per-tile cache (``_FuzzyTileCache``) of pre-normalised feature
    strings + a trigram inverted index. The trigram index restricts the
    scoring loop to features sharing at least one 3-gram with the query
    (or any of the query's OSM synonym values), turning an O(N) scan
    into O(small candidate set) for typical queries. Queries shorter
    than 3 chars after normalisation fall back to the full scan.
    """
    if not query or not query.strip():
        return []

    cache = _get_fuzzy_tile_cache(ctx.tile_name, ctx.features)

    q_lower = query.lower()
    syn_values = _OSM_SYNONYMS.get(q_lower)
    q_data = _fuzzy_prepare_query(query)
    q_norm = q_data[0]

    if cache is None:
        return _fuzzy_search_features_uncached(ctx, query, category, q_data, syn_values)

    q_tris = set(_trigrams(q_norm))
    if syn_values:
        for sv in syn_values:
            q_tris |= _trigrams(sv.lower())

    if q_tris:
        candidate_idxs: set[int] = set()
        for tri in q_tris:
            idxs = cache.tri_to_idx.get(tri)
            if idxs:
                candidate_idxs.update(idxs)
        idx_iter: list[int] = list(candidate_idxs)
    else:
        idx_iter = list(range(len(cache.fids)))

    cat_filter = category if category else None

    candidates: list[dict[str, Any]] = []
    for idx in idx_iter:
        if cat_filter is not None and cache.cats[idx] != cat_filter:
            continue
        n_norm = cache.name_norm[idx]
        name_score = (
            _fuzzy_score_cached(
                q_data, n_norm, cache.name_tokens[idx], cache.name_lower[idx]
            )
            if n_norm
            else 0.0
        )
        text_score = _fuzzy_score_cached(
            q_data,
            cache.text_norm[idx],
            cache.text_tokens[idx],
            cache.text_lower[idx],
        )
        syn_score = (
            0.6
            if syn_values and any(sv in cache.text_lower[idx] for sv in syn_values)
            else 0.0
        )
        best = max(name_score, text_score, syn_score)
        if best < _FUZZY_THRESHOLD:
            continue
        feat = cache.feats[idx]
        entry: dict[str, Any] = {
            "id": cache.fids[idx],
            "category": cache.cats[idx],
            "score": best,
        }
        for k in _SEARCH_FEATURES_PASTE_WHITELIST:
            if k in feat and k not in entry:
                entry[k] = feat[k]
        if cache.cell_counts[idx]:
            entry["cell_count"] = cache.cell_counts[idx]
        candidates.append(entry)

    _score_detected_into(ctx, q_data, syn_values, cat_filter, candidates)

    return heapq.nlargest(
        _FUZZY_MAX,
        candidates,
        key=lambda c: (c["score"], 1 if c.get("name") else 0, c.get("cell_count", 0)),
    )


def _score_detected_into(
    ctx: "ToolContext",
    q_data: tuple,
    syn_values: tuple | None,
    cat_filter: str | None,
    candidates: list[dict[str, Any]],
) -> None:
    """Linear-scan SAM-detected runtime nodes and append fuzzy matches.

    Detected nodes carry no static prebake feature dict, so the
    trigram-cached path can't reach them. Counts are small (low hundreds
    in typical episodes), so a full scan with ``_fuzzy_match_score_pre``
    per node is cheap enough to run on every fuzzy fallback. No caching:
    the detected set mutates each turn as ingest folds in new SAM
    observations.
    """
    rg = ctx.graph
    if rg is None or not rg.nodes:
        return
    for fid, node in rg.nodes.copy().items():
        if getattr(node, "provenance", "prebaked") != "detected":
            continue
        cls = getattr(node, "class_name", None) or ""
        if cat_filter is not None and cls != cat_filter:
            continue
        name = getattr(node, "name", None) or ""
        # Build a searchable string from semantic_attributes so the fuzzy
        # ranker can match colour/shape/material descriptors the LLM emits.
        sem = getattr(node, "semantic_attributes", None) or {}
        sem_parts: list[str] = []
        for vals in sem.values():
            if isinstance(vals, dict):
                sem_parts.extend(str(v).lower() for v in vals.keys())
            elif isinstance(vals, (list, tuple)):
                sem_parts.extend(str(v).lower() for v in vals)
        searchable = " ".join([cls.lower(), *sem_parts]).strip()
        name_score = _fuzzy_match_score_pre(q_data, name) if name else 0.0
        text_score = _fuzzy_match_score_pre(q_data, searchable) if searchable else 0.0
        syn_score = (
            0.6 if syn_values and any(sv in searchable for sv in syn_values) else 0.0
        )
        best = max(name_score, text_score, syn_score)
        if best < _FUZZY_THRESHOLD:
            continue
        entry: dict[str, Any] = {
            "id": fid,
            "category": cls,
            "score": best,
        }
        if name:
            entry["name"] = name
        cc = int(getattr(node, "cell_count", 0) or 0)
        if cc:
            entry["cell_count"] = cc
        candidates.append(entry)


def _fuzzy_search_features_uncached(
    ctx: "ToolContext",
    query: str,
    category: str | None,
    q_data: tuple,
    syn_values: tuple | None,
) -> list[dict[str, Any]]:
    """Fallback path when no ``tile_name`` is available to key the cache."""
    if category:
        categories: tuple[str, ...] = (category,)
    else:
        categories = tuple(
            k
            for k, v in ctx.features.items()
            if k not in _NON_FEATURE_KEYS and isinstance(v, list)
        )
    candidates: list[dict[str, Any]] = []
    for cat in categories:
        for i, feat in enumerate(ctx.features.get(cat, [])):
            if not isinstance(feat, dict):
                continue
            name = feat.get("name") or ""
            name_score = _fuzzy_match_score_pre(q_data, name) if name else 0.0
            searchable = _extract_searchable_text(feat)
            text_score = _fuzzy_match_score_pre(q_data, searchable)
            syn_score = (
                0.6
                if syn_values and any(sv in searchable for sv in syn_values)
                else 0.0
            )
            best = max(name_score, text_score, syn_score)
            if best < _FUZZY_THRESHOLD:
                continue
            entry: dict[str, Any] = {"id": f"{cat}_{i}", "category": cat, "score": best}
            for k in _SEARCH_FEATURES_PASTE_WHITELIST:
                if k in feat and k not in entry:
                    entry[k] = feat[k]
            if "cells" in feat:
                entry["cell_count"] = len(feat["cells"])
            candidates.append(entry)
    return heapq.nlargest(
        _FUZZY_MAX,
        candidates,
        key=lambda c: (c["score"], 1 if c.get("name") else 0, c.get("cell_count", 0)),
    )


# ---------------------------------------------------------------------------
# LLM reranker for search results
# ---------------------------------------------------------------------------


def _rerank_search_results(
    query: str,
    results: list[dict[str, Any]],
    base_url: str,
    model: str,
) -> list[dict[str, Any]]:
    """Use an LLM to reorder search results by relevance to the query.

    Sends a compact representation (id, category, name, cell_count) to the
    same model that drives the main agent. Returns results reordered by the
    LLM's relevance judgment. Falls back to original order on any error.
    """
    if len(results) <= 1:
        return results

    base_url = pick_vllm_endpoint(base_url)
    items = [
        {
            "id": r["id"],
            "category": r["category"],
            "name": r.get("name"),
            "cell_count": r.get("cell_count"),
        }
        for r in results
    ]

    prompt = (
        f'Query: "{query}"\n'
        f"Results:\n{_json.dumps(items)}\n\n"
        "Return a JSON array of the result IDs ordered by relevance "
        "to the query, most relevant first."
    )

    try:
        resp = _requests.post(
            f"{base_url}/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
            },
            timeout=30,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        # Strip markdown code fences if present
        content = content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```\w*\n?", "", content)
            content = re.sub(r"\n?```$", "", content)
        ordered_ids = _json.loads(content)
    except Exception:
        _log.debug("Reranker failed for query %r, keeping original order", query)
        return results

    id_to_result = {r["id"]: r for r in results}
    reranked = [id_to_result[i] for i in ordered_ids if i in id_to_result]
    seen = set(ordered_ids)
    reranked += [r for r in results if r["id"] not in seen]
    return reranked


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

_MAX_RESULTS = 20


def search_features(
    ctx: ToolContext,
    query: str | None = None,
    category: str | None = None,
    orientation_min: float | None = None,
    orientation_max: float | None = None,
    min_orientation_confidence: float | None = None,
    min_cell_count: int | None = None,
    max_cell_count: int | None = None,
    anchor_feature_id: str | list[str] | None = None,
    relation: str | None = None,
    direction: str | None = None,
    radius_m: float | None = None,
    provenance_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Composable feature search — all filters optional, AND composition.

    Results span the one world-state surface (map prior + in-flight
    detections); every row carries ``provenance_state``
    (``prior`` / ``prior_confirmed`` / ``runtime``).
    ``provenance_filter`` restricts to one of those states.

    ``anchor_feature_id`` accepts a single id or a list of ids. With a list,
    the spatial filter ANDs across every anchor: candidates must satisfy
    ``relation`` / ``direction`` / ``radius_m`` against EVERY anchor.
    """
    # Ablation A3: when SEARCH_DISABLE_WORLD_STATE is set, both
    # catalogue-exposing tools early-return empty so the Stage-2 reasoner has
    # no named-feature grounding signal. The Stage-2 broken-filter then
    # drops the reasoner (no resolvable referent_fid) and synthesize_tour
    # returns []; the runtime carries no tour and the episode lands on the
    # graceful-degradation path (`fallback_mode=empty_after_synthesis`).
    if os.environ.get("SEARCH_DISABLE_WORLD_STATE", "").strip() in ("1", "true", "True"):
        return []
    has_filter = any(
        v is not None
        for v in [
            query,
            category,
            orientation_min,
            orientation_max,
            min_orientation_confidence,
            min_cell_count,
            max_cell_count,
            anchor_feature_id,
            relation,
            direction,
            radius_m,
            provenance_filter,
        ]
    )
    if not has_filter:
        return [{"error": "Provide at least one filter parameter."}]

    anchors = _normalize_anchor_ids(ctx, anchor_feature_id)

    # Phase 1: candidate generation
    if anchors and relation:
        candidates = _spatial_candidates_multi(ctx, anchors, relation, direction)
    elif anchors and radius_m is not None:
        candidates = _proximity_candidates_multi(ctx, anchors, radius_m)
    elif anchors and direction:
        candidates = _direction_candidates_multi(ctx, anchors, direction)
    elif anchors:
        # Anchor(s) without relation/radius/direction — default to within 200m
        candidates = _proximity_candidates_multi(ctx, anchors, 200.0)
    else:
        candidates = _all_candidates(ctx, category, provenance_filter)

    # Phase 2: filter pipeline (AND composition)
    resolved_categories: tuple[str, ...] | None = (
        _resolve_category_label(ctx, category) if category else None
    )
    results: list[dict[str, Any]] = []
    for cand in candidates:
        node = ctx.graph.nodes.get(cand["id"]) if ctx.graph else None

        # Category filter — open-vocab: the user's requested label may
        # differ from the tile's actual class name (plural/singular/case/
        # partial). Match against the resolved tuple, not by raw equality.
        if category:
            if not resolved_categories:
                continue
            if cand.get("category") not in resolved_categories:
                continue

        # Text filter
        if query:
            feat_info = ctx._feature_index.get(cand["id"])
            if feat_info:
                searchable = _extract_searchable_text(feat_info["feature"])
                if not _matches(query, searchable):
                    continue
            else:
                continue

        # Orientation filter
        if not _orientation_matches(
            node.orientation if node else None,
            node.orientation_confidence if node else 0.0,
            orientation_min,
            orientation_max,
            min_orientation_confidence,
        ):
            continue

        # Size filter
        cc = cand.get("cell_count") or (node.cell_count if node else 0)
        if min_cell_count is not None and cc < min_cell_count:
            continue
        if max_cell_count is not None and cc > max_cell_count:
            continue

        results.append(cand)

    # Rank by field-weighted token coverage with IDF — see _score_candidate.
    # The deterministic ranker surfaces the right feature at the top even
    # when a smaller named match competes with a large unrelated feature
    # sharing a common token. cell_count is a small tiebreaker only.
    # Within a relevance bucket (rounded to 0.01), prebake features
    # (``cityref_*``, ``building_*``, ``road_*`` — ``source_tier``
    # ending in ``_prebake``) rank ABOVE runtime SAM detections. The
    # bucketing is small enough that a genuine higher-relevance SAM hit
    # still wins; this only resolves indistinguishable ties in favor
    # of the geometric ground truth.
    if query:
        q_norm = " ".join(str(query).lower().split())
        q_tokens = _tokenize(q_norm)
        idf = _tile_idf(ctx)

        def _rank(cand: dict) -> float:
            fid = cand.get("id")
            info = ctx._feature_index.get(fid) if fid else None
            feat = info.get("feature") if isinstance(info, dict) else None
            return _score_candidate(q_tokens, q_norm, cand, feat, idf)

        def _is_prebake(cand: dict) -> int:
            tier = str(cand.get("source_tier") or "").lower()
            return 1 if tier.endswith("_prebake") else 0

        def _sort_key(cand: dict) -> tuple[float, int, float]:
            s = _rank(cand)
            return (round(s, 2), _is_prebake(cand), s)

        results.sort(key=_sort_key, reverse=True)

    results = results[:_MAX_RESULTS]

    # Phase 3: fuzzy fallback for text queries with no spatial anchor
    if not results and query and not anchors:
        fuzzy = _fuzzy_search_features(ctx, query, category)
        # Re-apply non-text filters on fuzzy results
        for cand in fuzzy:
            node = ctx.graph.nodes.get(cand["id"]) if ctx.graph else None
            if not _orientation_matches(
                node.orientation if node else None,
                node.orientation_confidence if node else 0.0,
                orientation_min,
                orientation_max,
                min_orientation_confidence,
            ):
                continue
            cc = cand.get("cell_count") or (node.cell_count if node else 0)
            if min_cell_count is not None and cc < min_cell_count:
                continue
            if max_cell_count is not None and cc > max_cell_count:
                continue
            results.append(cand)
        results = results[:_MAX_RESULTS]

    # Optional LLM reranker refines the deterministic ordering for
    # ambiguous text queries. Off by default — the field-weighted + IDF
    # ranker above is the primary signal. Set RESOLVER_LLM_RERANK=1 to
    # opt in when debugging disambiguation.
    if query and len(results) > 1 and os.environ.get("RESOLVER_LLM_RERANK") == "1":
        results = _rerank_search_results(
            query, results, ctx.llm_base_url, ctx.llm_model
        )

    # Provenance post-pass (covers the spatial / proximity / direction
    # paths that build candidates outside _all_candidates): drop folded
    # detected twins so a confirmed object appears once under its
    # canonical prebake id, tag every surviving row, then apply the
    # optional provenance filter.
    graph = ctx.graph
    confirmed = ctx._prebake_confirmed
    want_state = (provenance_filter or "").strip().lower() or None
    tagged: list[dict[str, Any]] = []
    for cand in results:
        if "error" in cand:
            tagged.append(cand)
            continue
        node = graph.nodes.get(cand.get("id")) if graph else None
        if node is None:
            tagged.append(cand)
            continue
        if getattr(node, "provenance", "prebaked") == "detected":
            pid = getattr(node, "matched_prebake_id", None)
            if pid and graph and pid in graph.nodes:
                continue  # folded twin — the prebake row is canonical
        state = cand.get("provenance_state") or classify_node(node, confirmed)
        if want_state is not None and state != want_state:
            continue
        cand["provenance_state"] = state
        tagged.append(cand)
    return tagged


def _normalize_category_label(raw: str) -> str:
    """Lowercase + strip a trailing plural ``s``/``es``/``ies``.

    Used to match user-supplied category labels against the tile's actual
    class names in a tolerant way, so ``search_features(category='buildings')``
    matches a graph whose class is ``building``.
    """
    s = str(raw or "").strip().lower()
    if not s:
        return s
    if s.endswith("ies") and len(s) > 3:
        return s[:-3] + "y"
    if s.endswith("es") and len(s) > 2:
        return s[:-2]
    if s.endswith("s") and len(s) > 1:
        return s[:-1]
    return s


def _resolve_category_label(ctx: ToolContext, requested: str) -> tuple[str, ...]:
    """Match a user-supplied category label to the tile's actual classes.

    Order:
      1. Exact case-sensitive match against graph class names.
      2. Case-insensitive exact match.
      3. Singular/plural normalized match (see ``_normalize_category_label``).
      4. Substring match (either direction) on normalized names.
    Returns the tuple of class names on the tile that resolved. Empty when
    nothing matches; callers return empty results in that case.

    Resolves class names against the one world-state graph
    (``ctx.graph``), spanning prior and detected nodes alike.

    Open-vocab by construction: we never hardcode a list of valid labels.
    """
    classes_present = (
        {node.class_name for node in ctx.graph.nodes.values()} if ctx.graph else set()
    )
    if not classes_present:
        return ()
    req = str(requested or "").strip()
    if not req:
        return ()

    matched: list[str] = []
    if req in classes_present:
        matched.append(req)
    else:
        lower_map: dict[str, str] = {}
        for cls in classes_present:
            lower_map.setdefault(cls.lower(), cls)
        if req.lower() in lower_map:
            matched.append(lower_map[req.lower()])
        else:
            norm_req = _normalize_category_label(req)
            for cls_lower, cls in lower_map.items():
                if _normalize_category_label(cls_lower) == norm_req:
                    matched.append(cls)
                    break
            if not matched:
                # Substring fallback — pick every class that either
                # contains or is contained in the requested label
                # (normalized). Lets "road" match "roadway" / "roads";
                # lets "residential_building" match "building".
                for cls_lower, cls in lower_map.items():
                    cls_norm = _normalize_category_label(cls_lower)
                    if norm_req in cls_norm or cls_norm in norm_req:
                        matched.append(cls)

    return tuple(dict.fromkeys(matched))  # dedupe, preserve order


def _all_candidates(
    ctx: ToolContext,
    category: str | None = None,
    provenance_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Generate candidates over the one world-state surface.

    Iterates :func:`iter_unified_nodes`: every node is tagged
    ``provenance_state`` (``prior`` / ``prior_confirmed`` / ``runtime``).
    Detections matched onto a prebake footprint are folded into that
    prebake row (the row carries the precise geometry and the folded
    detection's evidence); unmatched detections surface as standalone
    ``runtime`` rows. ``provenance_filter`` (one of the three states)
    restricts the set.
    """
    if not ctx.graph:
        return []
    candidates: list[dict[str, Any]] = []
    categories: tuple[str, ...] | None
    if category:
        categories = _resolve_category_label(ctx, category)
        if not categories:
            # Requested a category that doesn't exist on the tile — return
            # empty rather than scanning the whole graph. Consistent with
            # the prior behaviour of the exact-match filter.
            return []
    else:
        categories = None  # no filter; accept every class present in the graph

    want_state = (provenance_filter or "").strip().lower() or None

    for fid, node, state, evidence in iter_unified_nodes(ctx.graph):
        if categories is not None and node.class_name not in categories:
            continue
        if want_state is not None and state != want_state:
            continue
        entry: dict[str, Any] = {
            "id": fid,
            "category": getattr(node, "class_name", ""),
            "cell_count": getattr(node, "cell_count", 0),
            "provenance_state": state,
        }
        name = getattr(node, "name", None)
        if name:
            entry["name"] = name
        geo = getattr(node, "geo", None)
        if geo:
            entry["geo"] = list(geo)
        if state in (PRIOR_CONFIRMED, RUNTIME):
            if evidence.get("sam_label"):
                entry["sam_label"] = evidence["sam_label"]
            if evidence.get("observation_count"):
                entry["observation_count"] = evidence["observation_count"]
            if evidence.get("confidence"):
                entry["confidence"] = round(float(evidence["confidence"]), 3)
        feat_info = ctx._feature_index.get(fid)
        if feat_info:
            raw = feat_info["feature"]
            for k in _SEARCH_FEATURES_PASTE_WHITELIST:
                if k in raw and k not in entry:
                    entry[k] = raw[k]
        candidates.append(entry)

    return candidates


_SEARCH_FEATURES_PASTE_WHITELIST: tuple[str, ...] = (
    "name",
    "cityref_id",
    "object_type",
    "source_tier",
    # ``descriptions`` is intentionally NOT here — surfacing 4-6 phrasings
    # per node in broad search results blows the 16K return cap once the
    # search hits ~30 catalogue candidates. Descriptions remain
    # query-searchable via ``_extract_searchable_text`` (which reads the
    # underlying feature dict directly during ranking, not the returned
    # payload), and are surfaced on per-feature deep dives via
    # ``get_feature_context``. Reasoners do "search to narrow, then context
    # to confirm" — that's the right place for the long text.
)


def _spatial_candidates(
    ctx: ToolContext,
    anchor_id: str,
    relation: str,
    direction: str | None = None,
) -> list[dict[str, Any]]:
    """Generate candidates from spatial graph edges (reuses search_spatial logic)."""
    if not ctx.graph or anchor_id not in ctx.graph.nodes:
        return []
    if relation not in _VALID_RELATIONS:
        return []

    match_relations = _RELATION_INCLUDES[relation]
    dir_filter: set[str] | None = None
    if direction:
        d = direction.lower()
        dir_filter = _DIRECTION_GROUPS.get(d, {d})

    anchor_node = ctx.graph.nodes.get(anchor_id)
    anchor_centroid: tuple[float, float] | None = (
        (float(anchor_node.centroid[0]), float(anchor_node.centroid[1]))
        if anchor_node is not None and getattr(anchor_node, "centroid", None)
        else None
    )

    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    # Forward edges
    for edge in ctx.graph.edges.get(anchor_id, []):
        if edge.relation in match_relations and edge.target_id not in seen:
            edge_dir = edge.centroid_direction or edge.avs_direction
            if dir_filter and (not edge_dir or edge_dir not in dir_filter):
                continue
            seen.add(edge.target_id)
            neighbor = ctx.graph.nodes.get(edge.target_id)
            entry: dict[str, Any] = {
                "id": edge.target_id,
                "category": neighbor.class_name if neighbor else "unknown",
                "relation": edge.relation,
                "distance_m": edge.centroid_distance_m,
            }
            if neighbor:
                entry["cell_count"] = neighbor.cell_count
                if neighbor.geo:
                    entry["geo"] = list(neighbor.geo)
            if neighbor and neighbor.name:
                entry["name"] = neighbor.name
            if edge.centroid_direction:
                entry["direction"] = edge.centroid_direction
            if edge.avs_direction and edge.avs_direction != edge.centroid_direction:
                entry["avs_direction"] = edge.avs_direction
                if edge.avs_confidence is not None:
                    entry["avs_confidence"] = edge.avs_confidence
            if edge.overlap_fraction is not None:
                entry["overlap_fraction"] = edge.overlap_fraction
                entry["overlap_quality"] = _classify_crossing(edge.overlap_fraction)
            cand_centroid = (
                (float(neighbor.centroid[0]), float(neighbor.centroid[1]))
                if neighbor is not None and getattr(neighbor, "centroid", None)
                else None
            )
            _stamp_anchor_relation(
                entry, anchor_centroid, cand_centroid, ctx.cell_size_m
            )
            results.append(entry)

    # Reverse edges
    for other_id, edge_list in ctx.graph.edges.items():
        if other_id == anchor_id or other_id in seen:
            continue
        for edge in edge_list:
            if edge.target_id == anchor_id and edge.relation in match_relations:
                if dir_filter:
                    fwd_dir = None
                    for fwd in ctx.graph.edges.get(anchor_id, []):
                        if (
                            fwd.target_id == other_id
                            and fwd.relation in match_relations
                        ):
                            fwd_dir = fwd.centroid_direction or fwd.avs_direction
                            break
                    if not fwd_dir or fwd_dir not in dir_filter:
                        break
                seen.add(other_id)
                neighbor = ctx.graph.nodes.get(other_id)
                entry = {
                    "id": other_id,
                    "category": neighbor.class_name if neighbor else "unknown",
                    "relation": edge.relation,
                    "distance_m": edge.centroid_distance_m,
                }
                if neighbor:
                    entry["cell_count"] = neighbor.cell_count
                    if neighbor.geo:
                        entry["geo"] = list(neighbor.geo)
                if neighbor and neighbor.name:
                    entry["name"] = neighbor.name
                if edge.overlap_fraction is not None:
                    entry["overlap_fraction"] = edge.overlap_fraction
                    entry["overlap_quality"] = _classify_crossing(edge.overlap_fraction)
                cand_centroid = (
                    (float(neighbor.centroid[0]), float(neighbor.centroid[1]))
                    if neighbor is not None and getattr(neighbor, "centroid", None)
                    else None
                )
                _stamp_anchor_relation(
                    entry, anchor_centroid, cand_centroid, ctx.cell_size_m
                )
                results.append(entry)
                break

    # Surface tags on overlap/contains results
    if relation in ("overlaps", "contains"):
        for entry in results:
            neighbor = ctx.graph.nodes.get(entry["id"])
            if neighbor and neighbor.tags:
                entry["tags"] = dict(neighbor.tags)

    if relation == "overlaps":
        results.sort(key=lambda r: -r.get("overlap_fraction", 0.0))
    else:
        results.sort(
            key=lambda r: (
                r["distance_m"] if r["distance_m"] is not None else float("inf")
            )
        )

    return results


def _proximity_candidates(
    ctx: ToolContext, anchor_id: str, radius_m: float
) -> list[dict[str, Any]]:
    """Find graph nodes whose centroid is within ``radius_m`` of ``anchor_id``.

    Phase 2 of the tool-surface fix removed ``relation=null`` proximity
    edges from edge storage; this function now drives every search-proximity
    request through :meth:`ObjectGraph.proximity`, which lazily builds a
    centroid KD-tree on first call and reuses it until the next mutation.

    The returned shape is preserved for ``search_features``: each entry
    carries id / category / distance_m / direction plus opportunistic
    name / geo / cell_count / relation fields. Canonical relations
    (``contains`` / ``overlaps`` / ``adjacent``) are looked up from the
    edge dict by anchor → neighbour and folded in when present.
    """
    graph = ctx.graph
    if not graph or anchor_id not in graph.nodes:
        return []

    anchor_node = graph.nodes.get(anchor_id)
    anchor_centroid: tuple[float, float] | None = (
        (float(anchor_node.centroid[0]), float(anchor_node.centroid[1]))
        if anchor_node is not None and getattr(anchor_node, "centroid", None)
        else None
    )

    # Look up canonical relations from this anchor so the proximity result
    # can still surface "this neighbour also contains/overlaps/adjacent us"
    # for the rerank/scout pipeline.
    rel_by_target: dict[str, Any] = {}
    for edge in graph.edges.get(anchor_id, []):
        if edge.relation is not None:
            rel_by_target[edge.target_id] = edge

    results: list[dict[str, Any]] = []
    for hit in graph.proximity(anchor_id, max_m=radius_m):
        nfid = hit["neighbor_id"]
        neighbor = graph.nodes.get(nfid)
        if neighbor is None:
            continue
        entry: dict[str, Any] = {
            "id": nfid,
            "category": hit.get("category", neighbor.class_name),
            "distance_m": hit["distance_m"],
        }
        entry["cell_count"] = neighbor.cell_count
        if neighbor.geo:
            entry["geo"] = list(neighbor.geo)
        if neighbor.name:
            entry["name"] = neighbor.name
        if hit.get("direction"):
            entry["direction"] = hit["direction"]
        # Surface a canonical relation if one exists from anchor → neighbour.
        cedge = rel_by_target.get(nfid)
        if cedge is not None:
            entry["relation"] = cedge.relation
            if cedge.avs_direction and cedge.avs_direction != hit.get("direction"):
                entry["avs_direction"] = cedge.avs_direction
                if cedge.avs_confidence is not None:
                    entry["avs_confidence"] = cedge.avs_confidence
        else:
            entry["relation"] = None
        cand_centroid = (
            (float(neighbor.centroid[0]), float(neighbor.centroid[1]))
            if getattr(neighbor, "centroid", None)
            else None
        )
        _stamp_anchor_relation(entry, anchor_centroid, cand_centroid, ctx.cell_size_m)
        results.append(entry)

    return results


# ---------------------------------------------------------------------------
# Multi-anchor wrappers (AND-composition across anchor list)
# ---------------------------------------------------------------------------


def _normalize_anchor_ids(
    ctx: ToolContext, raw: str | list[str] | None
) -> tuple[str, ...]:
    """Resolve ``anchor_feature_id`` to an ordered, deduped tuple of in-graph ids.

    Accepts ``None`` / empty (returns ``()``), a single string, or a list of
    strings. Anchors not present in ``ctx.graph.nodes`` are dropped with a
    single logger warning per call; the remaining ids preserve input order.

    Quirk handling: Qwen tool-call serialisation under a ``oneOf`` schema
    sometimes encodes the list as a JSON-quoted string
    (``'["a","b"]'`` instead of ``["a","b"]``). When the raw value is a
    string that JSON-decodes to a list of strings, accept that shape too.
    """
    if raw is None:
        return ()
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                decoded = _json.loads(stripped)
            except (ValueError, TypeError):
                decoded = None
            if isinstance(decoded, list) and all(
                isinstance(x, str) and x for x in decoded
            ):
                items = list(decoded)
            else:
                items = [raw]
        else:
            items = [raw]
    elif isinstance(raw, list):
        items = [a for a in raw if isinstance(a, str) and a]
    else:
        return ()
    if not items:
        return ()
    graph = ctx.graph
    keep: list[str] = []
    dropped: list[str] = []
    seen: set[str] = set()
    for a in items:
        if a in seen:
            continue
        seen.add(a)
        if graph and a in graph.nodes:
            keep.append(a)
        else:
            dropped.append(a)
    if dropped:
        _log.warning("search_features: dropping unknown anchor id(s) %s", dropped)
    return tuple(keep)


def _anchor_centroid(ctx: ToolContext, fid: str) -> tuple[float, float] | None:
    """Read ``(row, col)`` of ``fid`` from the world-state graph."""
    g = ctx.graph
    if g is None:
        return None
    node = g.nodes.get(fid)
    if node is not None and getattr(node, "centroid", None):
        try:
            return float(node.centroid[0]), float(node.centroid[1])
        except (TypeError, ValueError, IndexError):
            return None
    return None


def _stamp_multi_anchor_relations(
    entry: dict[str, Any],
    anchor_centroids: dict[str, tuple[float, float]],
    cand_centroid: tuple[float, float],
    cell_size_m: float,
) -> None:
    """Fill ``*_by_anchor`` dicts on ``entry`` for the multi-anchor case.

    Only called when ``len(anchor_centroids) > 1``. Singular case uses
    ``_stamp_anchor_relation`` against the lone anchor.
    """
    if len(anchor_centroids) <= 1:
        return
    dist_by: dict[str, float] = {}
    bearing_by: dict[str, float] = {}
    cardinal_by: dict[str, str] = {}
    for aid, arc in anchor_centroids.items():
        dr = cand_centroid[0] - arc[0]
        dc = cand_centroid[1] - arc[1]
        dist_by[aid] = round(((dr * dr + dc * dc) ** 0.5) * cell_size_m, 1)
        bearing = _centroid_bearing_deg(arc, cand_centroid)
        bearing_by[aid] = bearing
        cardinal_by[aid] = _bearing_to_direction(bearing)
    entry["distance_m_by_anchor"] = dist_by
    entry["bearing_deg_by_anchor"] = bearing_by
    entry["cardinal_direction_by_anchor"] = cardinal_by


def _merge_candidate_entries(
    primary: dict[str, Any], extra: dict[str, Any]
) -> dict[str, Any]:
    """Merge a candidate dict from a secondary anchor into the primary entry.

    Only adds keys missing on the primary so the primary anchor's scalar
    ``distance_m`` / ``direction`` / ``relation`` stay authoritative.
    """
    merged = dict(primary)
    for k, v in extra.items():
        if k not in merged or merged[k] is None:
            merged[k] = v
    return merged


def _spatial_candidates_multi(
    ctx: ToolContext,
    anchors: tuple[str, ...],
    relation: str,
    direction: str | None = None,
) -> list[dict[str, Any]]:
    """Intersection of per-anchor ``_spatial_candidates`` results."""
    if not anchors:
        return []
    per_anchor = [_spatial_candidates(ctx, a, relation, direction) for a in anchors]
    if not all(per_anchor):
        return []
    by_id_each: list[dict[str, dict[str, Any]]] = [
        {c["id"]: c for c in lst if c.get("id")} for lst in per_anchor
    ]
    common: set[str] = set(by_id_each[0].keys())
    for other in by_id_each[1:]:
        common &= other.keys()
    if not common:
        return []
    primary = by_id_each[0]
    anchor_centroids: dict[str, tuple[float, float]] = {}
    for a in anchors:
        rc = _anchor_centroid(ctx, a)
        if rc is not None:
            anchor_centroids[a] = rc
    results: list[dict[str, Any]] = []
    for cid in common:
        entry = dict(primary[cid])
        for other in by_id_each[1:]:
            entry = _merge_candidate_entries(entry, other.get(cid, {}))
        cand_centroid = _anchor_centroid(ctx, cid)
        if cand_centroid is not None:
            _stamp_multi_anchor_relations(
                entry, anchor_centroids, cand_centroid, float(ctx.cell_size_m)
            )
        results.append(entry)
    results.sort(key=_mean_anchor_distance_key)
    return results


def _proximity_candidates_multi(
    ctx: ToolContext, anchors: tuple[str, ...], radius_m: float
) -> list[dict[str, Any]]:
    """Intersection of per-anchor ``_proximity_candidates`` results."""
    if not anchors:
        return []
    per_anchor = [_proximity_candidates(ctx, a, radius_m) for a in anchors]
    if not all(per_anchor):
        return []
    by_id_each: list[dict[str, dict[str, Any]]] = [
        {c["id"]: c for c in lst if c.get("id")} for lst in per_anchor
    ]
    # Also intersect candidate ids with the anchor set removed (so anchors
    # don't surface as their own neighbours).
    anchor_set = set(anchors)
    common: set[str] = set(by_id_each[0].keys()) - anchor_set
    for other in by_id_each[1:]:
        common &= other.keys()
    if not common:
        return []
    primary = by_id_each[0]
    anchor_centroids: dict[str, tuple[float, float]] = {}
    for a in anchors:
        rc = _anchor_centroid(ctx, a)
        if rc is not None:
            anchor_centroids[a] = rc
    results: list[dict[str, Any]] = []
    for cid in common:
        entry = dict(primary[cid])
        for other in by_id_each[1:]:
            entry = _merge_candidate_entries(entry, other.get(cid, {}))
        cand_centroid = _anchor_centroid(ctx, cid)
        if cand_centroid is not None:
            _stamp_multi_anchor_relations(
                entry, anchor_centroids, cand_centroid, float(ctx.cell_size_m)
            )
        results.append(entry)
    results.sort(key=_mean_anchor_distance_key)
    return results


def _direction_candidates_multi(
    ctx: ToolContext, anchors: tuple[str, ...], direction: str
) -> list[dict[str, Any]]:
    """Candidates that sit in ``direction`` from EVERY anchor in the list.

    Direction tolerance matches the rest of the tool surface: the requested
    wedge plus its two adjacent 8-way wedges (``_DIRECTION_GROUP_FOR_WEDGE``).
    Enumerates over the one world-state graph; ``search_features``'s
    provenance post-pass tags every row and folds matched detections.
    """
    if not anchors or not ctx.graph:
        return []
    d = direction.lower()
    allowed = _DIRECTION_GROUP_FOR_WEDGE.get(d)
    if allowed is None:
        return []
    anchor_centroids: dict[str, tuple[float, float]] = {}
    for a in anchors:
        rc = _anchor_centroid(ctx, a)
        if rc is None:
            return []  # any unresolvable anchor => no intersection
        anchor_centroids[a] = rc
    anchor_set = set(anchors)
    results: list[dict[str, Any]] = []
    for fid, node in ctx.graph.nodes.items():
        if fid in anchor_set:
            continue
        centroid = getattr(node, "centroid", None)
        if not centroid:
            continue
        try:
            cr = float(centroid[0])
            cc = float(centroid[1])
        except (TypeError, ValueError, IndexError):
            continue
        cand_rc = (cr, cc)
        ok = True
        for arc in anchor_centroids.values():
            observed = _cardinal_direction(arc[0], arc[1], cr, cc, n_ways=8)
            if observed not in allowed:
                ok = False
                break
        if not ok:
            continue
        entry: dict[str, Any] = {
            "id": fid,
            "category": node.class_name,
            "cell_count": node.cell_count,
        }
        if node.name:
            entry["name"] = node.name
        if node.geo:
            entry["geo"] = list(node.geo)
        _stamp_multi_anchor_relations(entry, anchor_centroids, cand_rc, ctx.cell_size_m)
        # Singular case: still stamp the scalar fields so the row looks like
        # any other anchored result.
        if len(anchor_centroids) == 1:
            only_arc = next(iter(anchor_centroids.values()))
            _stamp_anchor_relation(entry, only_arc, cand_rc, ctx.cell_size_m)
        else:
            primary_arc = anchor_centroids[anchors[0]]
            _stamp_anchor_relation(entry, primary_arc, cand_rc, ctx.cell_size_m)
        results.append(entry)
    results.sort(key=_mean_anchor_distance_key)
    return results


def _mean_anchor_distance_key(entry: dict[str, Any]) -> float:
    """Sort key: mean of ``distance_m_by_anchor`` when present, else scalar."""
    by = entry.get("distance_m_by_anchor")
    if isinstance(by, dict) and by:
        try:
            return sum(float(v) for v in by.values()) / len(by)
        except (TypeError, ValueError):
            pass
    d = entry.get("distance_m")
    if d is None:
        return float("inf")
    try:
        return float(d)
    except (TypeError, ValueError):
        return float("inf")


# ---------------------------------------------------------------------------
# Graph-aware tools
# ---------------------------------------------------------------------------


def _generate_spatial_structure(graph: ObjectGraph, H: int, W: int) -> list[str]:
    """Auto-generate natural-language spatial structure sentences from graph edges."""
    sentences: list[str] = []

    # Describe major features (by cell count) and their key relationships
    named_nodes = [n for n in graph.nodes.values() if n.name]
    named_nodes.sort(key=lambda n: n.cell_count, reverse=True)

    for node in named_nodes[:6]:
        node_edges = graph.edges.get(node.id, [])
        if not node_edges:
            continue

        # Describe orientation for elongated features (confidence gate)
        orientation_str = ""
        if node.orientation is not None and node.orientation_confidence > 0.3:
            angle = node.orientation  # [0, 180)
            if angle < 22.5 or angle >= 157.5:
                orientation_str = " running north-south"
            elif 22.5 <= angle < 67.5:
                orientation_str = " running NE-SW"
            elif 67.5 <= angle < 112.5:
                orientation_str = " running east-west"
            else:
                orientation_str = " running NW-SE"

        # Position in tile
        row_frac = node.centroid[0] / H
        col_frac = node.centroid[1] / W
        position_parts = []
        if row_frac < 0.33:
            position_parts.append("northern")
        elif row_frac > 0.66:
            position_parts.append("southern")
        if col_frac < 0.33:
            position_parts.append("western")
        elif col_frac > 0.66:
            position_parts.append("eastern")
        if not position_parts:
            position_parts.append("central")
        position = " ".join(position_parts)

        # Key relationship
        crossing_edges = [e for e in node_edges if e.relation == "overlaps"]
        adjacent_edges = [e for e in node_edges if e.relation == "adjacent"]

        rel_str = ""
        if crossing_edges:
            neighbor = graph.nodes.get(crossing_edges[0].target_id)
            if neighbor and neighbor.name:
                rel_str = f", overlapping {neighbor.name}"
        elif adjacent_edges:
            neighbor = graph.nodes.get(adjacent_edges[0].target_id)
            if neighbor and neighbor.name:
                edge_dir = (
                    adjacent_edges[0].avs_direction
                    or adjacent_edges[0].centroid_direction
                )
                dir_str = f" to the {edge_dir}" if edge_dir else ""
                rel_str = f", adjacent to {neighbor.name}{dir_str}"

        sentences.append(
            f"{node.name} ({node.class_name}){orientation_str} "
            f"in the {position} part of the tile{rel_str}"
        )

    return sentences[:4]


# Categories where overlaps are semantically meaningful
_OVERLAP_CATEGORIES = {"roads", "water", "natural", "leisure", "man_made"}


def _find_overlap_edge(
    graph: ObjectGraph, fid_a: str, fid_b: str
) -> SpatialEdge | None:
    """Find the overlaps edge between two features, checking both directions."""
    for edge in graph.edges.get(fid_a, []):
        if edge.target_id == fid_b and edge.relation == "overlaps":
            return edge
    for edge in graph.edges.get(fid_b, []):
        if edge.target_id == fid_a and edge.relation == "overlaps":
            return edge
    return None


def generate_overlaps(graph: ObjectGraph, max_groups: int = 15) -> list[str]:
    """Generate grouped overlap descriptions from graph edges.

    Groups overlaps by the shared feature (every other feature
    overlapping the same parent goes into one group). This helps the
    LLM select ALL features in an overlap set rather than just
    picking the first one. Each output line names the shared feature
    and lists the ids that overlap it.
    """
    # Collect all meaningful overlap pairs
    pairs: list[tuple[str, str]] = []  # (fid_a, fid_b) — deduplicated
    seen: set[tuple[str, str]] = set()

    noise_pairs = {
        ("buildings", "landuse"),
        ("buildings", "pois"),
        ("pois", "landuse"),
        ("pois", "pois"),
        ("parking", "pois"),
        ("parking", "landuse"),
        ("leisure", "pois"),
    }

    for fid_a, edge_list in graph.edges.items():
        node_a = graph.nodes.get(fid_a)
        if node_a is None:
            continue

        for edge in edge_list:
            if edge.relation != "overlaps":
                continue

            fid_b = edge.target_id
            canonical = (min(fid_a, fid_b), max(fid_a, fid_b))
            if canonical in seen:
                continue
            seen.add(canonical)

            node_b = graph.nodes.get(fid_b)
            if node_b is None:
                continue

            cat_a, cat_b = node_a.class_name, node_b.class_name

            if cat_a not in _OVERLAP_CATEGORIES and cat_b not in _OVERLAP_CATEGORIES:
                continue

            cat_pair = (min(cat_a, cat_b), max(cat_a, cat_b))
            if cat_pair in noise_pairs:
                continue

            # For road×road, require at least one named
            if cat_a == "roads" and cat_b == "roads":
                if not node_a.name and not node_b.name:
                    continue

            pairs.append((fid_a, fid_b))

    # Group by the "anchor" feature — the one that's crossed BY others.
    # For road×water: anchor is the water feature (roads cross it).
    # For road×road: anchor is the larger/named one.
    groups: dict[str, list[str]] = {}  # anchor_fid -> [crossing_fids]

    for fid_a, fid_b in pairs:
        node_a = graph.nodes[fid_a]
        node_b = graph.nodes[fid_b]

        # Pick anchor: water > named > larger cell count
        if node_a.class_name == "water" and node_b.class_name != "water":
            anchor, crosser = fid_a, fid_b
        elif node_b.class_name == "water" and node_a.class_name != "water":
            anchor, crosser = fid_b, fid_a
        elif node_a.name and not node_b.name:
            anchor, crosser = fid_a, fid_b
        elif node_b.name and not node_a.name:
            anchor, crosser = fid_b, fid_a
        elif node_a.cell_count >= node_b.cell_count:
            anchor, crosser = fid_a, fid_b
        else:
            anchor, crosser = fid_b, fid_a

        groups.setdefault(anchor, []).append(crosser)

    # Format and sort groups by priority
    def _node_label(
        fid: str,
        cell_count: int | None = None,
        overlap_frac: float | None = None,
    ) -> str:
        node = graph.nodes[fid]
        name = node.name or f"unnamed {node.class_name}"
        # Surface all non-empty tags inline (capped at 3)
        tag_parts = []
        for k, v in node.tags.items():
            if v and k != "name":
                tag_parts.append(f"{k}: {v}")
                if len(tag_parts) >= 3:
                    break
        tag_str = f" [{', '.join(tag_parts)}]" if tag_parts else ""
        # Quantitative data for crossings
        quant_parts = []
        if cell_count is not None:
            quant_parts.append(f"{cell_count} cells")
        if overlap_frac is not None:
            quant_parts.append(f"{overlap_frac * 100:.1f}% overlap")
        quant_str = f", {', '.join(quant_parts)}" if quant_parts else ""
        return f"{fid} ({name}{quant_str}{tag_str})"

    def _group_priority(anchor_fid: str, crossers: list[str]) -> int:
        anchor = graph.nodes[anchor_fid]
        has_water = anchor.class_name == "water" or any(
            graph.nodes[c].class_name == "water" for c in crossers
        )
        if has_water:
            return 0  # road×water = bridges — highest priority
        return 1

    lines: list[str] = []
    sorted_groups = sorted(
        groups.items(), key=lambda kv: (_group_priority(kv[0], kv[1]), kv[0])
    )

    for anchor_fid, crossers in sorted_groups[:max_groups]:
        anchor_node = graph.nodes[anchor_fid]
        anchor_name = anchor_node.name or f"unnamed {anchor_node.class_name}"

        # Look up overlap data for each crosser and sort by overlap descending
        crosser_data: list[tuple[str, float]] = []
        for c in crossers:
            edge = _find_overlap_edge(graph, anchor_fid, c)
            frac = (edge.overlap_fraction or 0.0) if edge else 0.0
            crosser_data.append((c, frac))
        crosser_data.sort(key=lambda x: -x[1])

        crosser_labels = [
            _node_label(
                c,
                cell_count=graph.nodes[c].cell_count if c in graph.nodes else None,
                overlap_frac=frac if frac > 0 else None,
            )
            for c, frac in crosser_data
        ]

        lines.append(f"Overlapping {anchor_fid} ({anchor_name}):")
        lines.append(f"  {', '.join(crosser_labels)}")

    return lines


def get_graph_summary(ctx: ToolContext) -> dict[str, Any]:
    """Tile overview with spatial structure from the feature graph."""
    H, W = ctx.grid_shape
    total = max(1, H * W)

    terrain_pcts: dict[str, float] = {}
    prebaked = ctx.prebaked_resolver
    if prebaked is not None and prebaked.get("label_pcts"):
        # Prebaked path: skip the per-compile scene scan entirely.
        terrain_pcts = {str(k): float(v) for k, v in prebaked["label_pcts"].items()}
        covered_pct = sum(terrain_pcts.values())
        unclaimed_pct = max(0.0, 100.0 - covered_pct)
        if unclaimed_pct > 0.1:
            terrain_pcts["_unlabelled"] = round(unclaimed_pct, 1)
    else:
        covered = np.zeros((H, W), dtype=bool)
        for lm in ctx.scene:
            if lm.mask.shape != (H, W):
                continue
            terrain_pcts[lm.label] = terrain_pcts.get(lm.label, 0.0) + round(
                float(lm.cell_count) / total * 100, 1
            )
            covered |= lm.mask
        unclaimed = int((~covered).sum())
        if unclaimed > 0:
            terrain_pcts["_unlabelled"] = round(unclaimed / total * 100, 1)

    cat_counts: dict[str, int] = {}
    for cat, items in ctx.features.items():
        if cat in _NON_FEATURE_KEYS or not isinstance(items, list):
            continue
        cat_counts[cat] = len(items)

    named_count = sum(
        1
        for cat in (
            "roads",
            "water",
            "pois",
            "natural",
            "leisure",
            "parking",
            "man_made",
        )
        for feat in ctx.features.get(cat, [])
        if feat.get("name")
    )

    summary_parts = []
    for cat, count in cat_counts.items():
        if count > 0:
            summary_parts.append(f"{count} {cat}")
    feature_summary = ", ".join(summary_parts)
    if named_count:
        feature_summary += f" ({named_count} named)"

    # Key features (largest by cell count, named first)
    key_features = []
    if ctx.graph:
        named_nodes = [n for n in ctx.graph.nodes.values() if n.name]
        named_nodes.sort(key=lambda n: n.cell_count, reverse=True)
        for node in named_nodes[:8]:
            entry: dict[str, Any] = {
                "id": node.id,
                "name": node.name,
                "category": node.class_name,
                "cell_count": node.cell_count,
                "centroid": list(node.centroid),
            }
            if node.geo:
                entry["geo"] = list(node.geo)
            key_features.append(entry)

    # Spatial structure from graph
    spatial_structure: list[str] = []
    if ctx.graph:
        spatial_structure = _generate_spatial_structure(ctx.graph, H, W)

    # Overlaps (road×water, road×road at different layers, etc.)
    crossings: list[str] = []
    if ctx.graph:
        crossings = generate_overlaps(ctx.graph)

    # Landuse zones with coverage percentages
    landuse_zones = []
    for i, lu in enumerate(ctx.features.get("landuse", [])):
        cells = lu.get("cells", [])
        landuse_zones.append(
            {
                "id": f"landuse_{i}",
                "type": lu.get("landuse"),
                "cell_count": len(cells),
                "coverage_pct": round(len(cells) / total * 100, 1),
            }
        )
    landuse_zones.sort(key=lambda z: z["cell_count"], reverse=True)

    # Road type breakdown
    road_types: Counter[str] = Counter()
    for road in ctx.features.get("roads", []):
        hw = road.get("highway")
        if hw and isinstance(hw, str):
            road_types[hw] += 1

    # Building type breakdown
    building_types: Counter[str] = Counter()
    for bldg in ctx.features.get("buildings", []):
        bt = bldg.get("building")
        if bt and isinstance(bt, str):
            building_types[bt] += 1

    # NLCD zone summaries (from pre-computed features JSON)
    nlcd_zones = ctx.features.get("nlcd_zones", [])

    # Tile geographic frame (from pre-computed bbox metadata)
    bbox_meta = ctx.features.get("bbox", {})
    tile_center_geo = None
    if bbox_meta.get("lat") is not None and bbox_meta.get("lon") is not None:
        tile_center_geo = [bbox_meta["lat"], bbox_meta["lon"]]
    tile_bounds_geo = bbox_meta.get("corners_wgs84")

    result: dict[str, Any] = {
        "grid_size": [H, W],
        "cell_size_m": ctx.cell_size_m,
        "terrain_breakdown": terrain_pcts,
        "feature_summary": feature_summary,
        "key_features": key_features,
        "spatial_structure": spatial_structure,
        "crossings": crossings,
        "landuse_zones": landuse_zones,
        "nlcd_zones": nlcd_zones,
        "road_types": dict(road_types.most_common()),
        "building_types": dict(building_types.most_common()),
    }
    if tile_center_geo:
        result["tile_center_geo"] = tile_center_geo
    if tile_bounds_geo:
        result["tile_bounds_geo"] = tile_bounds_geo
    return result


_CANONICAL_RELATIONS: tuple[str, ...] = ("contains", "overlaps", "adjacent")
_GFC_BUCKET_CAP = 50
_GFC_RELATED_TO_RADIUS_DEFAULT_M = 200.0
_GFC_RELATED_TO_RADIUS_CAP_M = 500.0
_GFC_WITHIN_TOP_K_DEFAULT = 20
_GFC_SHORT_SIDE_RADIUS_M = 100.0
_GFC_SHORT_SIDE_PER_SIDE_CAP = 25
# Frame-fold neighbour pull: bounded so the projected list cannot blow
# the tool size cap on its own.
_GFC_FRAME_RADIUS_M = 150.0
_GFC_FRAME_MAX = 40
_CARDINAL_BEARING_DEG: dict[str, float] = {
    "north": 0.0,
    "northeast": 45.0,
    "east": 90.0,
    "southeast": 135.0,
    "south": 180.0,
    "southwest": 225.0,
    "west": 270.0,
    "northwest": 315.0,
}


def _gfc_distance_key(entry: dict[str, Any]) -> float:
    d = entry.get("distance_m")
    if d is None:
        return float("inf")
    try:
        return float(d)
    except (TypeError, ValueError):
        return float("inf")


def _gfc_canonical_entry(edge: SpatialEdge, neighbor: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "neighbor": edge.target_id,
        "distance_m": edge.centroid_distance_m,
    }
    if neighbor is not None:
        nm = getattr(neighbor, "name", None)
        if nm:
            entry["name"] = nm
    if edge.centroid_direction:
        entry["direction"] = edge.centroid_direction
    if edge.overlap_fraction is not None:
        entry["overlap_fraction"] = edge.overlap_fraction
    return entry


def _gfc_resolve_related_query(
    query: str,
    *,
    nodes: dict[str, Any],
    name_index: dict[str, list[str]],
    self_centroid: tuple[float, float],
    cell_size_m: float,
    radius_m: float,
) -> str | None:
    """Resolve a related_to query to a feature_id. Returns None on miss."""
    qkey = query.strip()
    if not qkey:
        return None
    if qkey in nodes:
        return qkey
    cands = name_index.get(qkey.lower(), [])
    if not cands:
        return None
    my_r, my_c = self_centroid
    in_radius: list[tuple[float, int, str]] = []
    for cfid in cands:
        cn = nodes.get(cfid)
        if cn is None:
            continue
        try:
            cr = float(cn.centroid[0])
            cc = float(cn.centroid[1])
        except (TypeError, ValueError, IndexError, AttributeError):
            continue
        d_m = (((cr - my_r) ** 2 + (cc - my_c) ** 2) ** 0.5) * cell_size_m
        if d_m <= radius_m:
            in_radius.append((d_m, int(getattr(cn, "cell_count", 0) or 0), cfid))
    if not in_radius:
        return None
    in_radius.sort(key=lambda t: (-t[1], t[0]))
    return in_radius[0][2]


def get_feature_context(
    ctx: ToolContext,
    feature_id: str,
    *,
    include_relations: list[str] | None = None,
    within_m: float | None = None,
    within_top_k: int | None = None,
    within_categories: list[str] | None = None,
    related_to: list[str] | None = None,
    related_to_radius_m: float | None = None,
    include_short_side_neighbors: bool | None = None,
    frame_facing: str | None = None,
) -> dict[str, Any]:
    """Get a feature's metadata and spatial relations.

    Default returns only canonical relations (contains / overlaps / adjacent).
    Proximity edges are opt-in via ``within_m`` and capped by ``within_top_k``.
    Targeted neighbour lookup is via ``related_to`` (id or name). Short-side
    neighbour bucketing is opt-in via ``include_short_side_neighbors``.
    """
    # Ablation A3: when SEARCH_DISABLE_WORLD_STATE is set, return a
    # schema-shaped empty result so the LLM parses the reply cleanly but
    # gains no catalogue grounding. Paired with ``search_features``'s
    # early-return above.
    if os.environ.get("SEARCH_DISABLE_WORLD_STATE", "").strip() in ("1", "true", "True"):
        return {"feature_id": feature_id, "found": False, "relations": []}
    # One world-state graph owns every node (prebake + in-flight
    # detections). If the requested id is a detection that has been
    # matched onto a prebake footprint, redirect to the canonical
    # prebake node — that row carries the precise geometry and is
    # tagged PRIOR_CONFIRMED — and tell the caller via ``redirected_from``.
    redirected_from: str | None = None
    if ctx.graph and feature_id in ctx.graph.nodes:
        req = ctx.graph.nodes[feature_id]
        if getattr(req, "provenance", "prebaked") == "detected":
            pid = getattr(req, "matched_prebake_id", None)
            if pid and pid in ctx.graph.nodes:
                redirected_from = feature_id
                feature_id = pid
    node = ctx.graph.nodes.get(feature_id) if ctx.graph else None
    edges_source = ctx.graph if node is not None else None
    if node is None or edges_source is None:
        return {"error": f"Feature '{feature_id}' not found"}

    if include_relations is None:
        include_set = set(_CANONICAL_RELATIONS)
    else:
        include_set = {r for r in include_relations if r in _CANONICAL_RELATIONS}
        if not include_set:
            include_set = set(_CANONICAL_RELATIONS)

    edges = edges_source.edges.get(feature_id, [])
    nodes = edges_source.nodes
    buckets: dict[str, list[dict[str, Any]]] = {r: [] for r in _CANONICAL_RELATIONS}
    edge_to_target: dict[str, SpatialEdge] = {}
    # After Phase 2 the bake / runtime emit only canonical-relation edges.
    # Centroid-distance proximity flows through ``edges_source.proximity()``
    # below (within_m and short_side_neighbors branches). Any leftover
    # ``relation is None`` entry on an in-flight graph is silently ignored
    # here so the canonical bucketing stays clean.
    for edge in edges:
        edge_to_target[edge.target_id] = edge
        neighbor = nodes.get(edge.target_id)
        if edge.relation in _CANONICAL_RELATIONS:
            buckets[edge.relation].append(_gfc_canonical_entry(edge, neighbor))

    bucket_truncations: dict[str, dict[str, Any]] = {}
    relations_out: dict[str, list[dict[str, Any]]] = {}
    for r in _CANONICAL_RELATIONS:
        if r not in include_set:
            continue
        items = buckets[r]
        items.sort(
            key=lambda x: (
                _gfc_distance_key(x),
                -(float(x.get("overlap_fraction") or 0.0)),
            )
        )
        if len(items) > _GFC_BUCKET_CAP:
            _log.warning(
                "get_feature_context: %s bucket truncated %d -> %d for feature %s",
                r,
                len(items),
                _GFC_BUCKET_CAP,
                feature_id,
            )
            bucket_truncations[r] = {
                "shown": _GFC_BUCKET_CAP,
                "total": len(items),
                "hint": (
                    "Re-call with related_to=[<id-or-name>] to inspect "
                    "items beyond the cap."
                ),
            }
            items = items[:_GFC_BUCKET_CAP]
        relations_out[r] = items

    tags = node.tags or {}
    source_tier = tags.get("source_tier")
    if source_tier is None:
        source_tier = (
            "osm_prebake"
            if getattr(node, "provenance", "prebaked") == "prebaked"
            else "runtime_detection"
        )
    # Convert the (row, col) grid centroid into world (x_m, y_m) so the
    # reasoner's tour-plan poses can target the feature in the same
    # coordinate frame they will fly in. Without ``world_xy`` the reasoner
    # otherwise writes grid integers into the pose field thinking they
    # are world metres (e.g. grid centroid (124, 89) ends up as
    # pose=(x=124, y=89) when the world coordinate is (388.7, 262.6)).
    cell = float(ctx.cell_size_m) if ctx.cell_size_m else 0.0
    ox, oy = ctx.tile_origin_xy
    world_xy: list[float] | None = None
    if cell > 0:
        try:
            row, col = float(node.centroid[0]), float(node.centroid[1])
            world_xy = [
                round(float(ox) + (col + 0.5) * cell, 2),
                round(float(oy) + (row + 0.5) * cell, 2),
            ]
        except (TypeError, ValueError, IndexError):
            world_xy = None
    result: dict[str, Any] = {
        "id": node.id,
        "name": node.name,
        "category": node.class_name,
        "tags": tags,
        "source_tier": source_tier,
        "provenance_state": classify_node(node, ctx._prebake_confirmed),
        "redirected_from": redirected_from,
        "matched_prebake_id": getattr(node, "matched_prebake_id", None),
        # Grid centroid kept for backward compat; the reasoner should
        # prefer ``world_xy`` when placing tour-plan poses.
        "centroid": list(node.centroid),
        "world_xy": world_xy,
        "cell_count": node.cell_count,
        "orientation": node.orientation,
        "orientation_confidence": node.orientation_confidence,
        "relations": relations_out,
    }
    # Long × short extent in metres, derived from the cached mask. The
    # AABB previously exposed as ``bbox`` was a Goodhart for thin
    # diagonals (a building's tight bbox swallowed unrelated detections
    # via ``bbox_edge_distance_m``). ``cells_extent_m`` reports the
    # principal-axis extents of the actual mask, which the reasoner can
    # use for size-aware reasoning without baking AABB semantics back in.
    try:
        from worlds.sws.graph.mask_cache import get_mask_cache

        cache = get_mask_cache(ctx.graph) if ctx.graph is not None else None
        if cache is not None and node.id in cache:
            extent = cache.long_short_extent_m(node.id)
            result["cells_extent_m"] = [
                round(float(extent[0]), 1),
                round(float(extent[1]), 1),
            ]
    except Exception:
        pass
    # ``descriptions`` deliberately NOT surfaced. Per CityNav protocol
    # (Lee et al. 2024/2025), the agent receives one description per
    # episode (the operator instruction). Surfacing the catalog's full
    # ``descriptions`` list of any object is a label leak: the agent
    # could string-match its single instruction back to the catalog
    # entry whose descriptions contain it and recover GT position
    # directly. The bake stops emitting ``descriptions`` upstream
    # (``worlds/bench/bake_citynav_features.py``); this comment
    # records the contract for any future reader tempted to re-add it.
    # Long-axis derivations are cheap and small (4 scalars + 2 strings); always
    # emit them when the node is oriented so the resolver can pick a DIR for
    # exterior:DIR:REACH without re-deriving bearings.
    short_a_dir: str | None = None
    short_b_dir: str | None = None
    if node.orientation is not None:
        long_bearing = float(node.orientation) % 180.0
        short_a = (long_bearing + 90.0) % 360.0
        short_b = (short_a + 180.0) % 360.0
        short_a_dir = _bearing_to_direction(short_a)
        short_b_dir = _bearing_to_direction(short_b)
        result["long_axis_bearing"] = round(long_bearing, 1)
        result["short_side_bearings"] = [round(short_a, 1), round(short_b, 1)]
        result["long_axis_direction"] = _bearing_to_direction(long_bearing)
        result["short_side_directions"] = [short_a_dir, short_b_dir]

    cell_size_m = float(ctx.cell_size_m)
    try:
        my_r = float(node.centroid[0])
        my_c = float(node.centroid[1])
    except (TypeError, ValueError, IndexError, AttributeError):
        my_r, my_c = 0.0, 0.0

    if within_m is not None:
        try:
            within_m_f = float(within_m)
        except (TypeError, ValueError):
            within_m_f = 0.0
        try:
            top_k_i = (
                int(within_top_k)
                if within_top_k is not None
                else _GFC_WITHIN_TOP_K_DEFAULT
            )
        except (TypeError, ValueError):
            top_k_i = _GFC_WITHIN_TOP_K_DEFAULT
        if top_k_i < 0:
            top_k_i = 0
        # Phase 2: proximity comes from the lazy KD-tree query API on
        # ObjectGraph, not from iterating relation=null edges (which the
        # bake no longer emits).
        prox_hits = (
            edges_source.proximity(
                feature_id,
                max_m=within_m_f,
                top_k=(top_k_i if top_k_i > 0 else None),
                categories=within_categories,
            )
            if top_k_i > 0
            else []
        )
        # Re-key from {neighbor_id} to {neighbor} for the model's contract;
        # keep distance_m, direction, name, category as-is.
        result["proximity"] = [
            {
                "neighbor": h["neighbor_id"],
                **{k: v for k, v in h.items() if k != "neighbor_id"},
            }
            for h in prox_hits
        ]

    if related_to:
        try:
            radius_f = (
                float(related_to_radius_m)
                if related_to_radius_m is not None
                else _GFC_RELATED_TO_RADIUS_DEFAULT_M
            )
        except (TypeError, ValueError):
            radius_f = _GFC_RELATED_TO_RADIUS_DEFAULT_M
        radius_f = min(_GFC_RELATED_TO_RADIUS_CAP_M, max(0.0, radius_f))
        # Build a case-insensitive name index once for fallback lookup.
        name_index: dict[str, list[str]] = {}
        for nid, n in nodes.items():
            nm = getattr(n, "name", None)
            if nm:
                name_index.setdefault(str(nm).strip().lower(), []).append(nid)
        related_out: dict[str, dict[str, Any]] = {}
        for q in related_to:
            if not isinstance(q, str):
                continue
            target_fid = _gfc_resolve_related_query(
                q,
                nodes=nodes,
                name_index=name_index,
                self_centroid=(my_r, my_c),
                cell_size_m=cell_size_m,
                radius_m=radius_f,
            )
            if target_fid is None:
                related_out[q] = {"error": "not found"}
                continue
            tnode = nodes.get(target_fid)
            edge = edge_to_target.get(target_fid)
            entry: dict[str, Any] = {"neighbor_id": target_fid}
            if tnode is not None and getattr(tnode, "name", None):
                entry["name"] = tnode.name
            if tnode is not None and getattr(tnode, "class_name", None):
                entry["category"] = tnode.class_name
            if edge is not None:
                entry["relation"] = edge.relation
                if edge.centroid_distance_m is not None:
                    entry["distance_m"] = edge.centroid_distance_m
                if edge.centroid_direction:
                    entry["direction"] = edge.centroid_direction
                if edge.overlap_fraction is not None:
                    entry["overlap_fraction"] = edge.overlap_fraction
            elif tnode is not None:
                # Compute centroid distance/direction on the fly when no edge
                # exists (e.g. cross-tile fallback). Mirrors builder atan2(-dr, dc).
                try:
                    cr = float(tnode.centroid[0])
                    cc = float(tnode.centroid[1])
                except (TypeError, ValueError, IndexError, AttributeError):
                    cr, cc = my_r, my_c
                dr = cr - my_r
                dc = cc - my_c
                entry["relation"] = None
                entry["distance_m"] = round(
                    ((dr * dr + dc * dc) ** 0.5) * cell_size_m, 1
                )
                # angle in math convention (CCW from east, +y up = -dr); map to
                # 8-cardinal name via the same table the builder uses.
                angle_rad = math.atan2(-dr, dc)
                # Compass bearing: N=0, E=90, S=180, W=270.
                bearing = (90.0 - math.degrees(angle_rad)) % 360.0
                entry["direction"] = _bearing_to_direction(bearing)
            related_out[q] = entry
        result["related"] = related_out

    if include_short_side_neighbors and short_a_dir and short_b_dir:
        side_neighbours: dict[str, list[dict[str, Any]]] = {
            short_a_dir: [],
            short_b_dir: [],
        }
        # Pull from canonical buckets first, then proximity edges (capped by
        # the same short-side radius). Proximity edges only reach here when the
        # caller opted in to short_side_neighbors — they are NOT exposed by
        # default.
        candidate_pool: list[dict[str, Any]] = []
        for items in relations_out.values():
            candidate_pool.extend(items)
        # Phase 2: pull short-side proximity neighbours from the lazy KD-tree
        # query API instead of relation=null edges (which are no longer
        # stored). Bounded by ``_GFC_SHORT_SIDE_RADIUS_M``.
        for hit in edges_source.proximity(feature_id, max_m=_GFC_SHORT_SIDE_RADIUS_M):
            if not hit.get("direction"):
                continue
            candidate_pool.append(
                {
                    "neighbor": hit["neighbor_id"],
                    **{k: v for k, v in hit.items() if k != "neighbor_id"},
                }
            )
        for rel in candidate_pool:
            rd = rel.get("direction")
            if not rd:
                continue
            if rd in _DIRECTION_GROUP_FOR_WEDGE.get(short_a_dir, set()):
                side_neighbours[short_a_dir].append(rel)
            elif rd in _DIRECTION_GROUP_FOR_WEDGE.get(short_b_dir, set()):
                side_neighbours[short_b_dir].append(rel)
        for k, v in list(side_neighbours.items()):
            v.sort(key=_gfc_distance_key)
            side_neighbours[k] = v[:_GFC_SHORT_SIDE_PER_SIDE_CAP]
        result["short_side_neighbors"] = side_neighbours

    if frame_facing is not None:
        fkey = str(frame_facing).strip()
        low = fkey.lower()
        facing_rc: tuple[float, float] | None = None
        facing_ref: str | None = None
        forced_forward: float | None = None
        if low in _CARDINAL_BEARING_DEG:
            forced_forward = _CARDINAL_BEARING_DEG[low]
            facing_ref = low
        elif fkey:
            fid: str | None = fkey if fkey in nodes else None
            if fid is None:
                name_index_f: dict[str, list[str]] = {}
                for nid, n in nodes.items():
                    nm = getattr(n, "name", None)
                    if nm:
                        name_index_f.setdefault(str(nm).strip().lower(), []).append(nid)
                fid = _gfc_resolve_related_query(
                    fkey,
                    nodes=nodes,
                    name_index=name_index_f,
                    self_centroid=(my_r, my_c),
                    cell_size_m=cell_size_m,
                    radius_m=_GFC_RELATED_TO_RADIUS_CAP_M,
                )
            if fid is not None:
                fn = nodes.get(fid)
                try:
                    facing_rc = (float(fn.centroid[0]), float(fn.centroid[1]))
                    facing_ref = fid
                except (TypeError, ValueError, IndexError, AttributeError):
                    facing_rc = None

        # Bounded neighbour pool: canonical buckets + proximity + related
        # + a KD-tree pull so a frame is projectable even when the caller
        # passed no within_m / related_to.
        raw_ids: list[str] = []
        for _items in relations_out.values():
            raw_ids.extend(it.get("neighbor") for it in _items)
        raw_ids.extend(h.get("neighbor") for h in result.get("proximity", []))
        raw_ids.extend(
            v.get("neighbor_id")
            for v in result.get("related", {}).values()
            if isinstance(v, dict)
        )
        raw_ids.extend(
            hit.get("neighbor_id")
            for hit in edges_source.proximity(feature_id, max_m=_GFC_FRAME_RADIUS_M)
        )
        pool: dict[str, tuple[float, float]] = {}
        for cid in raw_ids:
            if not cid or cid == feature_id or cid == facing_ref or cid in pool:
                continue
            cn = nodes.get(cid)
            if cn is None:
                continue
            try:
                pool[cid] = (float(cn.centroid[0]), float(cn.centroid[1]))
            except (TypeError, ValueError, IndexError, AttributeError):
                continue

        cand_centroid: tuple[float, float] | None = None
        if pool:
            _rs = [p[0] for p in pool.values()]
            _cs = [p[1] for p in pool.values()]
            cand_centroid = (sum(_rs) / len(_rs), sum(_cs) / len(_cs))

        if forced_forward is not None:
            frame_meta: dict[str, Any] = {
                "frame_of_reference": "absolute",
                "frame_basis": f"cardinal:{low}",
                "forward_bearing_deg": round(forced_forward, 1),
                "axis_confidence": 1.0,
            }
            fwd_b: float | None = forced_forward
        else:
            fr = oriented_frame(
                (my_r, my_c),
                facing_rc,
                node.orientation,
                node.orientation_confidence or 0.0,
                cand_centroid,
            )
            frame_meta = {
                "frame_of_reference": fr["frame_of_reference"],
                "frame_basis": fr["frame_basis"],
                "forward_bearing_deg": fr["forward_bearing_deg"],
                "axis_confidence": fr["axis_confidence"],
            }
            fwd_b = fr["forward_bearing_deg"]
        frame_meta["facing_ref"] = facing_ref
        frame_meta["facing_query"] = fkey
        result["frame_meta"] = frame_meta

        if fwd_b is not None and pool:
            fn_list: list[dict[str, Any]] = []
            for cid, crc in pool.items():
                proj = project_in_frame(fwd_b, (my_r, my_c), crc, cell_size_m)
                cn = nodes.get(cid)
                d_m = round(
                    (((crc[0] - my_r) ** 2 + (crc[1] - my_c) ** 2) ** 0.5)
                    * cell_size_m,
                    1,
                )
                fn_list.append(
                    {
                        "neighbor": cid,
                        "name": getattr(cn, "name", None),
                        "category": getattr(cn, "class_name", None),
                        "distance_m": d_m,
                        "forward_m": proj["forward_m"],
                        "left_m": proj["left_m"],
                    }
                )
            fn_list.sort(key=lambda e: e["distance_m"])
            result["frame_neighbors"] = fn_list[:_GFC_FRAME_MAX]

    if node.geo:
        result["geo"] = list(node.geo)
    vf = ctx.view_frame_by_id.get(feature_id)
    if vf is not None:
        result["view_frame"] = {
            "forward_m": round(vf.forward_m, 1),
            "left_m": round(vf.left_m, 1),
            "range_m": round(vf.range_m, 1),
            "bearing_deg": round(vf.bearing_deg, 1),
            "quadrant": vf.quadrant,
        }
    if bucket_truncations:
        result["_truncated"] = {"relations": bucket_truncations}
    return result


_DIRECTION_WEDGES: list[tuple[float, float, str]] = [
    # (lower_deg_inclusive, upper_deg_exclusive, name)
    # Compass 0=N, 90=E, 180=S, 270=W. Wedge width 45 degrees.
    (337.5, 360.0, "north"),
    (0.0, 22.5, "north"),
    (22.5, 67.5, "northeast"),
    (67.5, 112.5, "east"),
    (112.5, 157.5, "southeast"),
    (157.5, 202.5, "south"),
    (202.5, 247.5, "southwest"),
    (247.5, 292.5, "west"),
    (292.5, 337.5, "northwest"),
]


def _bearing_to_direction(bearing_deg: float) -> str:
    """Snap a compass bearing in [0, 360) to an 8-point wedge name."""
    b = float(bearing_deg) % 360.0
    for lo, hi, name in _DIRECTION_WEDGES:
        if lo <= b < hi:
            return name
    return "north"


def _centroid_bearing_deg(src: tuple[float, float], tgt: tuple[float, float]) -> float:
    """Compass bearing from src to tgt in degrees. N=0, E=90, S=180, W=270.

    Mirrors the on-the-fly fallback in ``get_feature_context`` so the value
    matches what the reasoner sees under ``related[].direction`` and what the
    builder writes onto ``SpatialEdge.centroid_direction``.
    """
    sr, sc = float(src[0]), float(src[1])
    tr, tc = float(tgt[0]), float(tgt[1])
    dr = tr - sr
    dc = tc - sc
    if abs(dr) < 1e-9 and abs(dc) < 1e-9:
        return 0.0
    angle_rad = math.atan2(-dr, dc)  # math convention, +y up = -dr
    return round((90.0 - math.degrees(angle_rad)) % 360.0, 1)


def _stamp_anchor_relation(
    entry: dict[str, Any],
    anchor_centroid: tuple[float, float] | None,
    cand_centroid: tuple[float, float] | None,
    cell_size_m: float,
) -> None:
    """Ensure ``entry`` carries ``distance_m`` + ``bearing_deg`` +
    ``cardinal_direction`` for an anchored search hit.

    The candidate paths inside ``search_features`` already stamp
    ``distance_m`` and (sometimes) ``direction`` from edge / proximity
    metadata; this helper fills the bearing and the cardinal-name alias
    consistently across all three paths so the reasoner always reads the
    same primitive shape.
    """
    if anchor_centroid is None or cand_centroid is None:
        return
    try:
        sr, sc = float(anchor_centroid[0]), float(anchor_centroid[1])
        tr, tc = float(cand_centroid[0]), float(cand_centroid[1])
    except (TypeError, ValueError, IndexError):
        return
    if entry.get("distance_m") is None:
        dr = tr - sr
        dc = tc - sc
        entry["distance_m"] = round(((dr * dr + dc * dc) ** 0.5) * cell_size_m, 1)
    bearing = _centroid_bearing_deg((sr, sc), (tr, tc))
    entry["bearing_deg"] = bearing
    cardinal = entry.get("direction") or _bearing_to_direction(bearing)
    entry["cardinal_direction"] = cardinal


# For grouping neighbours into "same short-side". When the short-side
# direction is "east", neighbours whose centroid_direction is "east",
# "northeast", or "southeast" count as on that side. This expands the
# narrow short-side wedge to a half-plane so that neighbours with
# slightly off-axis bearings still register.
_DIRECTION_GROUP_FOR_WEDGE: dict[str, set[str]] = {
    "north": {"north", "northeast", "northwest"},
    "south": {"south", "southeast", "southwest"},
    "east": {"east", "northeast", "southeast"},
    "west": {"west", "northwest", "southwest"},
    "northeast": {"northeast", "north", "east"},
    "northwest": {"northwest", "north", "west"},
    "southeast": {"southeast", "south", "east"},
    "southwest": {"southwest", "south", "west"},
}


def _orientation_matches(
    angle: float | None,
    confidence: float,
    orient_min: float | None,
    orient_max: float | None,
    min_confidence: float | None,
) -> bool:
    """Check if a feature's orientation passes the filter.

    When orient_min > orient_max, wraps around the 0/180 boundary
    (e.g. min=160, max=20 matches north-south features near 0/180).
    """
    if min_confidence is not None and confidence < min_confidence:
        return False
    if orient_min is None and orient_max is None:
        return True
    if angle is None:
        return False
    lo = orient_min if orient_min is not None else 0.0
    hi = orient_max if orient_max is not None else 180.0
    if lo <= hi:
        return lo <= angle <= hi
    # Wrapped range: [lo, 180) union [0, hi]
    return angle >= lo or angle <= hi


_VALID_RELATIONS = {
    "contains",
    "overlaps",
    "adjacent",
}

# Hierarchy: contains > overlaps > adjacent.
# Querying a weaker tier includes all stronger tiers.
_RELATION_INCLUDES: dict[str, set[str]] = {
    "adjacent": {"adjacent", "overlaps", "contains"},
    "overlaps": {"overlaps", "contains"},
    "contains": {"contains"},
}


def _classify_crossing(frac: float) -> str:
    """Classify crossing quality from overlap_fraction."""
    if frac > 0.3:
        return "full"
    elif frac > 0.05:
        return "partial"
    return "incidental"


_DIRECTION_GROUPS: dict[str, set[str]] = {
    "north": {"north", "northeast", "northwest"},
    "south": {"south", "southeast", "southwest"},
    "east": {"east", "northeast", "southeast"},
    "west": {"west", "northwest", "southwest"},
}


# ---------------------------------------------------------------------------
# Tool schemas (Anthropic format — graph exploration tools)
# ---------------------------------------------------------------------------
TOOL_SCHEMAS: list[dict[str, Any]] = [
    # `get_graph_summary` is deliberately NOT exposed as a callable tool.
    # The tile overview is injected into the resolver's system prompt once, so
    # every clause already starts with that context. A tool call for it
    # would be wasted budget.
    {
        "name": "search_features",
        "description": (
            "Search and filter the world-state surface (map prior plus "
            "in-flight detections; every result carries provenance_state: "
            "prior, prior_confirmed, or runtime). All parameters are optional "
            "and compose with AND logic — only features matching ALL provided "
            "criteria are returned. Provide at least one filter. Supports text "
            "search, category, orientation, size, spatial relationship, and "
            "provenance filters in any combination."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Text search across name and OSM tags. "
                        "All tokens must appear in the feature's metadata."
                    ),
                },
                "category": {
                    "type": "string",
                    "enum": [
                        "roads",
                        "water",
                        "buildings",
                        "pois",
                        "landuse",
                        "natural",
                        "leisure",
                        "parking",
                        "man_made",
                    ],
                    "description": "Restrict to one feature category.",
                },
                "provenance_filter": {
                    "type": "string",
                    "enum": ["prior", "prior_confirmed", "runtime"],
                    "description": (
                        "Restrict by provenance: prior (from the map), "
                        "runtime (detected in flight, no map match), or "
                        "prior_confirmed (a map feature an in-flight "
                        "detection has confirmed). Omit to span all three."
                    ),
                },
                "orientation_min": {
                    "type": "number",
                    "description": (
                        "Minimum orientation in degrees [0-180]. "
                        "0=north-south, 90=east-west. "
                        "If min > max, wraps around 0/180 boundary "
                        "(e.g. min=160, max=20 matches north-south features)."
                    ),
                },
                "orientation_max": {
                    "type": "number",
                    "description": "Maximum orientation in degrees [0-180].",
                },
                "min_orientation_confidence": {
                    "type": "number",
                    "description": (
                        "Minimum orientation confidence [0-1]. "
                        "Use 0.3+ to filter to directional/linear features."
                    ),
                },
                "min_cell_count": {
                    "type": "integer",
                    "description": "Minimum feature size in cells.",
                },
                "max_cell_count": {
                    "type": "integer",
                    "description": "Maximum feature size in cells.",
                },
                "anchor_feature_id": {
                    "oneOf": [
                        {"type": "string", "minLength": 1},
                        {
                            "type": "array",
                            "minItems": 1,
                            "items": {"type": "string", "minLength": 1},
                        },
                    ],
                    "description": (
                        "Feature ID (or list of feature IDs) to use as "
                        "spatial anchor(s). Enables relation, direction, "
                        "and radius_m filters. With a list, the filter "
                        "ANDs across every anchor — candidates must "
                        "satisfy the requested spatial constraint against "
                        "EVERY anchor in the list. Example: "
                        "``anchor_feature_id=[road_A_id, road_B_id], "
                        "relation='adjacent'`` returns buildings adjacent "
                        "to BOTH roads in a single call. Multi-anchor rows "
                        "additionally carry "
                        "``distance_m_by_anchor`` / "
                        "``bearing_deg_by_anchor`` / "
                        "``cardinal_direction_by_anchor`` keyed by anchor id."
                    ),
                },
                "relation": {
                    "type": "string",
                    "enum": ["contains", "overlaps", "adjacent"],
                    "description": (
                        "Spatial relationship to anchor. Hierarchy-aware: "
                        "adjacent includes overlaps and contains."
                    ),
                },
                "direction": {
                    "type": "string",
                    "enum": [
                        "north",
                        "south",
                        "east",
                        "west",
                        "northeast",
                        "southeast",
                        "southwest",
                        "northwest",
                    ],
                    "description": (
                        "Direction from anchor. Broad cardinals match "
                        "subcardinals (e.g. 'south' matches southeast too)."
                    ),
                },
                "radius_m": {
                    "type": "number",
                    "description": (
                        "Maximum distance from anchor in meters. "
                        "Only used with anchor_feature_id."
                    ),
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_feature_context",
        "description": (
            "Get one feature's metadata and its spatial relations to other "
            "features. The default call returns ONLY canonical relations "
            "(contains / overlaps / adjacent) bucketed under `relations.*` "
            "alongside the feature's centroid, bbox, orientation, and tags. "
            "These are the cheap, bounded set. Three opt-in modes expose "
            "more: pass `within_m` to get distance-sorted proximity neighbours "
            "(capped by `within_top_k`, optionally filtered by category); "
            "pass `related_to=['<id-or-name>', ...]` to look up this "
            "feature's relation to specific named features; pass "
            "`include_short_side_neighbors=true` only for 'across from X' "
            "intents on oriented features. Pass `frame_facing` (a feature "
            "id, a feature name, or a cardinal word) to fold the scene into "
            "this feature's frame: every nearby feature gets signed "
            "`forward_m` / `left_m` in that frame plus a `frame_meta` tag "
            "stating the resolved frame-of-reference. Read "
            "`frame_meta.frame_of_reference` before trusting any side or "
            "order. If the result exceeds the tool size cap, you will "
            "receive a truncation summary with a hint to narrow the query."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "feature_id": {
                    "type": "string",
                    "description": "Feature ID (e.g. 'roads_5', 'water_0').",
                },
                "include_relations": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["contains", "overlaps", "adjacent"],
                    },
                    "description": (
                        "Subset of canonical relations to include in the "
                        "`relations` bucket. Default: all three."
                    ),
                },
                "within_m": {
                    "type": "number",
                    "description": (
                        "Opt-in proximity radius in metres. Without this, NO "
                        "proximity (centroid-distance) neighbours are returned. "
                        "Set this only when you need to enumerate nearby "
                        "neighbours that are not contained / overlapping / "
                        "adjacent. Example: within_m=80 with within_top_k=10."
                    ),
                },
                "within_top_k": {
                    "type": "integer",
                    "description": (
                        "Maximum proximity entries returned, sorted by "
                        "distance ascending. Default 20."
                    ),
                },
                "within_categories": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional category filter for the proximity list "
                        "(case-insensitive match against neighbour "
                        "class_name). Only applies when `within_m` is set."
                    ),
                },
                "related_to": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Look up this feature's relation to each named "
                        "feature. Each entry is tried as a feature_id first, "
                        "then falls back to a case-insensitive name match. "
                        "The response includes a `related` dict keyed by the "
                        "original query; misses return {error: 'not found'}."
                    ),
                },
                "related_to_radius_m": {
                    "type": "number",
                    "description": (
                        "Bound the fallback name-search radius in metres "
                        "when `related_to` entries are not direct ids. "
                        "Default 200, cap 500."
                    ),
                },
                "include_short_side_neighbors": {
                    "type": "boolean",
                    "description": (
                        "When true and the feature is oriented, include a "
                        "`short_side_neighbors` dict that buckets neighbours "
                        "by which short-side wedge they fall on. Useful for "
                        "'across from X' / 'opposite X' phrasings."
                    ),
                },
                "frame_facing": {
                    "type": "string",
                    "description": (
                        "Fold the scene into this feature's frame. Value is "
                        "a feature id, a feature name, or a cardinal word "
                        "(north/east/...) that defines 'forward'. Returns "
                        "`frame_meta` (resolved frame_of_reference: relative "
                        "| intrinsic | absolute | underdetermined, plus the "
                        "forward bearing) and `frame_neighbors` (each nearby "
                        "feature's signed forward_m / left_m in that frame). "
                        "It does not label side, order, or betweenness — "
                        "derive those from the numbers. With no facing the "
                        "feature's own axis is used (intrinsic) when it is "
                        "oriented, else the frame is underdetermined and no "
                        "neighbours are projected."
                    ),
                },
            },
            "required": ["feature_id"],
        },
    },
]

# Graph tool names used by the agent loop to dispatch
GRAPH_TOOL_NAMES: set[str] = {s["name"] for s in TOOL_SCHEMAS}

# OpenAI function-calling format for graph tools
OPENAI_GRAPH_TOOLS: list[dict] = [_anthropic_to_openai(s) for s in TOOL_SCHEMAS]

# Think and submit tools (OpenAI format, used by agent loop)
THINK_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "think",
        "description": "Record a reasoning step. Returns the thought unchanged.",
        "parameters": {
            "type": "object",
            "properties": {
                "thought": {
                    "type": "string",
                    "description": "Your reasoning.",
                },
            },
            "required": ["thought"],
            "additionalProperties": False,
        },
    },
}

SUBMIT_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "submit",
        "description": (
            "Submit your final belief map. Set terrain_weights for target "
            "affinity (how likely is the target on each terrain type?), then "
            "define spatial layers to focus the search area. Use resolved "
            "feature names from graph tools."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "terrain_weights": {
                    "type": "object",
                    "properties": {
                        "open": {"type": "number"},
                        "road": {"type": "number"},
                        "building": {"type": "number"},
                        "water": {"type": "number"},
                    },
                    "required": ["open", "road", "building", "water"],
                    "additionalProperties": False,
                    "description": (
                        "Terrain affinity weights (0.01-1.0). How likely is "
                        "this target on each terrain type? Applied as the "
                        "baseline canvas before spatial layers multiply onto it."
                    ),
                },
                "layers": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "source": {
                                "type": "string",
                                "description": (
                                    "feature:<display_name>, "
                                    "class:<scene_label>, "
                                    "features:<key=value[,key=value]> "
                                    "(keys: ids, category, query — union of "
                                    "matching features), "
                                    "point:<lat>,<lon>, "
                                    "line:lat=<value> or line:lon=<value>, "
                                    "or uniform."
                                ),
                            },
                            "transforms": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": (
                                    "Colon-separated transform strings "
                                    "applied sequentially. Empty array "
                                    "for bare source. Ops: interior "
                                    "(paint inside the source) and "
                                    "exterior (paint a halo outside)."
                                ),
                            },
                            "weight": {
                                "type": "number",
                                "description": (
                                    "Multiplier applied inside the mask. "
                                    "1.0 = no effect (don't use). "
                                    ">1.0 = boost (2.0 = 2× more likely). "
                                    "<1.0 = suppress (0.5 = half as likely)."
                                ),
                            },
                        },
                        "required": ["source"],
                        "additionalProperties": False,
                    },
                },
                "reasoning": {
                    "type": "string",
                    "description": (
                        "Summarize your spatial reasoning: what features "
                        "anchor the search, why you chose these transforms "
                        "and weights, and why this layout matches the "
                        "instruction. This is read by a grader that "
                        "compares your spec against other agents."
                    ),
                },
                "alpha": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "description": (
                        "Your self-rated plausibility that this spec "
                        "correctly locates the target, in [0,1]. Use 1.0 "
                        "when the instruction uniquely determines the "
                        "spec and all anchoring features resolved "
                        "cleanly. Use 0.1-0.3 when anchors were weak or "
                        "the instruction was ambiguous. This is the "
                        "α_{n,i} in the mixture likelihood."
                    ),
                },
            },
            "required": ["terrain_weights", "layers", "reasoning", "alpha"],
            "additionalProperties": False,
        },
    },
}

# Combined tool list for the agent loop
ALL_TOOLS: list[dict] = OPENAI_GRAPH_TOOLS + [THINK_TOOL, SUBMIT_TOOL]


# Per-tool hint shown in truncation summaries when a tool result exceeds
# ``_DISPATCH_MAX_CHARS``. Hints are tool-specific so the model can re-call with
# the correct levers; future regressions surface as a logged truncation summary
# instead of a vLLM 400 (the prior failure mode on dense tiles like
# ``birmingham_block_3::0#326``, where ``get_feature_context`` returned 2.1 MB).
_DISPATCH_MAX_CHARS = 16384

# Tools whose result is stable for one compile pass. At preflight (the
# dominant path) the world-state graph is the prebake seed and these read
# it deterministically; the per-pass ToolContext keys the memo.
_CACHEABLE_TOOLS: frozenset[str] = frozenset({"search_features", "get_feature_context"})

_TOOL_TRUNCATION_HINTS: dict[str, str] = {
    "get_feature_context": (
        "Re-call without within_m, narrow include_relations to a single bucket "
        "(e.g. ['contains']), drop frame_facing or pair it with a narrower "
        "related_to set, or query specific neighbours via "
        "related_to=['<id-or-name>']."
    ),
    "search_features": (
        "Tighten the query (add category, raise min_cell_count, narrow "
        "radius_m, or set provenance_filter) so the result set drops "
        "below the cap."
    ),
}


# ---------------------------------------------------------------------------
# Tool-output formatting
# ---------------------------------------------------------------------------
# Spatial primitives (centroid, bbox, orientation) come before nested arrays
# (relations, proximity) so the model reads the high-signal fields before
# wading into bucketed lists. Inner-bucket truncation is surfaced as a
# ``_truncated`` field; re-emitted entities carry ``_seen_at_turn`` so the
# reasoner can detect "I already queried this." JSON serialises compactly.

_TOOL_SCHEMA_HINTS: dict[str, str] = {
    "get_feature_context": (
        "id, name, category, source_tier, centroid, bbox, orientation, "
        "long_axis_bearing, long_axis_direction, short_side_bearings, "
        "short_side_directions, tags, relations{contains,overlaps,adjacent}, "
        "proximity[], related{}, short_side_neighbors{}, "
        "frame_meta{frame_of_reference,forward_bearing_deg}, "
        "frame_neighbors[{neighbor,forward_m,left_m}], geo, view_frame"
    ),
    "search_features": (
        "list[{id, category, cell_count, provenance_state, name?, geo?, "
        "source_tier?, object_type?, sam_label?}]"
    ),
}


# Per-tool key order for the reorder pass. Unknown tools fall back to the
# generic primitives-first heuristic in ``_reorder_dict``. The pseudo-key
# ``_search_feature`` applies to *items* inside ``search_features``'
# list result.
_TOOL_KEY_ORDER: dict[str, tuple[str, ...]] = {
    "get_feature_context": (
        "id",
        "name",
        "category",
        "source_tier",
        "matched_prebake_id",
        "cell_count",
        "centroid",
        "bbox",
        "geo",
        "orientation",
        "orientation_confidence",
        "long_axis_bearing",
        "long_axis_direction",
        "short_side_bearings",
        "short_side_directions",
        "frame_meta",
        "frame_neighbors",
        "view_frame",
        "tags",
        "relations",
        "proximity",
        "related",
        "short_side_neighbors",
        "_seen_at_turn",
        "_truncated",
    ),
    "_search_feature": (
        "id",
        "category",
        "name",
        "cell_count",
        "distance_m",
        "bearing_deg",
        "cardinal_direction",
        "direction",
        "distance_m_by_anchor",
        "bearing_deg_by_anchor",
        "cardinal_direction_by_anchor",
        "geo",
        "source_tier",
        "object_type",
        "_seen_at_turn",
    ),
}


def _get_dispatch_state(ctx: ToolContext) -> dict[str, Any]:
    """Per-ctx state for turn tracking and the seen-entity registry.

    Attached as a non-field attribute on the ToolContext instance so the
    state lifetime matches the ctx (a fresh ctx is built per compile()
    call).
    """
    state = getattr(ctx, "_dispatch_state", None)
    if state is None:
        state = {"turn": 0, "seen": {}}
        try:
            object.__setattr__(ctx, "_dispatch_state", state)
        except (AttributeError, TypeError):
            return state
    return state


def _reorder_dict(d: dict[str, Any], order: tuple[str, ...] | None) -> dict[str, Any]:
    """Reorder a dict per ``order``; unknown keys keep insertion order at end.

    With no order given, falls back to "primitives first, dicts next, lists
    last." Preserves Python's dict insertion-order contract so the JSON
    serializer emits keys in the chosen order — short primitives before
    arrays reduce forgetting in the model's read pass.
    """
    if not isinstance(d, dict):
        return d
    if order is None:
        prim: list[tuple[str, Any]] = []
        deep_d: list[tuple[str, Any]] = []
        deep_l: list[tuple[str, Any]] = []
        for k, v in d.items():
            if isinstance(v, list):
                deep_l.append((k, v))
            elif isinstance(v, dict):
                deep_d.append((k, v))
            else:
                prim.append((k, v))
        return dict(prim + deep_d + deep_l)
    out: dict[str, Any] = {}
    seen_keys: set[str] = set()
    for k in order:
        if k in d:
            out[k] = d[k]
            seen_keys.add(k)
    for k, v in d.items():
        if k not in seen_keys:
            out[k] = v
    return out


def _collect_ids(result: Any, out: list[str]) -> None:
    """Walk a tool result and collect IDs likely to be re-queried.

    Treats ``id``, ``neighbor``, ``neighbor_id`` as primary entity keys, plus
    every string in a ``feature_ids`` list. Feeds the seen-at-turn registry.
    """
    if isinstance(result, dict):
        for k, v in result.items():
            if k in ("id", "neighbor", "neighbor_id") and isinstance(v, str):
                out.append(v)
            elif k == "feature_ids" and isinstance(v, list):
                for fid in v:
                    if isinstance(fid, str):
                        out.append(fid)
            else:
                _collect_ids(v, out)
    elif isinstance(result, list):
        for item in result:
            _collect_ids(item, out)


def _tag_seen(result: Any, seen: dict[str, int]) -> None:
    """Annotate dicts whose ``id`` is in ``seen`` with ``_seen_at_turn``.

    Tags only entity-bearing dicts (those carrying an ``id`` key); the result
    envelope itself is not tagged.
    """
    if isinstance(result, dict):
        fid = result.get("id")
        if isinstance(fid, str) and fid in seen:
            result["_seen_at_turn"] = seen[fid]
        for v in result.values():
            _tag_seen(v, seen)
    elif isinstance(result, list):
        for item in result:
            _tag_seen(item, seen)


def _format_tool_result(name: str, result: Any, ctx: ToolContext) -> Any:
    """Reorder dict keys and tag previously-seen entities."""
    if not isinstance(result, (dict, list)):
        return result

    state = _get_dispatch_state(ctx)
    seen: dict[str, int] = state["seen"]
    current_turn: int = int(state.get("turn", 0))

    # Tag entities seen in prior turns *before* recording this turn's IDs,
    # so the first appearance of an entity is not self-tagged.
    _tag_seen(result, dict(seen))

    new_ids: list[str] = []
    _collect_ids(result, new_ids)
    for fid in new_ids:
        if fid not in seen:
            seen[fid] = current_turn

    if isinstance(result, dict):
        return _reorder_dict(result, _TOOL_KEY_ORDER.get(name))
    item_order: tuple[str, ...] | None = None
    if name == "search_features":
        item_order = _TOOL_KEY_ORDER.get("_search_feature")
    return [
        _reorder_dict(item, item_order) if isinstance(item, dict) else item
        for item in result
    ]


def _summarise_truncation(name: str, args: dict, payload_size: int) -> dict:
    summary: dict[str, Any] = {
        "truncated": True,
        "tool": name,
        "actual_size": payload_size,
        "returned_size": 0,
        "limit": _DISPATCH_MAX_CHARS,
        "hint": _TOOL_TRUNCATION_HINTS.get(
            name, "Narrow the query so the result fits within the limit."
        ),
    }
    schema_hint = _TOOL_SCHEMA_HINTS.get(name)
    if schema_hint:
        summary["schema_hint"] = schema_hint
    fid = args.get("feature_id") if isinstance(args, dict) else None
    if isinstance(fid, str):
        summary["feature_id"] = fid
    return summary


def dispatch_tool(ctx: ToolContext, name: str, args: dict) -> str:
    """Execute a graph tool by name. Returns a compact JSON string.

    Reorders the result (primitives before arrays, derived spatial fields
    before nested relations), tags re-emitted entities with ``_seen_at_turn``,
    and serialises compactly. Wraps every dispatch in a 16 KB char cap;
    oversize payloads are replaced with a structured truncation summary that
    names the tool, the actual serialised size, a schema hint, and a
    tool-specific recall hint so the model can re-call with narrower
    parameters.

    When ``ctx.tool_result_cache`` is set and ``name`` is in
    ``_CACHEABLE_TOOLS``, returns the cached byte sequence on hit. Cache
    misses store the final post-truncation string so cached and live
    calls are byte-identical.
    """
    state = _get_dispatch_state(ctx)
    state["turn"] = int(state.get("turn", 0)) + 1

    cache = ctx.tool_result_cache
    counters = ctx.tool_cache_counters
    cache_key: tuple[str, str, str] | None = None
    if cache is not None and name in _CACHEABLE_TOOLS and ctx.tile_name:
        try:
            args_key = _json.dumps(
                args or {}, sort_keys=True, separators=(",", ":"), default=str
            )
        except (TypeError, ValueError):
            args_key = None
        if args_key is not None:
            cache_key = (ctx.tile_name, name, args_key)
            hit = cache.get(cache_key)
            if hit is not None:
                if counters is not None:
                    counters["hits"] = int(counters.get("hits", 0)) + 1
                return hit
            if counters is not None:
                counters["misses"] = int(counters.get("misses", 0)) + 1

    result = _dispatch_tool_inner(ctx, name, args)
    result = _format_tool_result(name, result, ctx)

    separators = (",", ":")
    try:
        serialised = _json.dumps(result, default=str, separators=separators)
    except (TypeError, ValueError) as e:
        _log.error("dispatch_tool: serialise of %r failed: %s", name, e)
        err = {
            "truncated": True,
            "tool": name,
            "error": "result not JSON-serialisable",
            "hint": "Tool returned a non-serialisable object; report to maintainers.",
        }
        return _json.dumps(err, separators=separators)
    if len(serialised) > _DISPATCH_MAX_CHARS:
        _log.error(
            "dispatch_tool: %s returned %d chars (limit %d); replacing with truncation summary",
            name,
            len(serialised),
            _DISPATCH_MAX_CHARS,
        )
        summary = _summarise_truncation(name, args, len(serialised))
        serialised = _json.dumps(summary, default=str, separators=separators)
    if cache is not None and cache_key is not None:
        cache[cache_key] = serialised
    return serialised


def _dispatch_tool_inner(ctx: ToolContext, name: str, args: dict) -> Any:
    if name == "search_features":
        return search_features(
            ctx,
            query=args.get("query"),
            category=args.get("category"),
            orientation_min=args.get("orientation_min"),
            orientation_max=args.get("orientation_max"),
            min_orientation_confidence=args.get("min_orientation_confidence"),
            min_cell_count=args.get("min_cell_count"),
            max_cell_count=args.get("max_cell_count"),
            anchor_feature_id=args.get("anchor_feature_id"),
            relation=args.get("relation"),
            direction=args.get("direction"),
            radius_m=args.get("radius_m"),
            provenance_filter=args.get("provenance_filter"),
        )
    elif name == "get_feature_context":
        return get_feature_context(
            ctx,
            args["feature_id"],
            include_relations=args.get("include_relations"),
            within_m=args.get("within_m"),
            within_top_k=args.get("within_top_k"),
            within_categories=args.get("within_categories"),
            related_to=args.get("related_to"),
            related_to_radius_m=args.get("related_to_radius_m"),
            include_short_side_neighbors=args.get("include_short_side_neighbors"),
            frame_facing=args.get("frame_facing"),
        )
    else:
        return {"error": f"Unknown tool: {name}"}


# ---------------------------------------------------------------------------
# SAM 3.1 image-mode tool
# ---------------------------------------------------------------------------

# One process-wide lock around the SAM 3.1 model — the model is not thread
# safe and the resolver fan-out runs ~5 reasoners x ~3 clauses concurrently.
import threading as _threading  # noqa: E402

_SAM_RUN_LOCK = _threading.Lock()


def _run_sam_for_concept(ctx: ToolContext, concept: str) -> dict[str, Any]:
    """Run SAM 3.1 against the tile's satellite view for one noun phrase.

    Internal helper for the no-union fallback in
    ``parse_compile.compiler._build_per_reasoner_ctx``. Calls SAM 3.1
    once per concept, projects masks onto the belief grid, and upserts
    detections into ``ctx.graph`` as ``provenance="detected"``
    nodes tagged ``source_tier="sam_per_reasoner"``.

    Not exposed to the LLM. Stage-2 reasoners reach these detections
    through ``search_features`` / ``get_feature_context`` over the one
    world-state graph populated by the canonical concept union
    (``compiler._segment_union``); this function only runs when zero
    reasoners parsed cleanly and the union pass was skipped.

    A per-turn cache keyed on lowercased concept text dedupes calls
    across the resolver's parallel fan-out.
    """
    if (
        os.environ.get("SEARCH_PREFLIGHT_SAM_DISABLE") == "1"
        or os.environ.get("SEARCH_SAM_DISABLE") == "1"
    ):
        return {
            "error": (
                "pre-flight SAM disabled via "
                "SEARCH_PREFLIGHT_SAM_DISABLE=1 (or legacy "
                "SEARCH_SAM_DISABLE=1)"
            )
        }
    view = ctx.satellite_view
    if view is None:
        return {"error": "tile has no satellite view; SAM unavailable"}
    rgb = getattr(view, "rgb", None)
    if rgb is None:
        return {"error": "satellite view missing rgb"}
    concept = (concept or "").strip()
    if not concept:
        return {"error": "concept must be a non-empty noun phrase"}

    cache_key = concept.lower()
    cached = ctx._sam_turn_cache.get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    with _SAM_RUN_LOCK:
        cached = ctx._sam_turn_cache.get(cache_key)
        if cached is not None:
            return {**cached, "cached": True}

        try:
            from worlds.perception.sam3_1_client import segment_via_server as _sam_segment_call
        except Exception as e:  # pragma: no cover - import-time failure
            err = {"error": f"sam3_1_client unavailable: {e}"}
            ctx._sam_turn_cache[cache_key] = err
            return err

        try:
            detections = _sam_segment_call(rgb, [concept])
        except Exception as e:
            err = {"error": f"sam3 segment failed: {e}"}
            ctx._sam_turn_cache[cache_key] = err
            return err

        result = _ingest_sam_detections(ctx, view, concept, detections)
        ctx._sam_turn_cache[cache_key] = result
        return {**result, "cached": False}


def _runtime_class_for_concept(concept: str) -> str:
    """Class string assigned to a runtime node detected for ``concept``.

    Lowercase + strip + collapse whitespace. Preserves the modifier-
    bearing phrase the parser asked for so the world-state graph
    carries a modifier-prefixed compound and its bare head noun as
    distinct typed classes.
    """
    return " ".join((concept or "").strip().lower().split())


@dataclass
class _ProjectedEntry:
    """One SAM detection that survived projection. Carries the data the
    serial-fold phase needs to run parent-class merge + upsert without
    re-running the heavy ``project_*_to_grid`` step."""

    det: Any  # original SAM detection (for det.label, det.score, det.object_id)
    cls: str
    centroid: tuple[int, int]
    bbox: tuple[int, int, int, int]
    cell_count: int
    cells_hint: list[list[int]]
    prebake_id: str | None


@dataclass
class _ProjectedConcept:
    """Per-concept output of the parallel projection phase. Pure data —
    no references into the world-state graph so it's safe to build off
    the ingest thread."""

    concept: str
    entries: list[_ProjectedEntry]
    drop_reasons: dict[str, int]
    source: str
    upscale: Any
    rgb_shape: tuple[int, int] | None


def _project_concept_detections(
    view: object,
    *,
    cell_size_m: float,
    prebake_graph: ObjectGraph | None,
    concept: str,
    detections: list,
) -> _ProjectedConcept:
    """Project SAM detections to the belief grid and resolve the
    static-prebake IoU match. Reads only the SAM detections, the
    duck-typed ``view`` projectors, and ``prebake_graph`` (consulted for
    its prebake-provenance nodes only). Does not mutate the graph, so
    multiple concepts can run this in parallel without contention.

    The prebake-IoU match is deferred until after the per-detection
    projection loop and runs as a single batched numpy intersection
    on the survivors: one ``(K, N)`` matmul over every prebake
    candidate's rasterised footprint against the K SAM detections'
    grid masks.
    """

    # The view is duck-typed so this module stays CityNav-agnostic; the
    # bench-side ``SatelliteView`` exposes ``project_*_to_grid`` as bound
    # methods. Synthetic test views may stub them as no-ops or raise.
    source = getattr(view, "source", "palette")
    upscale = getattr(view, "upscale", None)
    project_pixel = getattr(view, "project_pixel_mask_to_grid", None)
    project_ply = getattr(view, "project_ply_mask_to_grid", None)
    # Coords-based PLY projector: skips the 26-megapixel ``np.where``
    # that dominated per-detection cost (~70ms each) when callers held
    # ``pixel_mask`` as a small bbox crop.
    project_ply_coords = getattr(view, "project_ply_coords_to_grid", None)

    # Resolve the satellite-view's full pixel shape so ``_full_frame`` can
    # rebuild a (Hp, Wp) mask from a bbox crop. Different view classes
    # expose this under different names (``rgb_shape`` was the original
    # contract; ``SatelliteView`` exposes ``pixel_shape`` as a property),
    # so try each name then fall back to inspecting ``view.rgb`` directly.
    # Without this, the projection raises ``ValueError`` and every
    # detection gets silently dropped at the ``except ValueError`` below.
    rgb_shape: tuple[int, int] | None = None
    for attr in ("rgb_shape", "pixel_shape"):
        v = getattr(view, attr, None)
        if v is not None and len(v) >= 2:
            rgb_shape = (int(v[0]), int(v[1]))
            break
    if rgb_shape is None:
        view_rgb = getattr(view, "rgb", None)
        if view_rgb is not None and getattr(view_rgb, "ndim", 0) >= 2:
            rgb_shape = (int(view_rgb.shape[0]), int(view_rgb.shape[1]))

    def _full_frame(det) -> np.ndarray:
        """SAM cache stores ``pixel_mask`` as the bbox crop. The
        in-process projectors below expect a full-frame absolute mask, so
        materialize one when the shapes disagree."""
        r0, c0, r1, c1 = det.pixel_bbox_rcrc
        crop_shape = (r1 - r0 + 1, c1 - c0 + 1)
        if det.pixel_mask.shape != crop_shape:
            return det.pixel_mask
        if rgb_shape is None:
            return det.pixel_mask
        full = np.zeros(rgb_shape, dtype=bool)
        full[r0 : r1 + 1, c0 : c1 + 1] = det.pixel_mask
        return full

    drop_reasons: dict[str, int] = {}
    entries: list[_ProjectedEntry] = []
    for det in detections:
        if source == "ply":
            if project_ply is None and project_ply_coords is None:
                drop_reasons["ply_projector_missing"] = (
                    drop_reasons.get("ply_projector_missing", 0) + 1
                )
                continue
            # Hot path: bbox-local ``np.where`` (small crop) +
            # offset to absolute coords. Avoids materialising a
            # full-frame 26MP mask only to scan it.
            r0, c0, r1, c1 = det.pixel_bbox_rcrc
            crop_shape = (r1 - r0 + 1, c1 - c0 + 1)
            if det.pixel_mask.shape == crop_shape and project_ply_coords is not None:
                rs_local, cs_local = np.where(det.pixel_mask)
                if rs_local.size == 0:
                    continue
                grid_mask = project_ply_coords(
                    rs_local + r0, cs_local + c0, cell_size_m
                )
            elif project_ply is not None:
                grid_mask = project_ply(_full_frame(det), cell_size_m)
            else:
                drop_reasons["ply_projector_missing"] = (
                    drop_reasons.get("ply_projector_missing", 0) + 1
                )
                continue
        elif upscale is not None and project_pixel is not None:
            try:
                grid_mask = project_pixel(_full_frame(det))
            except ValueError as e:
                drop_reasons["projection_shape_mismatch"] = (
                    drop_reasons.get("projection_shape_mismatch", 0) + 1
                )
                _log.debug(
                    "sam ingest dropped %s detection (object_id=%s) on projection: %s",
                    concept,
                    getattr(det, "object_id", "?"),
                    e,
                )
                continue
        else:
            drop_reasons["no_projector"] = drop_reasons.get("no_projector", 0) + 1
            continue
        if grid_mask is None or not grid_mask.any():
            continue
        rs, cs = np.where(grid_mask)
        cls = _runtime_class_for_concept(concept)
        centroid = (int(rs.mean()), int(cs.mean()))
        bbox = (int(rs.min()), int(cs.min()), int(rs.max()), int(cs.max()))
        cell_count = int(rs.size)
        cells_hint = [[int(r), int(c)] for r, c in zip(rs.tolist(), cs.tolist())]
        entries.append(
            _ProjectedEntry(
                det=det,
                cls=cls,
                centroid=centroid,
                bbox=bbox,
                cell_count=cell_count,
                cells_hint=cells_hint,
                prebake_id=None,  # filled below in one batched pass
            )
        )

    if entries and prebake_graph is not None:
        _batch_resolve_prebake_iou(
            entries, prebake_graph, iou_threshold=0.5, concept=concept
        )

    return _ProjectedConcept(
        concept=concept,
        entries=entries,
        drop_reasons=drop_reasons,
        source=source,
        upscale=upscale,
        rgb_shape=rgb_shape,
    )


def _batch_resolve_prebake_iou(
    entries: list,
    prebake_graph: ObjectGraph,
    *,
    iou_threshold: float,
    concept: str,
) -> None:
    """Resolve ``entry.prebake_id`` for every entry in one batched pass.

    Replaces a per-detection :func:`find_prebake_overlap_iou` call (which
    rebuilt a Python set per node per detection) with:

      1. one class-bucket scan over ``prebake_graph.nodes`` per concept
      2. per-detection bbox prefilter against the bucket's bbox array
      3. a single numpy AND between the detection's grid-mask and the
         bucketed prebake mask matrix for the surviving candidates

    Reads ``_M_buf`` from the runtime mask cache when available (the
    masks are already rasterised there) — falls back to filled-bbox
    masks otherwise so tests without a populated cache still match the
    legacy behaviour.

    Geometric overlap is the only gate. The SAM open-vocab class and
    the prebake CityRefer category describe the same physical object
    at different granularities (e.g. SAM emits "gray roof" or "red
    wall" while CityRefer labels the structure as "building"), so a
    class-string filter rejected too many geometrically-valid
    attributions.
    """
    from worlds.sws.graph.mask_cache import get_mask_cache

    if not entries:
        return

    # Collect every prebake node. Class strings are not compared;
    # geometric intersection above the IoU thresholds is the only
    # evidence the matcher needs.
    candidate_fids: list[str] = []
    candidate_bboxes: list[tuple[int, int, int, int]] = []
    candidate_cell_counts: list[int] = []
    for fid, node in prebake_graph.nodes.items():
        if node.provenance != "prebaked":
            continue
        if node.bbox is None or node.cell_count is None or node.cell_count == 0:
            continue
        candidate_fids.append(fid)
        candidate_bboxes.append(tuple(node.bbox))
        candidate_cell_counts.append(int(node.cell_count))
    if not candidate_fids:
        return

    cache = get_mask_cache(prebake_graph)
    cand_bboxes = np.asarray(candidate_bboxes, dtype=np.int32)
    cand_cell_counts = np.asarray(candidate_cell_counts, dtype=np.int64)
    cand_M = None
    if cache is not None:
        # Pull the cache rows for our candidates if they're indexed.
        idxs = [cache._fid_to_idx.get(fid) for fid in candidate_fids]
        if all(i is not None for i in idxs):
            cand_M = cache._M_buf[np.asarray(idxs, dtype=np.int64)]

    # Per detection: prefilter by bbox, AND-popcount against survivors.
    n_cand = len(candidate_fids)
    for entry in entries:
        det_rs = np.asarray([cell[0] for cell in entry.cells_hint], dtype=np.int64)
        det_cs = np.asarray([cell[1] for cell in entry.cells_hint], dtype=np.int64)
        if det_rs.size == 0:
            continue
        det_size = int(det_rs.size)
        det_rmin, det_cmin, det_rmax, det_cmax = entry.bbox
        # bbox-overlap mask: candidate bbox vs detection bbox.
        keep = (
            (cand_bboxes[:, 2] >= det_rmin)
            & (cand_bboxes[:, 0] <= det_rmax)
            & (cand_bboxes[:, 3] >= det_cmin)
            & (cand_bboxes[:, 1] <= det_cmax)
        )
        if not keep.any():
            continue
        kept_idx = np.flatnonzero(keep)
        # Compute intersection per surviving candidate.
        if cand_M is not None:
            # Cache path: dense uint8 masks already; gather the detection's
            # flat-index columns from the surviving candidate rows and sum
            # → that's |sam ∩ prebake| per candidate.
            flat_det_idx = det_rs * cache.W + det_cs
            inters = cand_M[kept_idx][:, flat_det_idx].sum(axis=1).astype(np.int64)
        else:
            # No cache path: build candidate cell sets from bbox once
            # (filled bbox = upper bound on the real footprint, matches
            # ``find_prebake_overlap_iou`` legacy behaviour).
            inters = np.zeros(kept_idx.size, dtype=np.int64)
            for j, ci in enumerate(kept_idx.tolist()):
                r0, c0, r1, c1 = cand_bboxes[ci]
                # detection cells inside this candidate's bbox
                hits = (det_rs >= r0) & (det_rs <= r1) & (det_cs >= c0) & (det_cs <= c1)
                inters[j] = int(hits.sum())
        if not (inters > 0).any():
            continue
        cand_sizes = cand_cell_counts[kept_idx]
        unions = det_size + cand_sizes - inters
        with np.errstate(divide="ignore", invalid="ignore"):
            ious = np.where(unions > 0, inters / unions, 0.0)
        best = int(np.argmax(ious))
        best_iou = float(ious[best])
        if best_iou >= iou_threshold:
            entry.prebake_id = candidate_fids[int(kept_idx[best])]


def _apply_projected_concept(
    ctx: ToolContext,
    projected: _ProjectedConcept,
    *,
    skip_index_augment: bool = False,
) -> dict[str, Any]:
    """Fold a Phase-1 ``_ProjectedConcept`` into the world-state graph.

    Builds ``MapObject`` nodes for each surviving detection, calls
    ``upsert_detected_batch``, reconciles the prebake-id, and refreshes
    the feature index. Reads/writes ``ctx.graph`` — must run
    single-threaded against any one graph.

    ``skip_index_augment=True`` defers the per-concept feature-index
    refresh to the caller. The union ingest in ``parse_compile.compiler``
    sets this so it can call :func:`_augment_index_with_detected` exactly
    once over the final cumulative graph state instead of O(concepts)
    times. Single-concept callers leave it ``False``.
    """
    from worlds.sws.graph.model import MapObject
    from worlds.sws.graph.runtime import upsert_detected_batch

    grid_shape = ctx.grid_shape
    concept = projected.concept
    drop_reasons = projected.drop_reasons

    nodes: list[MapObject] = []
    cells_hints: list[list[list[int]] | None] = []
    matched_pairs: list[tuple[str, str | None]] = []

    if not projected.entries:
        if drop_reasons:
            _log.info(
                "sam ingest concept=%r ingested %d detections, dropped %s "
                "(view source=%r upscale=%s pixel_shape=%s)",
                concept,
                0,
                dict(drop_reasons),
                projected.source,
                projected.upscale,
                projected.rgb_shape,
            )
        return {
            "concept": concept,
            "n_detections": 0,
            "feature_ids": [],
            "matched_prebake": [],
            "drop_reasons": dict(drop_reasons),
        }

    # Two paths per entry:
    #   1. ``entry.prebake_id`` is set and the prebake node is class-
    #      compatible → fold the SAM evidence onto the prebake node (no
    #      new ``detected_<N>``). Adds the SAM-derived attributes
    #      (label, score) to the prebake's ``semantic_attributes`` and
    #      bumps ``observation_count`` / ``last_seen_t``. The prebake's
    #      ``class_name`` and ``tags`` stay untouched so the bake remains
    #      the source-of-truth for bake-time facts.
    #   2. No prebake match → create a fresh ``detected_<N>`` MapObject
    #      and route it through ``upsert_detected_batch`` as before.
    # Folding keeps the agent's view of the world consistent: SAM
    # ``"white car"`` evidence lands on the matched ``cityref_<id>`` car
    # node, so a single feature_id carries both the precise prebake
    # geometry and the perception-derived colour attribute. Avoids
    # parallel ``cityref_<id>`` + ``detected_<N>`` shadows for the same
    # physical car.
    import time as _time

    now_t = _time.time()
    n_folded = 0
    folded_payload: list[dict[str, Any]] = []
    prebake_graph = ctx.graph
    for entry in projected.entries:
        det = entry.det
        prebake_node = (
            prebake_graph.nodes.get(entry.prebake_id)
            if (entry.prebake_id is not None and prebake_graph is not None)
            else None
        )
        if prebake_node is not None:
            # Fold-onto-prebake path.
            sam_bucket = prebake_node.semantic_attributes.setdefault("sam_label", {})
            sam_bucket[det.label] = int(sam_bucket.get(det.label, 0)) + 1
            score_bucket = prebake_node.semantic_attributes.setdefault(
                "sam_score_x1000", {}
            )
            score_key = f"{int(round(float(det.score) * 1000)):04d}"
            score_bucket[score_key] = int(score_bucket.get(score_key, 0)) + 1
            prebake_node.observation_count = int(prebake_node.observation_count) + 1
            prebake_node.last_seen_t = now_t
            if prebake_node.first_seen_t is None:
                prebake_node.first_seen_t = now_t
            prebake_node.confidence = max(
                float(prebake_node.confidence), float(det.score)
            )
            n_folded += 1
            folded_payload.append(
                {"sam_fid": prebake_node.id, "osm_fid": prebake_node.id}
            )
            continue
        node = MapObject(
            id=f"sam_pending_{det.object_id}",
            class_name=entry.cls,
            name=f"SAM-{det.label}-{det.object_id}",
            tags={
                "source_tier": "sam_per_reasoner",
                "sam_label": det.label,
                "sam_score": f"{det.score:.3f}",
                "sam_object_id": str(det.object_id),
            },
            centroid=entry.centroid,
            bbox=entry.bbox,
            cell_count=entry.cell_count,
            orientation=None,
            orientation_confidence=0.0,
            descriptors=[det.label.strip().lower()],
            provenance="detected",
            matched_prebake_id=None,
            confidence=float(det.score),
            semantic_attributes={"sam_label": {det.label: 1}},
        )
        nodes.append(node)
        cells_hints.append(entry.cells_hint)
        matched_pairs.append((node.name, None))

    if not nodes or ctx.graph is None:
        if drop_reasons:
            _log.info(
                "sam ingest concept=%r ingested %d detections, dropped %s "
                "(view source=%r upscale=%s pixel_shape=%s)",
                concept,
                0,
                dict(drop_reasons),
                projected.source,
                projected.upscale,
                projected.rgb_shape,
            )
        return {
            "concept": concept,
            "n_detections": 0,
            "feature_ids": [],
            "matched_prebake": [],
            "drop_reasons": dict(drop_reasons),
        }

    upsert_stats: dict[str, int] = {}
    inserted_ids = upsert_detected_batch(
        ctx.graph,
        nodes,
        dedup_radius_m=3.0,
        embedding_sim_thresh=None,
        grid_shape=grid_shape,
        cells_hints=cells_hints,
        out_stats=upsert_stats,
    )
    # The fold path above moved every entry with a prebake match onto
    # the prebake node directly, so ``inserted_ids`` only contains fresh
    # detected nodes whose ``matched_prebake_id`` was already ``None``
    # in the constructor — no reconciliation pass needed.

    # Refresh the resolver's feature index so the new fids surface in
    # downstream search_features / get_feature_context calls this turn.
    # Hoisted out of the per-concept loop by the union ingest caller so
    # the O(N_nodes) scan runs once over the final cumulative graph
    # instead of once per concept.
    if not skip_index_augment:
        _augment_index_with_detected(ctx._feature_index, ctx.graph)

    matched_payload = list(folded_payload)

    if drop_reasons:
        _log.info(
            "sam ingest concept=%r ingested %d detections, dropped %s "
            "(view source=%r upscale=%s pixel_shape=%s)",
            concept,
            len(inserted_ids),
            dict(drop_reasons),
            projected.source,
            projected.upscale,
            projected.rgb_shape,
        )

    n_inserted = int(upsert_stats.get("n_inserted", 0))
    n_deduped = int(upsert_stats.get("n_deduped", 0))
    n_submitted = int(upsert_stats.get("n_submitted", 0))

    return {
        "concept": concept,
        "n_detections": len(inserted_ids) + n_folded,
        "feature_ids": list(inserted_ids),
        "matched_prebake": matched_payload,
        "drop_reasons": dict(drop_reasons),
        "n_submitted": n_submitted + n_folded,
        "n_inserted": n_inserted,
        "n_deduped": n_deduped,
        "n_folded_onto_prebake": n_folded,
    }


def _ingest_sam_detections(
    ctx: ToolContext,
    view: object,
    concept: str,
    detections: list,
) -> dict[str, Any]:
    """Project SAM detections to the belief grid, upsert into the
    world-state graph, and re-augment the feature index. Returns the
    per-concept ingest payload.

    Thin wrapper around :func:`_project_concept_detections` +
    :func:`_apply_projected_concept`. Single-threaded callers get the
    direct path. The union ingest in ``parse_compile.compiler`` calls
    the two halves directly so projection can fan out across concept
    threads.
    """
    if not detections:
        return {
            "concept": concept,
            "n_detections": 0,
            "feature_ids": [],
            "matched_prebake": [],
        }
    projected = _project_concept_detections(
        view,
        cell_size_m=float(ctx.cell_size_m),
        prebake_graph=ctx.graph,
        concept=concept,
        detections=detections,
    )
    # No-union resolver fallback (fires only when the union pre-segment
    # was skipped, e.g. zero reasoners parsed cleanly). Projection above
    # is CPU and reads only prebake nodes; route just the GPU upsert
    # (_apply_projected_concept) through the server so this off-canonical
    # path does not desync the resident session graph.
    return _apply_projected_concept(ctx, projected)
