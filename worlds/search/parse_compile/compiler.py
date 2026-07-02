"""Parse-first reasoning engine with N critic/reasoners.

Greedy dashboard writes (Layer 2 of the live-streaming work): when the
constructor is given a ``workdir`` (or ``SEARCH_COMPILE_WORKDIR`` is
set in the environment), the compiler writes intermediate artefacts as
soon as they exist instead of buffering until end-of-turn.

* After each parser returns its plan,
  ``<workdir>/h<i>/reasoners/h<i>.parse.json`` is written so the
  dashboard's per-reasoner concept chips appear seconds earlier.
* After the cross-reasoner concept union is computed,
  ``<workdir>/compile/union/segment_summary.json`` is written with
  ``unioned_concepts`` populated and ``per_concept_counts`` empty
  (``segment_status="disabled"``: no pre-flight SAM pass runs, so no
  detection counts are ever filled in).


Pipeline:

  Stage 1 (INTEL)
    For each of N reasoners spawn a (reasoner, critic) pair. The
    reasoner receives the intel packet (operator instruction + tile
    summary + abstract catalogue) and emits a rough plan + a list of
    visual classes for SAM to segment. The critic critiques or
    advances. Reasoners run in parallel; each pair has its own
    persistent context.

  Stage 1.5 (cross-reasoner concept union, string-dedup only)
    Every reasoner's Stage-1 ``sam_concepts`` list is unioned across
    reasoners and collapsed by a deterministic case-fold + whitespace
    normalisation into one canonical class set. No SAM call fires and
    the world-state ObjectGraph is not mutated here. The union string
    is forwarded to the runtime so the per-frame image-mode
    ``/segment`` calls in flight know which classes to segment;
    SAM inference and ObjectGraph ingest are flight-time only,
    per tour stop.

  Stage 2 (TOOLS + TOUR PLAN)
    Each reasoner receives the tools packet (tool descriptions + a
    summary of its prior plan). It iterates ``search_features`` /
    ``get_feature_context`` over the one provenance-tagged world-state
    graph until it commits ``done_querying``,
    then commits one structured-output call against
    ``submit_tour_plan`` carrying the resolved/unresolved bindings,
    the per-reasoner question forest, and the flat observations
    list. The reasoner cannot call SAM directly; pre-flight has no
    detections (the satellite tile is not segmented before takeoff).

  Broken filter (deterministic)
    ``tour_synth.is_reasoner_plan_broken`` drops any reasoner
    whose ``tour_plan_observations`` is empty or whose observations
    reference no question-tree leaves with a non-empty
    ``referent_fid``. Alive reasoners contribute observations to the
    tour synthesizer; broken ones contribute nothing.

  Tour synth + runtime
    The deterministic tour synthesizer deduplicates alive reasoners'
    observations and orders them by shortest-Hamiltonian-path. The
    runtime pilot (examiner + per-stop reasoner round) owns target-yes
    decisions against live perception evidence.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from worlds.search.parse_compile.race import wait_all_under_deadline, wait_first_m_under_deadline

import numpy as np

from worlds.sws.graph.model import ObjectGraph

from worlds.search.evidence import EvidenceItem
from worlds.search.io.atomic import atomic_write_json
from worlds.llm.http import CallCancelled
from worlds.search._stage import stage as net_meter_stage
from worlds.search.llm.tools import (
    ToolContext,
    _apply_projected_concept,
    _augment_index_with_detected,
    _project_concept_detections,
    _ProjectedConcept,
    _run_sam_for_concept,
    get_graph_summary,
)
from worlds.search.parse_compile.checkpoints import (
    CheckpointStore,
    normalize_resume_from,
    should_skip,
)
from worlds.search.parse_compile.concept_union import ConceptUnionResult
from worlds.search.parse_compile.reasoner_loop import (
    Stage1Output,
    Stage1Stub,
    run_stage1,
    run_stages_2_3,
)
from worlds.search.protocol import CompilerInput

log = logging.getLogger(__name__)


_DEFAULT_VLLM_BASE_URL = "http://127.0.0.1:8001/v1"
_DEFAULT_LLM_MODEL = os.environ.get("LLM_MODEL", "qwen36-35b-a3b")


# ---------------------------------------------------------------------------
# Tile summary (Stage 1 intel packet)
# ---------------------------------------------------------------------------


def _preflight_sam_disabled() -> bool:
    """Gate for every pre-flight (compile-time) SAM image-mode call.

    Returns ``True`` when either ``SEARCH_PREFLIGHT_SAM_DISABLE=1``
    (scoped gate, leaves the runtime per-frame video adapter intact)
    or ``SEARCH_SAM_DISABLE=1`` (legacy gate; also disabled all SAM
    paths it touched) is set. CityNav defaults the scoped gate on per
    paper-protocol fairness (the drone may not see the satellite tile
    before takeoff); other benchmarks leave it unset.
    """
    return (
        os.environ.get("SEARCH_PREFLIGHT_SAM_DISABLE") == "1"
        or os.environ.get("SEARCH_SAM_DISABLE") == "1"
    )


def _build_tile_summary(
    *,
    scene: list,
    grid_shape: tuple[int, int],
    inp_features: dict,
    tile_name: str | None,
    graph: object | None,
    cell_size_m: float,
) -> str:
    """Render a compact tile-structure summary for the Stage-1 packet.

    Two lines: grid shape + per-category named/total counts. The reasoner
    uses the category line to decide whether ``features:category=`` is a
    viable source for a reasoner; everything else (terrain mix,
    spatial-structure prose, crossings) was eating context for nothing.
    """
    ctx = ToolContext(
        scene=scene,
        grid_shape=grid_shape,
        features=inp_features,
        tile_name=tile_name,
        graph=graph,
        cell_size_m=cell_size_m,
    )
    summary = get_graph_summary(ctx)
    lines: list[str] = []
    lines.append(
        f"Tile: {summary['grid_size'][0]}x{summary['grid_size'][1]} cells, "
        f"{summary.get('cell_size_m', '?')}m each"
    )

    if ctx.graph is not None:
        cat_counts: dict[str, int] = {}
        named_counts: dict[str, int] = {}
        for node in ctx.graph.nodes.values():
            cls = str(getattr(node, "class_name", "") or "")
            if not cls:
                continue
            cat_counts[cls] = cat_counts.get(cls, 0) + 1
            if getattr(node, "name", None):
                named_counts[cls] = named_counts.get(cls, 0) + 1
        if cat_counts:
            ordered = sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            parts = [
                f"{cat}({named_counts.get(cat, 0)} named / {total} total)"
                for cat, total in ordered
            ]
            lines.append("Categories: " + ", ".join(parts))

    return "\n".join(lines)


def _render_evidence_brief(evidence_log: list | None, max_items: int = 8) -> str:
    """Compact multi-turn intel summary for the Stage-1 packet."""
    if not evidence_log:
        return ""
    now = time.time()
    items = list(evidence_log)[-max_items:]
    out: list[str] = []
    for ev in items:
        kind = getattr(ev, "kind", "text")
        tau = getattr(ev, "reference_time", now)
        age = max(0.0, now - float(tau))
        age_label = f"{int(age)}s ago" if age < 120 else f"{int(age // 60)}m ago"
        meta = getattr(ev, "metadata", {}) or {}
        source = meta.get("source", "?")
        raw = getattr(ev, "raw", "")
        if kind == "text":
            body = str(raw).strip()
        elif isinstance(raw, dict):
            body = (
                f"detection {raw.get('label', '?')!r} "
                f"confidence={raw.get('confidence', '?')}"
            )
        else:
            body = str(raw)
        if len(body) > 240:
            body = body[:237] + "..."
        out.append(f"- [{kind}:{source} {age_label}] {body}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Concept union helpers (cross-reasoner SAM dedup)
# ---------------------------------------------------------------------------


_NULL_CONCEPT_TOKENS = frozenset({"none", "null", "n/a", "na"})


def _is_null_token(s: str) -> bool:
    return s.strip().lower() in _NULL_CONCEPT_TOKENS


def _normalize_concept_phrase(s: str) -> str:
    """Lowercase, strip, and collapse internal whitespace.

    The case-fold normalization the union builder later assumes:
    case variants of the same phrase map to one canonical form.
    Collapsing internal whitespace handles double-spaced modifiers.
    """
    return " ".join((s or "").strip().lower().split())


def _extract_reasoner_discriminators(plan: dict) -> list[tuple[str, str]]:
    """Per-reasoner discriminator specs from the Stage-1 plan.

    Reads ``discriminators`` from the Stage-1 plan. Each entry is
    ``{"phrase": <as the operator wrote it>, "kind":
    "attribute"|"spatial"|"named"}``. Returns ``(phrase, kind)``
    tuples with whitespace-normalised phrases. ``kind`` is normalised
    to lowercase; unknown kinds fall through as ``"attribute"`` (the
    most permissive choice for the citation gate, which only reads
    ``phrase``). Entries with empty or null phrases are dropped.
    """
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for entry in plan.get("discriminators") or []:
        if isinstance(entry, dict):
            raw_phrase = entry.get("phrase")
            raw_kind = entry.get("kind") or "attribute"
        elif isinstance(entry, str):
            raw_phrase = entry
            raw_kind = "attribute"
        else:
            continue
        if not isinstance(raw_phrase, str) or _is_null_token(raw_phrase):
            continue
        phrase = " ".join(raw_phrase.split())
        if not phrase:
            continue
        kind = str(raw_kind).strip().lower()
        if kind not in ("attribute", "spatial", "named"):
            kind = "attribute"
        key = phrase.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((phrase, kind))
    return out


_MAX_DISCRIMINATORS_UNION = 16


def _build_discriminators_union(
    parseable: list[dict],
) -> list[dict]:
    """Union per-reasoner discriminators into a single list.

    Dedup is case-insensitive on the normalised phrase. When the
    same phrase appears across reasoners with different ``kind``
    tags, keep the first occurrence's kind (downstream consumers
    only require the phrase substring; the kind is metadata for
    future gates).
    """
    out: list[dict] = []
    seen: set[str] = set()
    for h in parseable:
        plan = h.get("parse_tree") or {}
        for phrase, kind in _extract_reasoner_discriminators(plan):
            key = phrase.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append({"phrase": phrase, "kind": kind})
            if len(out) >= _MAX_DISCRIMINATORS_UNION:
                return out
    return out


def _extract_reasoner_concepts(plan: dict) -> list[tuple[str, str]]:
    """Role-tagged SAM concept specs for one reasoner.

    Reads ``sam_concepts`` from the Stage-1 plan. Each entry is
    ``{"class": <phrase>, "role": "target"|"anchor"}``.
    Returns a list of ``(class_phrase, role)`` tuples. The class phrase is
    case-folded + whitespace-collapsed before being fed to SAM.

    Tolerates the legacy ``list[str]`` shape (treated as ``role="target"``)
    so on-disk checkpoints still load. Empty strings and placeholder
    tokens ``"none"`` / ``"null"`` / ``"n/a"`` are dropped. Entries
    are deduplicated by ``(class, role)``; first-occurrence order is
    preserved.
    """
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in plan.get("sam_concepts") or []:
        if isinstance(entry, dict):
            raw_class = entry.get("class")
            raw_role = entry.get("role") or "target"
        elif isinstance(entry, str):
            raw_class = entry
            raw_role = "target"
        else:
            continue
        if not isinstance(raw_class, str) or _is_null_token(raw_class):
            continue
        s = _normalize_concept_phrase(raw_class)
        if not s:
            continue
        role = str(raw_role).strip().lower()
        if role not in ("target", "anchor"):
            role = "target"
        key = (s, role)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


# ---------------------------------------------------------------------------
# Per-reasoner ToolContext + cross-reasoner SAM ingest
# ---------------------------------------------------------------------------


def _get_cap_n_iou_threshold() -> float | None:
    """Read ``SEARCH_CAP_N_IOU`` from env. ``None`` (or invalid) disables
    the cap-N merge step. Valid values are floats in ``(0, 1]``."""
    raw = os.environ.get("SEARCH_CAP_N_IOU", "").strip()
    if not raw:
        return None
    try:
        v = float(raw)
    except ValueError:
        log.warning("SEARCH_CAP_N_IOU=%r is not a float; cap-N disabled", raw)
        return None
    if not (0.0 < v <= 1.0):
        log.warning("SEARCH_CAP_N_IOU=%s outside (0, 1]; cap-N disabled", v)
        return None
    return v


def _cap_n_merge_within_class(
    graph,
    *,
    iou_threshold: float,
) -> dict[str, int]:
    """Greedy within-class merge of detection nodes by mask-IoU.

    For each class with > 1 detection node, computes pairwise IoU on the
    GPU-resident packed mask buffers, builds connected components from
    edges with ``IoU > iou_threshold``, picks the highest-confidence
    node in each cluster as the winner, and folds losers into it:
    observation_count sums, confidence becomes a count-weighted mean,
    evidence_refs union, mask becomes the union (in cells).

    Edges incident to losers redirect to the winner (or are dropped if
    they would become self-loops). The cache is updated to drop loser
    rows; ``cache._n`` is rebuilt as the count of surviving fids.

    Returns ``{'merges': n_clusters_merged, 'dropped': n_loser_nodes}``.
    """
    from worlds.sws.graph import get_mask_cache
    from worlds.sws.graph.edge_ops import gpu_pairwise_iou_high_pairs

    out_stats = {"merges": 0, "dropped": 0}
    if graph is None:
        return out_stats
    cache = get_mask_cache(graph)
    if cache is None:
        return out_stats

    # Bucket detection nodes by class.
    by_class: dict[str, list[tuple[str, int, float]]] = {}
    for fid, node in graph.nodes.items():
        if getattr(node, "provenance", None) != "detected":
            continue
        idx = cache._fid_to_idx.get(fid)
        if idx is None:
            continue
        cls = getattr(node, "class_name", None) or ""
        conf = float(getattr(node, "confidence", 0.0) or 0.0)
        by_class.setdefault(cls, []).append((fid, idx, conf))

    if not by_class:
        return out_stats

    # Build the merge plan: fid -> winner_fid mapping.
    merge_to: dict[str, str] = {}
    n_words = cache._n_packed_words

    for cls, items in by_class.items():
        if len(items) < 2:
            continue
        idxs = np.asarray([i for _, i, _ in items], dtype=np.int64)
        confs = np.asarray([c for _, _, c in items], dtype=np.float32)
        # Slice the packed buffer + bbox + cell_count for this class.
        M_pk_cls = cache._M_buf_pk_g[idxs]  # type: ignore[index]
        bboxes_cls = cache._bbox_buf_g[idxs]  # type: ignore[index]
        cell_counts_cls = cache._cell_counts_buf[idxs]
        pair_i, pair_j, _ious = gpu_pairwise_iou_high_pairs(
            M_pk_cls,
            cell_counts_cls,
            bboxes_cls,
            iou_threshold=iou_threshold,
            n_words=n_words,
        )
        if pair_i.size == 0:
            continue
        # Union-find within this class.
        parent = list(range(len(items)))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in zip(pair_i.tolist(), pair_j.tolist()):
            ra, rb = _find(a), _find(b)
            if ra == rb:
                continue
            # Higher-confidence side wins; tie-break: earlier index.
            if confs[ra] >= confs[rb]:
                parent[rb] = ra
            else:
                parent[ra] = rb

        # Resolve clusters and fill merge_to for every non-root member.
        cluster_winner: dict[int, int] = {}
        for k in range(len(items)):
            root = _find(k)
            cluster_winner.setdefault(root, root)
            if k != root:
                # Pick the higher-confidence between the current winner
                # and this candidate's root (already the cluster's max).
                pass  # winner already at root by construction
        for k in range(len(items)):
            root = _find(k)
            if k != root:
                fid_loser = items[k][0]
                fid_winner = items[root][0]
                merge_to[fid_loser] = fid_winner

    if not merge_to:
        return out_stats

    # Apply merges.
    for fid_loser, fid_winner in merge_to.items():
        winner = graph.nodes.get(fid_winner)
        loser = graph.nodes.get(fid_loser)
        if winner is None or loser is None:
            continue
        # Accumulate observations + evidence.
        wcount = int(getattr(winner, "observation_count", 1) or 1)
        lcount = int(getattr(loser, "observation_count", 1) or 1)
        if wcount + lcount > 0:
            wconf = float(getattr(winner, "confidence", 0.0) or 0.0)
            lconf = float(getattr(loser, "confidence", 0.0) or 0.0)
            winner.confidence = (wconf * wcount + lconf * lcount) / (wcount + lcount)
        winner.observation_count = wcount + lcount
        winner.last_seen_t = max(
            float(getattr(winner, "last_seen_t", 0.0) or 0.0),
            float(getattr(loser, "last_seen_t", 0.0) or 0.0),
        )
        if winner.first_seen_t is None or (
            loser.first_seen_t is not None and loser.first_seen_t < winner.first_seen_t
        ):
            winner.first_seen_t = loser.first_seen_t
        for ref in loser.evidence_refs or []:
            if ref not in winner.evidence_refs:
                winner.evidence_refs.append(ref)
        # Union the mask in the cache (in place, on host buffer; the
        # next gpu_M_view call will repack on read so we keep it
        # simple by syncing the affected row at the end).

    # Mutate the cache: drop loser rows, repack winner-mask unions.
    surviving_fids: list[str] = [fid for fid in cache.fids if fid not in merge_to]
    if len(surviving_fids) != len(cache.fids):
        # Rebuild the cache's host arrays in place: gather surviving
        # rows and union-mask the winners with their absorbed losers.
        old_fid_to_idx = dict(cache._fid_to_idx)
        old_M_buf = cache._M_buf
        old_Md_buf = cache._Md_buf
        old_centroids = cache._centroids_buf
        old_cell_counts = cache._cell_counts_buf
        old_bbox = cache._bbox_buf

        # Group losers by winner so we can union their masks once.
        winner_losers: dict[str, list[str]] = {}
        for loser_fid, winner_fid in merge_to.items():
            winner_losers.setdefault(winner_fid, []).append(loser_fid)

        new_idx_for: dict[str, int] = {fid: i for i, fid in enumerate(surviving_fids)}
        new_M = np.empty((cache._capacity, cache._hw), dtype=np.uint8)
        new_Md = np.empty((cache._capacity, cache._hw), dtype=np.uint8)
        new_cent = np.empty((cache._capacity, 2), dtype=np.float32)
        new_cnt = np.empty((cache._capacity,), dtype=np.int64)
        new_bbox = np.full((cache._capacity, 4), -1, dtype=np.int32)

        for new_idx, fid in enumerate(surviving_fids):
            old_idx = old_fid_to_idx[fid]
            row_M = old_M_buf[old_idx].copy()
            row_Md = old_Md_buf[old_idx].copy()
            cnt = int(old_cell_counts[old_idx])
            bbox = old_bbox[old_idx].copy()
            cent_r = float(old_centroids[old_idx, 0])
            cent_c = float(old_centroids[old_idx, 1])
            cent_total_w = cnt
            cent_r_acc = cent_r * cnt
            cent_c_acc = cent_c * cnt
            for loser_fid in winner_losers.get(fid, ()):  # union losers
                lidx = old_fid_to_idx.get(loser_fid)
                if lidx is None:
                    continue
                np.bitwise_or(row_M, old_M_buf[lidx], out=row_M)
                np.bitwise_or(row_Md, old_Md_buf[lidx], out=row_Md)
                lc = int(old_cell_counts[lidx])
                cent_total_w += lc
                cent_r_acc += float(old_centroids[lidx, 0]) * lc
                cent_c_acc += float(old_centroids[lidx, 1]) * lc
                lb = old_bbox[lidx]
                if lb[2] >= 0 and bbox[2] >= 0:
                    bbox[0] = min(int(bbox[0]), int(lb[0]))
                    bbox[1] = min(int(bbox[1]), int(lb[1]))
                    bbox[2] = max(int(bbox[2]), int(lb[2]))
                    bbox[3] = max(int(bbox[3]), int(lb[3]))
                elif lb[2] >= 0:
                    bbox = lb.copy()
            cnt_after = int(row_M.sum())
            new_M[new_idx] = row_M
            new_Md[new_idx] = row_Md
            new_cnt[new_idx] = cnt_after
            new_bbox[new_idx] = bbox
            if cent_total_w > 0:
                new_cent[new_idx, 0] = cent_r_acc / cent_total_w
                new_cent[new_idx, 1] = cent_c_acc / cent_total_w
            else:
                new_cent[new_idx, 0] = 0.0
                new_cent[new_idx, 1] = 0.0

        cache._M_buf = new_M
        cache._Md_buf = new_Md
        cache._centroids_buf = new_cent
        cache._cell_counts_buf = new_cnt
        cache._bbox_buf = new_bbox
        cache._n = len(surviving_fids)
        cache.fids = list(surviving_fids)
        cache._fid_to_idx = dict(new_idx_for)
        # Drop the GPU mirrors so the next ``gpu_M_view`` call reseeds
        # them from the freshly-packed host buffer (correctness > the
        # one-time re-upload cost).
        cache._M_buf_g = None
        cache._Md_buf_g = None
        cache._M_buf_pk_g = None
        cache._Md_buf_pk_g = None
        cache._bbox_buf_g = None

    # Drop the loser nodes from the graph + redirect edges.
    edges_dict = graph.edges
    for fid_loser in merge_to:
        edges_dict.pop(fid_loser, None)
        graph.nodes.pop(fid_loser, None)
        if (
            graph.objects_by_class
            and getattr(graph, "objects_by_class", None) is not None
        ):
            for cls_dict in graph.objects_by_class.values():
                cls_dict.pop(fid_loser, None)
    # Redirect any remaining edges that target a loser fid.
    for src_fid, edges_list in list(edges_dict.items()):
        kept: list = []
        for edge in edges_list:
            tgt = getattr(edge, "target_id", None)
            new_tgt = merge_to.get(tgt, tgt)
            if new_tgt == src_fid:
                continue  # self-loop after merge — drop
            edge.target_id = new_tgt
            kept.append(edge)
        edges_dict[src_fid] = kept
    # Drop the columnar edge cache; downstream code that needs it will
    # rebuild from the per-node lists.
    graph.__dict__.pop("_edge_columns", None)
    # Force the proximity index to rebuild on next query.
    if hasattr(graph, "invalidate_proximity_index"):
        graph.invalidate_proximity_index()

    out_stats["dropped"] = len(merge_to)
    out_stats["merges"] = len(set(merge_to.values()))
    return out_stats


def _ingest_union_into_shared_graph(
    graph: ObjectGraph | None,
    *,
    pre_segmented: dict[str, list],
    scene: list,
    grid_shape: tuple[int, int],
    inp_features: dict,
    tile_name: str | None,
    robot_pose: object | None,
    tile_origin_xy: tuple[float, float],
    cell_size_m: float,
    satellite_view: object | None,
) -> tuple[dict[str, dict], dict[str, int], dict[str, float]]:
    """Run the SAM-union ingest once against the shared runtime graph.

    Two phases:

    1. **Parallel projection.** One thread per concept calls
       :func:`_project_concept_detections`, which projects each SAM
       detection's pixel mask to the belief grid and resolves the
       static-prebake IoU match. Reads only the SAM detections, the
       duck-typed ``view`` projectors, and the prebake-provenance nodes
       of the world-state graph; does not mutate the graph. This is the
       formerly lock-serialised hot loop (~70ms/detection of pure compute).
    2. **Serial fold.** A single thread iterates concepts in deterministic
       key order and calls :func:`_apply_projected_concept` for each. That
       runs ``upsert_detected_batch`` (centroid-radius + embedding-similarity
       dedup) and ``_augment_index_with_detected``. Each concept sees the
       cumulative state of all earlier concepts, so dedup strength is
       order-sensitive.

    Returns ``(shared_sam_turn_cache, dedup_stats, per_concept_ms)``:
    per-concept ingest results keyed by ``concept.lower()``, an aggregate
    count of fresh insertions vs duplicates folded into existing nodes,
    and the wall-time spent on each concept (projection + fold) for
    profile telemetry.
    """
    shared_cache: dict[str, dict] = {}
    dedup_stats: dict[str, int] = {"n_submitted": 0, "n_inserted": 0, "n_deduped": 0}
    per_concept_dedup: dict[str, dict[str, int]] = {}
    per_concept_ms: dict[str, float] = {}
    if graph is None or satellite_view is None:
        return shared_cache, dedup_stats, per_concept_ms
    if _preflight_sam_disabled():
        return shared_cache, dedup_stats, per_concept_ms

    ctx = ToolContext(
        scene=scene,
        grid_shape=grid_shape,
        features=inp_features,
        tile_name=tile_name,
        graph=graph,
        robot_pose=robot_pose,
        tile_origin_xy=tile_origin_xy,
        cell_size_m=cell_size_m,
        satellite_view=satellite_view,
    )

    concepts = sorted(pre_segmented.keys())
    cell_size_m_f = float(ctx.cell_size_m)

    # ---- Phase 1: parallel projection (reads prebake nodes only,
    # no upsert). ----
    project_ms: dict[str, float] = dict.fromkeys((c.lower() for c in concepts), 0.0)
    projected_by_concept: dict[str, _ProjectedConcept] = {}

    def _project_one(
        concept: str,
    ) -> tuple[str, _ProjectedConcept | None, float]:
        detections = pre_segmented.get(concept) or []
        if not detections:
            return concept, None, 0.0
        t0 = time.monotonic()
        try:
            res = _project_concept_detections(
                satellite_view,
                cell_size_m=cell_size_m_f,
                prebake_graph=ctx.graph,
                concept=concept,
                detections=detections,
            )
        except Exception as e:  # pragma: no cover - projection isolation
            log.warning(
                "shared union projection of %d detections for %r raised %s; skipping",
                len(detections),
                concept,
                e,
            )
            return concept, None, (time.monotonic() - t0) * 1000.0
        return concept, res, (time.monotonic() - t0) * 1000.0

    if concepts:
        with ThreadPoolExecutor(max_workers=max(1, len(concepts))) as pool:
            for concept, projected, ms in pool.map(_project_one, concepts):
                project_ms[concept.lower()] = float(ms)
                if projected is not None:
                    projected_by_concept[concept] = projected

    # ---- Phase 2: serial fold (upserts detections into the graph). ----
    # NOTE: an earlier experiment ran ``dilate_masks_batch`` per concept
    # in a background thread pool here, so each concept's GPU dilation
    # could overlap the previous concept's ``edges_for_new_rows``.
    # Empirically this regressed wall-time on cambridge_block_21 — the
    # cupy dilation and edge-builder kernels share the GPU stream and
    # serialise anyway, so pipelining only added Python coordination
    # overhead and a redundant ``np.stack`` of the per-concept dilated
    # masks. The dilation runs inline inside ``upsert_detected_batch``
    # instead.
    for concept in concepts:
        projected = projected_by_concept.get(concept)
        t_fold0 = time.monotonic()
        if projected is None:
            per_concept_ms[concept.lower()] = float(project_ms[concept.lower()])
            continue
        try:
            res = _apply_projected_concept(
                ctx,
                projected,
                skip_index_augment=True,
            )
        except Exception as e:  # pragma: no cover - fold isolation
            log.warning(
                "shared union fold for %r raised %s; skipping",
                concept,
                e,
            )
            per_concept_ms[concept.lower()] = (
                project_ms[concept.lower()] + (time.monotonic() - t_fold0) * 1000.0
            )
            continue
        fold_ms = (time.monotonic() - t_fold0) * 1000.0
        per_concept_ms[concept.lower()] = project_ms[concept.lower()] + fold_ms
        if not isinstance(res, dict):
            continue
        shared_cache[concept.lower()] = res
        ns = int(res.get("n_submitted", 0))
        ni = int(res.get("n_inserted", 0))
        nd = int(res.get("n_deduped", 0))
        dedup_stats["n_submitted"] += ns
        dedup_stats["n_inserted"] += ni
        dedup_stats["n_deduped"] += nd
        per_concept_dedup[concept.lower()] = {
            "n_submitted": ns,
            "n_inserted": ni,
            "n_deduped": nd,
        }
        log.info(
            "shared ingest concept %r: %d detections (inserted=%d, deduped=%d)",
            concept,
            int(res.get("n_detections", 0)),
            ni,
            nd,
        )

    # Optional cap-N pass: merge detection nodes whose mask-IoU exceeds
    # ``SEARCH_CAP_N_IOU`` (env, float in [0, 1]). Same-class greedy
    # merge by confidence — winner inherits union mask + summed
    # observation counts + union evidence_refs; losers are dropped from
    # the graph and edges redirect to the winner. This pulls the
    # cumulative N from "one node per SAM detection" toward "one node
    # per physical object" — the consensus pattern from open-vocab
    # scene-graph literature (ConceptGraphs / HOV-SG / OnlineAnySeg).
    cap_n_iou = _get_cap_n_iou_threshold()
    cap_n_stats: dict[str, int] = {"merges": 0, "dropped": 0}
    if cap_n_iou is not None and shared_cache:
        try:
            cap_n_stats = _cap_n_merge_within_class(graph, iou_threshold=cap_n_iou)
            log.info(
                "cap-N merge (τ=%.2f): %d clusters merged, %d nodes dropped, "
                "graph now has %d nodes",
                cap_n_iou,
                cap_n_stats["merges"],
                cap_n_stats["dropped"],
                len(graph.nodes),
            )
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("cap-N merge raised %s; skipping", exc)

    # Refresh the resolver's feature index once over the cumulative
    # graph state. Each concept fold deferred this via
    # ``skip_index_augment=True`` so the O(N_nodes) scan runs once
    # instead of O(concepts) times.
    if shared_cache:
        _augment_index_with_detected(ctx._feature_index, graph)

    graph.__dict__["_dedup_stats"] = dict(dedup_stats)
    graph.__dict__["_per_concept_dedup"] = dict(per_concept_dedup)
    graph.__dict__["_cap_n_stats"] = dict(cap_n_stats)
    return shared_cache, dedup_stats, per_concept_ms


def _build_per_reasoner_ctx(
    reasoner_id: int,
    plan: dict,
    *,
    scene: list,
    grid_shape: tuple[int, int],
    inp_features: dict,
    tile_name: str | None,
    graph: object | None,
    robot_pose: object | None,
    tile_origin_xy: tuple[float, float],
    cell_size_m: float,
    satellite_view: object | None,
    pre_segmented: dict[str, list] | None = None,
    concept_canonical_map: dict[str, str] | None = None,
    shared_sam_turn_cache: dict[str, dict] | None = None,
    tool_result_cache: dict | None = None,
    tool_cache_counters: dict | None = None,
) -> ToolContext:
    """Build a ToolContext scoped to one reasoner.

    The world-state graph is shared across all reasoners — the union
    ingest populates it once before this function is called, so we just
    hand every reasoner a reference to the same graph. Per-reasoner
    ``_sam_turn_cache`` is filtered from the shared cache to the
    concepts this reasoner declared, preserving the existing per-
    reasoner cache surface for downstream tools.
    """
    concept_specs = _extract_reasoner_concepts(plan)
    concept_classes = [c for c, _r in concept_specs]
    ctx = ToolContext(
        scene=scene,
        grid_shape=grid_shape,
        features=inp_features,
        tile_name=tile_name,
        graph=graph,
        robot_pose=robot_pose,
        tile_origin_xy=tile_origin_xy,
        cell_size_m=cell_size_m,
        satellite_view=satellite_view,
        sam_concepts_hint=list(concept_classes),
        tool_result_cache=tool_result_cache,
        tool_cache_counters=tool_cache_counters,
    )

    if shared_sam_turn_cache:

        def _to_canonical(c: str) -> str:
            if concept_canonical_map is None:
                return c.lower()
            return concept_canonical_map.get(c.lower(), c.lower())

        reasoner_keys = {_to_canonical(c) for c in concept_classes}
        for key, res in shared_sam_turn_cache.items():
            if key in reasoner_keys:
                ctx._sam_turn_cache[key] = res

    if satellite_view is None or _preflight_sam_disabled():
        return ctx
    if pre_segmented is not None:
        # Union ingest already ran into the shared runtime graph; nothing
        # left to do here.
        return ctx

    if not concept_classes:
        return ctx

    # No-union fallback path: when ``compile()`` couldn't run a union
    # pre-segment (e.g. zero reasoners parsed cleanly), each reasoner
    # falls back to its own per-concept SAM call, serialised by
    # ``_SAM_RUN_LOCK`` inside ``_run_sam_for_concept``. This still
    # mutates the shared graph, so dedup remains correct.
    for concept in concept_classes:
        try:
            res = _run_sam_for_concept(ctx, concept)
        except Exception as e:  # pragma: no cover - tool isolation
            log.exception(
                "reasoner %d pre-SAM concept %r raised %s; skipping",
                reasoner_id,
                concept,
                e,
            )
            continue
        if isinstance(res, dict) and not res.get("error"):
            log.info(
                "reasoner %d pre-SAM %r: %d detections",
                reasoner_id,
                concept,
                int(res.get("n_detections", 0)),
            )
    return ctx




# ---------------------------------------------------------------------------
# Render-spec → reasoner result
# ---------------------------------------------------------------------------


def _stage1_to_parse_tree_stub(stage1_plan: dict) -> dict:
    """Adapt a Stage-1 plan into a parse_tree-shaped dict.

    Downstream consumers (CityNav runner's TargetSpec build, the
    benchmark adapter) read parse_tree.target_noun / sam_concepts. The
    stub keeps that surface alive without dragging in the deleted
    parser schema.
    """
    target = stage1_plan.get("target_noun") or ""
    return {
        "target_noun": target,
        "target_habitat": stage1_plan.get("target_habitat") or "",
        "target_clause_id": "target",
        "clauses": [
            {
                "id": "target",
                "raw": target,
                "role": "target",
                "anchor": target,
                "anchor_kind": "common",
                "spatial_intent": stage1_plan.get("rough_plan") or "",
                "budget_hint": 0,
                "sam_concept": "",
            }
        ],
        "sam_concepts": list(stage1_plan.get("sam_concepts") or []),
    }


def _finalize_reasoner(
    reasoner_id: int,
    stage1_plan: dict,
    transcript: list[dict],
    *,
    t_start: float,
    parse_ms: float,
    seed: int | None,
) -> dict:
    """Assemble the per-reasoner finalized dict consumed by the
    broken filter, tour synth, and runtime."""
    parse_tree_view = _stage1_to_parse_tree_stub(stage1_plan)
    return {
        "reasoner_id": reasoner_id,
        "seed": seed,
        "parse_tree": parse_tree_view,
        "program": {"layers": []},
        "receipt": {
            "target_noun": stage1_plan.get("target_noun") or "",
            "target_habitat": stage1_plan.get("target_habitat") or "",
            "clauses": [],
            "unresolved_clauses": [],
        },
        "summary": stage1_plan.get("rough_plan") or "",
        "unresolved_clauses": [],
        "transcript": transcript,
        "error": None,
        "timing_ms": {
            "parse": parse_ms,
            "total": round((time.monotonic() - t_start) * 1000, 1),
        },
        "elapsed_s": round(time.monotonic() - t_start, 3),
    }


def _extract_target_feature_id(program: dict | None) -> str | None:
    """Return the bound feature id for a reasoner's target layer.

    Recognises ``feature:<id>`` and ``features:ids=<id>`` source forms;
    other source prefixes (``class:``, ``features:category=``, ``point:``,
    ``line:``) describe set-valued sources without a single resolved id and
    return ``None``.
    """
    if not program:
        return None
    target_layers = [
        lay
        for lay in (program.get("layers") or [])
        if isinstance(lay, dict) and lay.get("role") == "target"
    ]
    for lay in target_layers:
        if not isinstance(lay, dict):
            continue
        src = lay.get("source")
        if not isinstance(src, str):
            continue
        if src.startswith("feature:"):
            return src.split(":", 1)[1].strip() or None
        if src.startswith("features:ids="):
            ids = src.split("=", 1)[1].split(",")
            if ids and ids[0].strip():
                return ids[0].strip()
    return None


def _extract_winner_bindings(
    plan: dict | None, program: dict | None, *, source_turn: int
) -> dict | None:
    """Build the binding-cache value from a graded-best reasoner.

    Returns ``None`` if there is nothing usable. Records the target
    binding (when the winning render spec resolved to a single feature
    id) and the anchors the parser declared so the next-turn reasoner
    sees what was confirmed without re-issuing the same searches.
    """
    if not plan:
        return None
    target_noun = str(plan.get("target_noun") or "").strip()
    if not target_noun:
        return None
    anchors_raw = plan.get("anchors") or []
    anchors: list[dict] = []
    for a in anchors_raw:
        if not isinstance(a, dict):
            continue
        label = str(a.get("label") or "").strip()
        name = str(a.get("name_or_concept") or "").strip()
        if not label and not name:
            continue
        anchors.append(
            {
                "label": label,
                "name_or_concept": name,
                "kind": str(a.get("kind") or "").strip(),
                "role": str(a.get("role") or "").strip(),
            }
        )
    return {
        "target_noun": target_noun,
        "target_feature_id": _extract_target_feature_id(program),
        "anchors": anchors,
        "source_turn": int(source_turn),
    }


def _render_bindings_block(bindings: dict | None) -> str:
    """Format a binding-cache value as the per-reasoner tail block."""
    if not bindings:
        return ""
    lines: list[str] = []
    target_noun = str(bindings.get("target_noun") or "").strip()
    target_fid = bindings.get("target_feature_id")
    if target_noun:
        if target_fid:
            lines.append(f"target_noun: {target_noun} -> feature id {target_fid}")
        else:
            lines.append(f"target_noun: {target_noun} (no resolved feature id)")
    anchors = bindings.get("anchors") or []
    if anchors:
        lines.append("anchors:")
        for a in anchors:
            label = str(a.get("label") or "").strip() or "?"
            name = str(a.get("name_or_concept") or "").strip() or "?"
            kind = str(a.get("kind") or "").strip()
            role = str(a.get("role") or "").strip()
            tag = ", ".join(t for t in (kind, role) if t)
            tail = f" ({tag})" if tag else ""
            lines.append(f"  - {label}: {name}{tail}")
    src = bindings.get("source_turn")
    if src is not None:
        lines.append(f"(source: prior turn {int(src)})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Empty-result helpers
# ---------------------------------------------------------------------------


def _build_instruction(mission: dict | None) -> str:
    if mission is None:
        return ""
    return str(mission.get("instruction") or mission.get("goal") or "").strip()


def _resolve_vllm(model: str | None) -> tuple[str, str, str]:
    """Resolve (model, base_url, api_key) from env defaults if not supplied."""
    base_url = os.environ.get("LLM_BASE_URL", _DEFAULT_VLLM_BASE_URL)
    api_key = os.environ.get("LLM_API_KEY", "EMPTY")
    resolved_model = model or _DEFAULT_LLM_MODEL
    return resolved_model, base_url, api_key


def _empty_result(
    grid_shape: tuple[int, int],
    error: str,
    *,
    error_kind: str | None = None,
    reason: str | None = None,
) -> dict:
    """Return a minimal result dict when no reasoner produced a tour.

    ``error_kind`` is a stable machine-readable tag (e.g.
    ``"no_instruction"``, ``"no_resolvable_observation"``) downstream
    consumers (predictions.jsonl, SPA, runtime gate) can branch on
    without parsing ``error``'s free text. ``reason`` is an optional
    short structured tail (e.g. ``"5/5 reasoners broken"``) that
    augments the warn log.
    """
    del grid_shape
    if reason:
        log.warning(
            "compile aborted [%s]: %s (%s)", error_kind or "unspecified", error, reason
        )
    else:
        log.warning("compile aborted [%s]: %s", error_kind or "unspecified", error)
    return {
        "reasoners": [],
        "ensemble": {
            "n_reasoners": 0,
            "alive_rids": [],
            "broken_rids": [],
        },
        "alive_rids": [],
        "broken_rids": [],
        "program": None,
        "receipt": None,
        "resolver_evidence": [],
        "unresolved_anchors": [],
        "warnings": [error],
        "error": error,
        "error_kind": error_kind,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------


class WorldsCompiler:
    """Parse-first compiler with N critic/reasoners + broken filter.

    Each call to :meth:`compile` runs N reasoners in parallel through two
    staged homework packets (Stage 1 intel and Stage 2 tools + tour
    plan), string-dedups the union of their visual concepts (no
    pre-flight SAM call, no ObjectGraph mutation; SAM segmentation and
    ingest are flight-time, per tour stop), then drops broken
    reasoners via :func:`tour_synth.is_reasoner_plan_broken`. Alive
    reasoners' observations feed the deterministic tour synthesizer.
    ``n_reasoners`` is the test-time-compute knob (default 5).
    """

    def __init__(
        self,
        model: str | None = None,
        vllm_url: str | None = None,
        api_key: str = "EMPTY",
        n_reasoners: int | None = None,
        workdir: Path | None = None,
        n_launch: int | None = None,
        stage1_deadline_s: float | None = None,
        stage123_deadline_s: float | None = None,
        stage2_keep_m: int | None = None,
        sensor_description: str = "",
    ) -> None:
        self.model, resolved_url, resolved_key = _resolve_vllm(model)
        self.vllm_url = vllm_url or resolved_url
        self.api_key = api_key or resolved_key
        self.n_reasoners = n_reasoners or int(os.environ.get("REASONER_COUNT", "5"))
        # Each stage launches ``n_launch`` reasoner workers and waits for
        # every one to finish or for the hard ``deadline_s`` ceiling to
        # fire. Stragglers past the deadline get their HTTP stream torn
        # down by the cancel-event watchdog.
        env_launch = os.environ.get("SEARCH_N_LAUNCH")
        env_stage1_deadline = os.environ.get("SEARCH_STAGE1_DEADLINE_S")
        env_stage123_deadline = os.environ.get("SEARCH_STAGE123_DEADLINE_S")
        env_stage2_keep_m = os.environ.get("SEARCH_STAGE2_KEEP_M")
        self.n_launch = int(
            n_launch
            if n_launch is not None
            else (env_launch if env_launch is not None else self.n_reasoners)
        )
        if self.n_launch < 1:
            self.n_launch = 1
        self.stage1_deadline_s = float(
            stage1_deadline_s
            if stage1_deadline_s is not None
            else (env_stage1_deadline if env_stage1_deadline is not None else 120.0)
        )
        self.stage123_deadline_s = float(
            stage123_deadline_s
            if stage123_deadline_s is not None
            else (env_stage123_deadline if env_stage123_deadline is not None else 900.0)
        )
        # Short-m@k cull at the Stage 2 commitment boundary (arXiv 2505.17813).
        # When set, ``_race_stages_2_3`` returns as soon as ``stage2_keep_m``
        # reasoners commit a non-broken tour plan; the remaining slots get
        # their HTTP stream torn down. ``None`` keeps the baseline wait-all
        # behaviour. Empty / non-integer env values fall through to ``None``.
        keep_m_raw = stage2_keep_m if stage2_keep_m is not None else env_stage2_keep_m
        self.stage2_keep_m: int | None
        if keep_m_raw is None or (
            isinstance(keep_m_raw, str) and not keep_m_raw.strip()
        ):
            self.stage2_keep_m = None
        else:
            try:
                self.stage2_keep_m = int(keep_m_raw)
            except (TypeError, ValueError):
                self.stage2_keep_m = None
        self.sensor_description = sensor_description or ""
        if workdir is None:
            env_workdir = os.environ.get("SEARCH_COMPILE_WORKDIR", "").strip()
            workdir = Path(env_workdir) if env_workdir else None
        self.workdir: Path | None = workdir
        # Per-episode caches. Allocated on the first compile() call when
        # SEARCH_COMPILE_CACHE != "0"; cleared when ``inp.tile_name`` changes
        # (proxy for episode boundary). All mutations happen on the single
        # compile worker thread under ``SearchLoop._lock``; no extra
        # locking required.
        self._tool_result_cache: dict | None = None
        self._tool_cache_counters: dict | None = None
        self._binding_cache: dict | None = None
        self._last_tile_name: str | None = None
        self._last_stage123_race: dict | None = None
        self._last_stage1_race: dict | None = None
        # Short-m@k summary, populated only when ``stage2_keep_m`` is set.
        # Shape mirrors ``stage123_race`` plus a ``keep_m`` field; lands in
        # ``compile/turn_NNNN/profile.json`` under ``stage2_first_m``.
        self._last_stage2_first_m: dict | None = None

    def _write_parse_stub(self, reasoner_id: int, plan: dict) -> None:
        """Greedy write so the dashboard sees per-reasoner chips early."""
        if self.workdir is None:
            return
        path = (
            self.workdir
            / f"r{reasoner_id}"
            / "reasoners"
            / f"r{reasoner_id}.parse.json"
        )
        try:
            atomic_write_json(path, _stage1_to_parse_tree_stub(plan))
        except OSError as exc:
            log.warning("parse-stub write failed at %s: %s", path, exc)

    def _write_union_summary(
        self,
        unioned_concepts: list[str],
        per_concept_counts: dict[str, int] | None,
        *,
        mutations: dict[str, dict[str, str]] | None = None,
        raw_to_canonical: dict[str, str] | None = None,
        segment_status: str | None = None,
        tile_failures: list[tuple[str, str]] | None = None,
        union_specs: list[dict] | None = None,
    ) -> None:
        """Greedy write so the dashboard sees union concept chips before SAM.

        ``mutations`` / ``raw_to_canonical`` carry the unionizer's
        grouping decisions: who proposed which raw phrase and which
        canonical it collapsed to. The dashboard reads them to attribute
        each canonical chip back to the proposing reasoners.

        ``segment_status`` ("ok" / "failed_all_tiles" / "skipped") and
        ``tile_failures`` (one ``{"tile", "error"}`` record per failing
        tile call) make a SAM transport breakdown unambiguous in the
        artifact the dashboard reads first; without them, every-tile-500
        looks identical to "SAM ran, found nothing".
        """
        if self.workdir is None:
            return
        path = self.workdir / "compile" / "union" / "segment_summary.json"
        payload: dict[str, Any] = {
            "unioned_concepts": list(unioned_concepts),
            "per_concept_counts": dict(per_concept_counts or {}),
            "total_detections": int(sum((per_concept_counts or {}).values())),
        }
        if union_specs is not None:
            payload["union_specs"] = [
                {
                    "class": str(s.get("class") or ""),
                    "roles": [str(r) for r in (s.get("roles") or [])],
                }
                for s in union_specs
                if isinstance(s, dict) and s.get("class")
            ]
        if mutations is not None:
            payload["mutations"] = {
                str(k): {str(rk): str(rv) for rk, rv in (v or {}).items()}
                for k, v in mutations.items()
            }
        if raw_to_canonical is not None:
            payload["raw_to_canonical"] = {
                str(k): str(v) for k, v in raw_to_canonical.items()
            }
        if segment_status is not None:
            payload["segment_status"] = segment_status
        if tile_failures is not None:
            payload["tile_failures"] = [
                {"tile": str(t), "error": str(e)} for (t, e) in tile_failures
            ]
        try:
            atomic_write_json(path, payload)
        except OSError as exc:
            log.warning("union summary write failed at %s: %s", path, exc)

    def _write_union_dedup_stats(
        self,
        dedup_stats: dict[str, int],
        per_concept: dict[str, dict[str, int]] | None = None,
    ) -> None:
        """Augment ``segment_summary.json`` with dedup counts after the
        shared union ingest. Dashboard reads ``n_inserted`` /
        ``n_deduped`` for the header chip and ``per_concept`` for the
        per-class chip suffix.
        """
        if self.workdir is None:
            return
        path = self.workdir / "compile" / "union" / "segment_summary.json"
        existing: dict = {}
        if path.is_file():
            try:
                import json

                existing = json.loads(path.read_text()) or {}
            except (OSError, ValueError) as exc:
                log.warning("union summary read failed at %s: %s", path, exc)
        existing["dedup_stats"] = {
            "n_submitted": int(dedup_stats.get("n_submitted", 0)),
            "n_inserted": int(dedup_stats.get("n_inserted", 0)),
            "n_deduped": int(dedup_stats.get("n_deduped", 0)),
        }
        if per_concept:
            existing["per_concept_dedup"] = {
                str(k): {
                    "n_submitted": int(v.get("n_submitted", 0)),
                    "n_inserted": int(v.get("n_inserted", 0)),
                    "n_deduped": int(v.get("n_deduped", 0)),
                }
                for k, v in per_concept.items()
                if isinstance(v, dict)
            }
        try:
            atomic_write_json(path, existing)
        except OSError as exc:
            log.warning("union dedup stats write failed at %s: %s", path, exc)

    def _write_union_masks(
        self,
        pre_segmented: dict[str, list],
        satellite_view: object | None,
    ) -> None:
        """Rasterise per-concept SAM detections into one bool mask per
        concept and dump as ``<workdir>/compile/union/by_concept_masks.npz``.

        The dashboard's "Segmented" overlay reads this NPZ
        (``dashboard/server/readers.py``). Without it the
        Stage-1.5 results never surface in the UI even when SAM produced
        thousands of detections.
        """
        if self.workdir is None or satellite_view is None or not pre_segmented:
            return
        rgb = getattr(satellite_view, "rgb", None)
        if rgb is None:
            return
        H, W = int(rgb.shape[0]), int(rgb.shape[1])
        masks_by_concept: dict[str, np.ndarray] = {}
        for concept, dets in pre_segmented.items():
            if not dets:
                continue
            m = np.zeros((H, W), dtype=bool)
            for det in dets:
                rcrc = getattr(det, "pixel_bbox_rcrc", None)
                crop = getattr(det, "pixel_mask", None)
                if rcrc is None or crop is None:
                    continue
                r0, c0, r1, c1 = (int(v) for v in rcrc)
                if crop.shape == (H, W):
                    m |= crop.astype(bool)
                else:
                    sub = m[r0 : r1 + 1, c0 : c1 + 1]
                    if sub.shape == crop.shape:
                        sub |= crop.astype(bool)
            masks_by_concept[concept] = m
        if not masks_by_concept:
            return
        root = self.workdir / "compile" / "union"
        try:
            root.mkdir(parents=True, exist_ok=True)
            # numpy.savez_compressed appends ".npz" to bare paths, so the
            # tmp name must already end in ``.npz`` to keep the rename
            # target in sync with what numpy actually wrote.
            tmp = root / "by_concept_masks.tmp.npz"
            final = root / "by_concept_masks.npz"
            np.savez_compressed(str(tmp), **masks_by_concept)
            tmp.replace(final)
        except OSError as exc:
            log.warning("union masks write failed at %s: %s", root, exc)

    # ------------------------------------------------------------------
    # Stage 1 — parallel (reasoner, critic) pairs through the intel packet
    # ------------------------------------------------------------------

    def _run_stage1_parallel(
        self,
        *,
        instruction: str,
        tile_summary: str,
        evidence_brief: str,
        n: int,
        seed_base: int,
        prior_bindings_block: str = "",
    ) -> tuple[dict[int, Stage1Output], list[dict]]:
        """Run N Stage-1 pairs in parallel.

        Returns ``(stage1_outputs_by_rid, reasoners_meta)`` where
        ``reasoners_meta`` is a list of dicts shaped like the legacy
        parser-output entries so downstream code reads ``parse_tree`` and
        ``parse_ms`` uniformly.
        """
        outputs: dict[int, Stage1Output] = {}
        meta: list[dict] = [None] * n  # type: ignore[list-item]

        def _run_one(
            i: int, cancel_event: threading.Event
        ) -> tuple[int, Stage1Output | None, dict]:
            t0 = time.monotonic()
            seed = (seed_base + i) & 0x7FFFFFFF
            try:
                with net_meter_stage(f"stage1_intel_h{i}", reasoner_idx=i):
                    stage1 = run_stage1(
                        instruction=instruction,
                        tile_summary=tile_summary,
                        vllm_url=self.vllm_url,
                        reasoner_model=self.model,
                        api_key=self.api_key,
                        seed=seed,
                        reasoner_index=i,
                        evidence_brief=evidence_brief,
                        prior_bindings_block=prior_bindings_block,
                        sensor_description=self.sensor_description,
                        cancel_event=cancel_event,
                    )
            except Exception as e:
                log.warning("reasoner %d stage 1 failed: %s", i, e)
                return (
                    i,
                    None,
                    {
                        "reasoner_id": i,
                        "seed": seed,
                        "parse_tree": None,
                        "error": f"stage1: {e}",
                        "parse_ms": round((time.monotonic() - t0) * 1000, 1),
                    },
                )
            stub = _stage1_to_parse_tree_stub(stage1.plan)
            # Greedy disk write so the dashboard's per-reasoner concept
            # chips appear as soon as the parser returns (not after the
            # whole compile completes).
            self._write_parse_stub(i, stage1.plan)
            log.info(
                "reasoner %d stage1: target_noun=%r habitat=%r sam_concepts=%d (%.0fms)",
                i,
                stub.get("target_noun", "?"),
                (stub.get("target_habitat") or "")[:80],
                len(stub.get("sam_concepts", [])),
                (time.monotonic() - t0) * 1000,
            )
            return (
                i,
                stage1,
                {
                    "reasoner_id": i,
                    "seed": seed,
                    "parse_tree": stub,
                    "error": None,
                    "parse_ms": round((time.monotonic() - t0) * 1000, 1),
                },
            )

        def _on_stage1_cancel(idx: int, reason: str) -> tuple[int, None, dict]:
            seed = (seed_base + idx) & 0x7FFFFFFF
            return (
                idx,
                None,
                {
                    "reasoner_id": idx,
                    "seed": seed,
                    "parse_tree": None,
                    "error": reason,
                    "parse_ms": 0.0,
                },
            )

        def _on_stage1_worker_error(
            idx: int, exc: BaseException
        ) -> tuple[int, None, dict]:
            log.exception("reasoner %d stage 1 worker raised", idx)
            seed = (seed_base + idx) & 0x7FFFFFFF
            return (
                idx,
                None,
                {
                    "reasoner_id": idx,
                    "seed": seed,
                    "parse_tree": None,
                    "error": f"stage1_worker: {exc}",
                    "parse_ms": 0.0,
                },
            )

        race_results, race_summary = wait_all_under_deadline(
            label="stage1",
            items=list(range(n)),
            run_one=_run_one,
            on_cancel=_on_stage1_cancel,
            on_worker_error=_on_stage1_worker_error,
            is_valid=lambda r: r[1] is not None,
            deadline_s=self.stage1_deadline_s,
        )
        for idx in range(n):
            i, stage1, h = race_results[idx]
            meta[i] = h
            if stage1 is not None:
                outputs[i] = stage1
        self._last_stage1_race = race_summary
        return outputs, meta

    # ------------------------------------------------------------------
    # Stage 2 + 3 — parallel tools + renderer per reasoner
    # ------------------------------------------------------------------

    def _race_stages_2_3(
        self,
        *,
        parseable: list[dict],
        run_one,
        on_cancel,
    ) -> list[dict]:
        """Run every Stage 2/3 reasoner to completion under the hard deadline.

        Worker shape: ``run_one(h) -> finalized_dict`` with ``reasoner_id``
        and ``dropped`` / ``valid`` fields. Workers still running when the
        deadline fires get their HTTP stream torn down via ``cancel_event``.
        """
        n_launch = len(parseable)
        if n_launch == 0:
            self._last_stage123_race = {
                "label": "stage2_3",
                "n_launch": 0,
                "deadline_s": float(self.stage123_deadline_s),
                "harvested_indices": [],
                "cancelled_indices": [],
                "reason": "empty",
            }
            return []

        def _on_worker_error(h: dict, exc: BaseException) -> dict:
            rid = int(h["reasoner_id"])
            log.exception("reasoner %d Stage 2/3 worker raised", rid)
            return {
                "reasoner_id": rid,
                "seed": h.get("seed"),
                "program": None,
                "receipt": None,
                "summary": "",
                "error": f"stage2_3_worker: {exc}",
                "_stage23_ms": 0.0,
            }

        def _is_valid(result: dict) -> bool:
            # A result is structurally valid for the race-harvest path iff
            # it did not raise and was not dropped. The broken filter
            # downstream owns the alive/broken partition.
            return not result.get("dropped") and not result.get("error")

        def _is_alive_finalized(result: dict) -> bool:
            # Short-m@k validity: ``keep_m`` retained reasoners must
            # produce real tour observations, not just structurally-valid
            # dicts. Mirrors ``_phase_grade``'s lazy-imported broken filter.
            if not result or result.get("dropped") or result.get("error"):
                return False
            from worlds.search.parse_compile.receipt_to_plan import (
                plans_from_tour_plans,
            )
            from worlds.search.parse_compile.tour_synth import (
                is_reasoner_plan_broken,
            )

            try:
                plans = plans_from_tour_plans(finalized=[result], altitude_m=0.0)
            except Exception:  # noqa: BLE001 - never block the race on grader churn
                return False
            if not plans:
                return False
            return not is_reasoner_plan_broken(plans[0])

        if self.stage2_keep_m is not None:
            results_by_idx, race_summary = wait_first_m_under_deadline(
                label="stage2_3",
                items=list(parseable),
                run_one=run_one,
                on_cancel=lambda h, reason: on_cancel(h, reason),
                on_worker_error=_on_worker_error,
                is_valid=_is_alive_finalized,
                deadline_s=self.stage123_deadline_s,
                keep_m=int(self.stage2_keep_m),
            )
        else:
            results_by_idx, race_summary = wait_all_under_deadline(
                label="stage2_3",
                items=list(parseable),
                run_one=run_one,
                on_cancel=lambda h, reason: on_cancel(h, reason),
                on_worker_error=_on_worker_error,
                is_valid=_is_valid,
                deadline_s=self.stage123_deadline_s,
            )
        # Preserve original parseable order so downstream HID-indexed lookups
        # (timing arrays, grader, dashboard) don't shift.
        ordered = [results_by_idx[i] for i in range(n_launch)]
        # Race summary keyed by parseable index; rewrite under reasoner_id
        # so downstream consumers don't need to know about the indirection.
        race_summary["harvested_reasoners"] = [
            int(parseable[i]["reasoner_id"])
            for i in race_summary.get("harvested_indices", [])
        ]
        race_summary["cancelled_reasoners"] = [
            int(parseable[i]["reasoner_id"])
            for i in race_summary.get("cancelled_indices", [])
        ]
        self._last_stage123_race = race_summary
        if self.stage2_keep_m is not None:
            self._last_stage2_first_m = dict(race_summary)
        else:
            self._last_stage2_first_m = None
        return ordered

    def _build_cancelled_finalized(
        self,
        h: dict,
        *,
        reason: str,
        grid_shape: tuple[int, int],
    ) -> dict:
        """Finalized record for a reasoner cancelled by the deadline.

        Mirrors the drop shape produced by ``reasoner_loop`` when a
        worker raises ``ReasonerDropped``: ``dropped=True``, no
        ``tour_plan_observations``. The broken filter drops these
        records because they reach no question-tree leaves.
        """
        del grid_shape
        rid = int(h["reasoner_id"])
        return {
            "reasoner_id": rid,
            "seed": h.get("seed"),
            "dropped": True,
            "dropped_reason": reason,
            "error": f"dropped: {reason}",
            "program": None,
            "receipt": None,
            "summary": "",
            "transcript": [],
            "stage2_receipt": None,
            "_stage23_ms": 0.0,
        }

    def _run_stages_2_3_parallel(
        self,
        *,
        observation_backend: str,
        stage1_outputs: dict[int, Stage1Output],
        ctxs_by_rid: dict[int, ToolContext],
        parseable: list[dict],
        scene: list,
        grid_shape: tuple[int, int],
        parse_phase_t0: float,
        robot_pose: object | None,
        tile_origin_xy: tuple[float, float],
        cell_size_m: float,
        tile_georef: dict | None,
        ckpt: CheckpointStore | None = None,
        stage1_plans: dict[int, dict] | None = None,
        instruction: str = "",
        evidence_log: list | None = None,
        prior_belief_summary: str | None = None,
        seed_base: int = 0,
        cityrefer_contours: dict[str, list[list[float]]] | None = None,
        sam_outlines_by_fid: dict[str, list[list[list[int]]]] | None = None,
        depth_outlines_by_fid: dict[str, list[list[list[int]]]] | None = None,
        tour_altitude_m: float = 50.0,
        sam_concept_union: list[str] | None = None,
        pose_cache: Any = None,
        prewarm_height_map: Any = None,
        prewarm_tile_bounds: tuple[float, float, float, float] | None = None,
        prewarm_sensor_config: Any = None,
        delta_intel: str | None = None,
    ) -> list[dict]:
        """Run stages 2 + 3 in parallel for each reasoner.

        ``delta_intel`` (a follow-on operator report) is forwarded to
        every worker's :func:`run_stages_2_3`; when set, each persistent
        reasoner continues its prior-turn conversation with the new intel
        before re-committing a tour plan.
        """
        if not parseable:
            return []

        def _greedy_persist(finalized: dict, plan: dict | None) -> None:
            """Write per-reasoner finalized record + dashboard report as
            soon as the worker finishes, so the SPA can render this
            reasoner's outline overlays before the broken filter +
            briefer run.
            """
            del plan
            if ckpt is None or not ckpt.is_active:
                return
            try:
                ckpt.write_one_finalized(finalized)
            except Exception:
                log.exception(
                    "greedy checkpoint write failed for reasoner %d",
                    int(finalized.get("reasoner_id", -1)),
                )
            # Greedy dashboard report. Independent failure mode — the
            # report is a pure projection (no LLM) so a crash here would
            # be a programming bug, not a transient. We still wrap it so
            # one bad reasoner doesn't take down the rest of the race.
            try:
                rid = int(finalized.get("reasoner_id", -1))
                ctx = ctxs_by_rid.get(rid) if ctxs_by_rid else None
                feature_index = getattr(ctx, "_feature_index", None) if ctx else None
                from worlds.search.parse_compile.scout_briefer import (
                    build_reasoner_report,
                )

                report = build_reasoner_report(
                    finalized,
                    feature_index=feature_index,
                    cityrefer_contours=cityrefer_contours,
                    sam_outlines=sam_outlines_by_fid,
                    depth_outlines=depth_outlines_by_fid,
                )
                if grid_shape is not None:
                    report["grid_shape"] = [int(grid_shape[0]), int(grid_shape[1])]
                ckpt.write_one_dashboard_report(rid, report)
            except Exception:
                log.exception(
                    "greedy dashboard report write failed for reasoner %d",
                    int(finalized.get("reasoner_id", -1)),
                )
            # Greedy tour preview. Builds a one-reasoner ReasonerPlan
            # via the same plans_from_tour_plans adapter the final
            # synthesis uses, and serialises it via
            # reasoner_plan_to_dict so the on-disk shape matches
            # per_reasoner_plans[i] in the final tour.json. The SPA's
            # /api/tour endpoint aggregates these into a preview payload
            # until the merged tour.json lands.
            try:
                from worlds.search.parse_compile.receipt_to_plan import (
                    plans_from_tour_plans,
                )
                from worlds.search.parse_compile.tour_synth import (
                    reasoner_plan_to_dict,
                )

                preview_plans = plans_from_tour_plans(
                    finalized=[finalized],
                    altitude_m=float(tour_altitude_m),
                    intel_text=instruction,
                )
                if preview_plans:
                    receipt = finalized.get("receipt")
                    target_noun_val = (
                        receipt.get("target_noun")
                        if isinstance(receipt, dict)
                        else None
                    )
                    plan_dict = reasoner_plan_to_dict(
                        preview_plans[0],
                        target_noun=target_noun_val
                        if isinstance(target_noun_val, str)
                        else None,
                        observation_backend=observation_backend,
                    )
                    ckpt.write_one_tour_preview(
                        int(finalized.get("reasoner_id", -1)), plan_dict
                    )
                # Aggressive pose pre-warm: fire pose resolution for
                # this reasoner's unique tuples in parallel with the
                # other reasoners still in flight and the downstream
                # cross-grader. Cross-reasoner tuple agreement keeps
                # this idempotent — repeated tuples dispatch once.
                if (
                    preview_plans
                    and pose_cache is not None
                    and prewarm_tile_bounds is not None
                ):
                    try:
                        from worlds.search.parse_compile.tour_synth import (
                            TourSynthesizerConfig,
                            _ResolverContext,
                        )

                        prewarm_cfg = TourSynthesizerConfig(
                            voxel_picker_altitude_m=float(tour_altitude_m),
                        )
                        prewarm_ctx = _ResolverContext(
                            runtime_graph=ctxs_by_rid.get(
                                int(finalized.get("reasoner_id", -1))
                            ).graph
                            if ctxs_by_rid.get(int(finalized.get("reasoner_id", -1)))
                            else None,
                            bounds=prewarm_tile_bounds,
                            cell_size_m=float(cell_size_m),
                            height_map=prewarm_height_map,
                            sensor_config=prewarm_sensor_config,
                            observation_backend=observation_backend,
                        )
                        # If the per-reasoner ctx didn't carry a
                        # runtime_graph, skip — the prewarmer needs the
                        # graph to resolve fid centroids.
                        if prewarm_ctx.runtime_graph is not None:
                            n_dispatched = pose_cache.prewarm(
                                preview_plans[0].observations,
                                prewarm_ctx,
                                prewarm_cfg,
                            )
                            if n_dispatched:
                                log.info(
                                    "pose prewarm: h%d dispatched %d "
                                    "compute(s); cache now %s",
                                    int(finalized.get("reasoner_id", -1)),
                                    n_dispatched,
                                    pose_cache.stats(),
                                )
                    except Exception:
                        log.exception(
                            "pose prewarm failed for reasoner %d; "
                            "synthesiser will fall through to live compute",
                            int(finalized.get("reasoner_id", -1)),
                        )
            except Exception:
                log.exception(
                    "greedy tour preview write failed for reasoner %d",
                    int(finalized.get("reasoner_id", -1)),
                )

        def _run_one(h: dict, cancel_event: threading.Event) -> dict:
            rid = h["reasoner_id"]
            stage1 = stage1_outputs.get(rid)
            if stage1 is None:
                return {
                    "reasoner_id": rid,
                    "seed": h.get("seed"),
                    "program": None,
                    "receipt": None,
                    "summary": "",
                    "error": "stage1 missing",
                    "_stage23_ms": 0.0,
                }
            ctx = ctxs_by_rid[rid]
            stage23_t0 = time.monotonic()
            try:
                with net_meter_stage(f"stage2_3_h{rid}", reasoner_idx=rid):
                    stages_out = run_stages_2_3(
                        stage1,
                        ctx=ctx,
                        reasoner_id=rid,
                        cancel_event=cancel_event,
                        sam_concept_union=list(sam_concept_union or []),
                        delta_intel=delta_intel,
                    )
            except CallCancelled:
                # Short-m@k cull: ``wait_first_m_under_deadline`` reached
                # ``keep_m`` non-broken tour plans (or hit the stage
                # deadline) and tore down this worker's in-flight LLM
                # stream. This is the designed outcome of short-m@k, not
                # a crash. Log at INFO with no traceback and label the
                # result ``cancelled`` so the accounting can distinguish
                # it from a content-broken reasoner. The dict shape
                # (program/receipt None, no tour_plan_observations)
                # still routes it out of the alive set via the broken
                # filter exactly as before.
                stage23_ms = (time.monotonic() - stage23_t0) * 1000.0
                log.info(
                    "reasoner %d stages 2/3 cancelled by short-m@k cull "
                    "(keep_m reached or stage deadline); expected, not an error",
                    rid,
                )
                culled = {
                    "reasoner_id": rid,
                    "seed": h.get("seed"),
                    "program": None,
                    "receipt": None,
                    "summary": stage1.plan.get("rough_plan") or "",
                    "error": None,
                    "cancelled": True,
                    "cull_reason": "stage2_3_cancelled",
                    "_stage23_ms": stage23_ms,
                }
                _greedy_persist(
                    culled, (stage1_plans or {}).get(rid) if stage1 else None
                )
                return culled
            except Exception as e:
                stage23_ms = (time.monotonic() - stage23_t0) * 1000.0
                log.exception(
                    "reasoner %d stages 2/3 raised %s; marking unresolved",
                    rid,
                    type(e).__name__,
                )
                failed = {
                    "reasoner_id": rid,
                    "seed": h.get("seed"),
                    "program": None,
                    "receipt": None,
                    "summary": stage1.plan.get("rough_plan") or "",
                    "error": f"stages_2_3: {e}",
                    "_stage23_ms": stage23_ms,
                }
                _greedy_persist(
                    failed, (stage1_plans or {}).get(rid) if stage1 else None
                )
                return failed
            stage23_ms = (time.monotonic() - stage23_t0) * 1000.0
            finalized = _finalize_reasoner(
                rid,
                stage1.plan,
                stages_out["transcript"],
                t_start=parse_phase_t0,
                parse_ms=h["parse_ms"],
                seed=h.get("seed"),
            )
            finalized["_stage23_ms"] = stage23_ms
            finalized["stage2_receipt"] = stages_out.get("stage2_receipt")
            # ``submit_tour_plan`` carries the per-reasoner observation
            # flat list. The tour synthesizer reads these via
            # ``plans_from_tour_plans``; the broken filter drops any
            # reasoner whose observations reach no grounded leaf.
            tour_observations = stages_out.get("tour_plan_observations")
            if isinstance(tour_observations, list):
                finalized["tour_plan_observations"] = tour_observations
            # Per-reasoner Question forest from the tour plan (leaves
            # + compositions; ids prefixed with the reasoner tag). The
            # per-stop reasoner Reasoner scores any node it wants;
            # the end-of-tour reasoner reads the rolled-up scores.
            tour_questions = stages_out.get("questions")
            if isinstance(tour_questions, list):
                finalized["questions"] = list(tour_questions)
            # Stash the live Reasoner so the engine can drive per-stop
            # rounds against the same conversation post-compile. The
            # underscore prefix tells the checkpoint writer to drop it
            # from ``finalized/h*.json`` — the reasoner is a live object,
            # not JSON-serialisable. The engine reads this in
            # ``SearchLoop.update_compile`` after ``compile()`` returns.
            persistent_reasoner = stages_out.get("reasoner")
            if persistent_reasoner is not None:
                finalized["_persistent_reasoner"] = persistent_reasoner
                # Stash the Stage-1 plan beside the live reasoner so a
                # follow-on (delta) turn can reconstruct a Stage1Output
                # wrapping the same reasoner without re-running Stage 1.
                # Underscore-prefixed so the checkpoint writer drops it.
                finalized["_stage1_plan"] = dict(stage1.plan or {})
            if stages_out.get("dropped"):
                finalized["dropped"] = True
                finalized["dropped_reason"] = stages_out.get("dropped_reason")
                if not finalized.get("error"):
                    finalized["error"] = f"dropped: {stages_out.get('dropped_reason')}"
            _greedy_persist(finalized, (stage1_plans or {}).get(rid))
            return finalized

        def _on_cancel(h: dict, reason: str) -> dict:
            cancelled = self._build_cancelled_finalized(
                h, reason=reason, grid_shape=grid_shape
            )
            _greedy_persist(
                cancelled, (stage1_plans or {}).get(int(h["reasoner_id"]))
            )
            return cancelled

        return self._race_stages_2_3(
            parseable=parseable, run_one=_run_one, on_cancel=_on_cancel
        )

    # ------------------------------------------------------------------
    # Public entrypoint
    # ------------------------------------------------------------------

    def compile(
        self,
        inp: CompilerInput,
        *,
        reuse_reasoners: dict[int, Any] | None = None,
        reuse_plans: dict[int, dict] | None = None,
        delta_intel: str | None = None,
        synthesize: bool = True,
    ) -> dict:
        """Run one compile turn.

        ``reuse_reasoners`` + ``delta_intel`` drive a follow-on (delta) turn:
        instead of spawning fresh Stage-1 reasoners, the live persistent
        reasoners are wrapped as ``Stage1Output`` (Stage 1 LLM skipped) and
        ``delta_intel`` is fed into each reasoner's Stage-2 continuation so it
        updates its belief and re-commits a tour plan. The cheap concept
        union, ctx build, broken filter, and tour synthesis all run
        unchanged. Single-turn calls leave all three None.

        ``synthesize=False`` returns after the broken filter without
        re-synthesizing a whole tour or writing ``tour.json``: the result
        still carries the re-armed reasoners, ensemble, and per-reasoner
        observations. Used by a mid-flight follow-on, where the runner
        extends the live tour from the updated observations (preserving the
        flown prefix) rather than replacing it.
        """
        scene = list(inp.scene or [])
        gs = inp.grid_shape
        grid_shape: tuple[int, int] = (int(gs[0]), int(gs[1]))
        instruction = _build_instruction(inp.mission)
        if not instruction:
            return _empty_result(
                grid_shape,
                "no instruction in mission",
                error_kind="no_instruction",
            )

        t0 = time.monotonic()
        compile_started_at = time.time()
        tile_origin_xy = inp.tile_origin_xy or (0.0, 0.0)
        cell_size_m = inp.cell_size_m if inp.cell_size_m is not None else 5.0
        tile_georef = inp.tile_georef

        # Per-episode cache lifecycle. The world graph and SAM catalogue
        # are immutable across turns of one episode (only camera evidence
        # changes), so memoizing prebake-graph tool results within an
        # episode and seeding stage 1 with last turn's confirmed bindings
        # is safe. ``SEARCH_COMPILE_CACHE=0`` disables both caches for
        # A/B latency measurement.
        cache_enabled = os.environ.get("SEARCH_COMPILE_CACHE", "1") != "0"
        if not cache_enabled:
            self._tool_result_cache = None
            self._tool_cache_counters = None
            self._binding_cache = None
        else:
            if self._last_tile_name != inp.tile_name:
                self._tool_result_cache = {}
                self._binding_cache = {}
            elif self._tool_result_cache is None:
                self._tool_result_cache = {}
            if self._binding_cache is None:
                self._binding_cache = {}
            # Reset per-turn counters; the dict is shared with every
            # ``ToolContext`` built below so ``dispatch_tool`` increments
            # land here.
            self._tool_cache_counters = {"hits": 0, "misses": 0}
        self._last_tile_name = inp.tile_name

        self._last_stage123_race = None
        self._last_stage1_race = None
        self._last_stage2_first_m = None
        env_seed_base = os.environ.get("SEARCH_SEED_BASE")
        if env_seed_base is not None:
            seed_base = int(env_seed_base) & 0xFFFFFFFF
        else:
            seed_base = time.time_ns() & 0xFFFFFFFF
        # ``n`` is the launch count (fresh-context reasoners spawned in
        # Stage 1). Stage 1 and Stage 2/3 each run their own tail-statistic
        # race over those workers; the cutoffs are set independently per
        # stage because Stage 2/3 has much higher per-reasoner variance
        # than Stage 1.
        n = max(1, int(self.n_launch))

        resume_from = normalize_resume_from(inp.resume_from)
        ckpt = CheckpointStore(self.workdir, int(inp.step_idx))
        # Greedy profile snapshot — same shape as result["timing_detail"], but
        # written to <workdir>/compile/turn_NNNN/profile.json after each phase
        # so a crash mid-compile leaves the completed phases on disk.
        timing_detail: dict[str, dict] = {}
        if resume_from is not None:
            skipped = [
                p
                for p in ("stage1", "segment", "ingest")
                if should_skip(p, resume_from)
            ]
            log.info(
                "[checkpoint] turn=%04d resuming from %s, skipped: %s",
                ckpt.turn_id,
                resume_from,
                skipped,
            )

        log.info(
            "Generating %d critic/reasoners on instruction %r (model=%s); "
            "stage1 deadline=%.0fs, stage123 deadline=%.0fs",
            n,
            instruction[:80],
            self.model,
            float(self.stage1_deadline_s),
            float(self.stage123_deadline_s),
        )

        evidence_log = list(inp.evidence_log or [])
        evidence_brief = _render_evidence_brief(evidence_log)
        if evidence_log:
            log.info(
                "Multi-turn context: %d prior evidence items folded into intel packet",
                len(evidence_log),
            )

        prior_bindings: dict | None = None
        if self._binding_cache is not None and inp.tile_name:
            prior_bindings = self._binding_cache.get((inp.tile_name, instruction))
        prior_bindings_block = _render_bindings_block(prior_bindings)

        # ---- Phase: Stage 1 ----
        parse_phase_t0 = time.monotonic()
        if reuse_reasoners:
            # Follow-on (delta) turn: skip the Stage-1 LLM and wrap the
            # live persistent reasoners (each carrying its prior-turn
            # transcript) as Stage1Output so Stage 2/3 continues the same
            # conversation under the new intel. ``reuse_plans`` carries
            # each reasoner's prior Stage-1 plan (target_noun, anchors,
            # sam_concepts) so the concept union + prebake snap are stable.
            stage1_stubs = {}
            reasoners = []
            stage1_outputs: dict[int, Stage1Output] = {}
            stage1_plans = {}
            for rid, reasoner in reuse_reasoners.items():
                plan = dict((reuse_plans or {}).get(rid) or {})
                stage1_outputs[rid] = Stage1Output(
                    plan=plan,
                    reasoner=reasoner,
                    instruction=instruction,
                    transcript=[],
                )
                stage1_plans[rid] = plan
                reasoners.append(
                    {
                        "reasoner_id": rid,
                        "seed": None,
                        "parse_tree": _stage1_to_parse_tree_stub(plan),
                        "error": None,
                        "parse_ms": 0.0,
                    }
                )
            log.info(
                "Follow-on turn: reusing %d persistent reasoner(s) %s (Stage 1 "
                "skipped)",
                len(stage1_outputs),
                sorted(stage1_outputs.keys()),
            )
        elif should_skip("stage1", resume_from):
            stage1_stubs, reasoners, stage1_records = ckpt.read_stage1()
            stage1_outputs: dict[int, Stage1Output] = {}
            stage1_plans = {rid: rec.plan for rid, rec in stage1_records.items()}
        else:
            tile_summary = _build_tile_summary(
                scene=scene,
                grid_shape=grid_shape,
                inp_features=inp.features or {},
                tile_name=inp.tile_name,
                graph=inp.graph,
                cell_size_m=cell_size_m,
            )
            stage1_outputs, reasoners = self._run_stage1_parallel(
                instruction=instruction,
                tile_summary=tile_summary,
                evidence_brief=evidence_brief,
                n=n,
                seed_base=seed_base,
                prior_bindings_block=prior_bindings_block,
            )
            stage1_stubs = {}
            stage1_plans = {rid: s.plan for rid, s in stage1_outputs.items()}
            ckpt.write_stage1(stage1_outputs, reasoners)
        parse_phase_ms = (time.monotonic() - parse_phase_t0) * 1000
        parseable = [h for h in reasoners if h.get("parse_tree")]
        log.info(
            "Stage 1: %d/%d reasoners produced a plan in %.0fms",
            len(parseable),
            n,
            parse_phase_ms,
        )
        timing_detail["stage1"] = {
            "wall_ms": round(parse_phase_ms, 1),
            "per_reasoner_ms": [
                round(float(h.get("parse_ms") or 0.0), 1) for h in reasoners
            ],
        }
        if self._last_stage1_race is not None:
            timing_detail["stage1_race"] = dict(self._last_stage1_race)
        ckpt.write_profile(timing_detail)
        if not parseable:
            errs = [h.get("error") for h in reasoners if h.get("error")]
            return _empty_result(
                grid_shape,
                f"all {n} stage1 calls failed: {errs[:3]}",
                error_kind="stage1_all_failed",
                reason=f"{n}/{n} stage1 workers errored",
            )

        # ---- Phase: Stage 1.5 — concept union (string-dedup only; no
        # pre-flight SAM segment) ----
        sam_phase_t0 = time.monotonic()
        segment_stats: dict[str, float] = {}
        if should_skip("segment", resume_from):
            union_result, pre_segmented = ckpt.read_segment()
            union_concepts = list(union_result.union)
            final_map_lower = {
                raw.lower(): canonical.lower()
                for raw, canonical in union_result.raw_to_canonical.items()
            }
        else:
            union_result, pre_segmented = self._phase_segment(
                parseable=parseable,
                satellite_view=inp.satellite_view,
                stats_out=segment_stats,
            )
            union_concepts = list(union_result.union)
            final_map_lower = {
                raw.lower(): canonical.lower()
                for raw, canonical in union_result.raw_to_canonical.items()
            }
            ckpt.write_segment(union_result, pre_segmented)
            self._write_union_masks(pre_segmented or {}, inp.satellite_view)

        timing_detail["concept_union"] = {
            "wall_ms": round(float(segment_stats.get("concept_union_ms", 0.0)), 1),
        }
        timing_detail["segment"] = {
            "wall_ms": round(float(segment_stats.get("segment_ms", 0.0)), 1),
            "tiles": int(segment_stats.get("tiles", 0)),
            "raw_dets": int(segment_stats.get("raw_dets", 0)),
            "post_nms": int(segment_stats.get("post_nms", 0)),
        }
        ckpt.write_profile(timing_detail)

        # ---- Phase: ingest (always re-runs from pre_segmented; the
        # ObjectGraph mutations are not serialized — replaying ingest
        # against the engine-provided world-state graph is deterministic
        # and cheaper than persisting the graph). ----
        shared_sam_turn_cache: dict[str, dict] = {}
        per_concept_ingest_ms: dict[str, float] = {}
        ingest_ms = 0.0
        if union_concepts and pre_segmented is not None:
            ingest_t0 = time.monotonic()
            # Serverize the cupy mask-intersection when INGEST_SERVER_URL
            # is set so N concurrent benchmark workers queue on one
            # _state_lock instead of each spawning a ~2.8 GiB GPU spike.
            # The server runs the exact same _ingest_union_into_shared_graph
            # and returns a byte-identical graph snapshot; we rebind
            # inp.graph so every downstream read (incl. the
            # _per_concept_dedup sidecar below) is faithful.
            from worlds.search.world_state_ingest_client import (
                ingest_server_enabled,
                ingest_union_via_server,
            )

            if ingest_server_enabled():
                (
                    shared_sam_turn_cache,
                    dedup_stats,
                    per_concept_ingest_ms,
                    inp.graph,
                ) = ingest_union_via_server(
                    inp.graph,
                    pre_segmented=pre_segmented,
                    scene=scene,
                    grid_shape=grid_shape,
                    inp_features=inp.features or {},
                    tile_name=inp.tile_name,
                    robot_pose=inp.robot_pose,
                    tile_origin_xy=tile_origin_xy,
                    cell_size_m=cell_size_m,
                    satellite_view=inp.satellite_view,
                )
            else:
                (
                    shared_sam_turn_cache,
                    dedup_stats,
                    per_concept_ingest_ms,
                ) = _ingest_union_into_shared_graph(
                    inp.graph,
                    pre_segmented=pre_segmented,
                    scene=scene,
                    grid_shape=grid_shape,
                    inp_features=inp.features or {},
                    tile_name=inp.tile_name,
                    robot_pose=inp.robot_pose,
                    tile_origin_xy=tile_origin_xy,
                    cell_size_m=cell_size_m,
                    satellite_view=inp.satellite_view,
                )
            ingest_ms = (time.monotonic() - ingest_t0) * 1000.0
            log.info(
                "Shared union ingest: %d submitted, %d inserted, %d deduped in %.0fms",
                dedup_stats.get("n_submitted", 0),
                dedup_stats.get("n_inserted", 0),
                dedup_stats.get("n_deduped", 0),
                ingest_ms,
            )
            self._write_union_dedup_stats(
                dedup_stats,
                per_concept=inp.graph.__dict__.get("_per_concept_dedup")
                if inp.graph is not None
                else None,
            )
        timing_detail["ingest"] = {
            "wall_ms": round(ingest_ms, 1),
            "per_concept_ms": {
                c: round(float(ms), 1) for c, ms in per_concept_ingest_ms.items()
            },
        }
        ckpt.write_profile(timing_detail)

        # Targeted-profile escape hatch. ``SEARCH_STOP_AFTER=ingest`` makes
        # the compiler skip Stage 2/3, paint, and grade — all of which add
        # ~70 s of LLM/render work to a profile run that only cares about
        # ingest wall-time. Returns a minimal "ingest only" result so the
        # caller can still log timings; the belief surface is uniform
        # because no painter ran.
        _stop_after = os.environ.get("SEARCH_STOP_AFTER", "").strip().lower()
        if _stop_after == "ingest":
            log.info(
                "SEARCH_STOP_AFTER=ingest: returning after ingest phase "
                "(skipping Stage 2/3, paint, grade) — wall=%.1fms",
                ingest_ms,
            )
            return _empty_result(
                grid_shape,
                "SEARCH_STOP_AFTER=ingest; profile-only run",
                error_kind="stop_after_ingest",
            )
        if _stop_after and _stop_after not in ("", "none", "0", "false"):
            log.warning(
                "SEARCH_STOP_AFTER=%r is not a recognised phase; ignoring",
                _stop_after,
            )

        ctxs_by_rid: dict[int, ToolContext] = {}
        for h in parseable:
            rid = h["reasoner_id"]
            ctxs_by_rid[rid] = _build_per_reasoner_ctx(
                rid,
                h["parse_tree"],
                scene=scene,
                grid_shape=grid_shape,
                inp_features=inp.features or {},
                tile_name=inp.tile_name,
                graph=inp.graph,
                robot_pose=inp.robot_pose,
                tile_origin_xy=tile_origin_xy,
                cell_size_m=cell_size_m,
                satellite_view=inp.satellite_view,
                pre_segmented=pre_segmented,
                concept_canonical_map=final_map_lower,
                shared_sam_turn_cache=shared_sam_turn_cache,
                tool_result_cache=self._tool_result_cache,
                tool_cache_counters=self._tool_cache_counters,
            )
        sam_phase_ms = (time.monotonic() - sam_phase_t0) * 1000
        log.info(
            "SAM phase: %d reasoners prepped in %.0fms",
            len(parseable),
            sam_phase_ms,
        )

        # Greedy dashboard resources — computed once per turn so the
        # per-reasoner ``_greedy_persist`` path can stamp outline data
        # onto each ``dashboard_reports/h<i>.json`` the moment that
        # reasoner paints, without waiting for the grader + briefer.
        # Same data is recomputed at briefer time to keep
        # ``reasoner_reports.json`` self-contained.
        from worlds.search.parse_compile.scout_briefer import (
            load_cityrefer_contours,
            load_depth_pixel_outlines,
            load_sam_pixel_outlines,
        )

        _greedy_map_name: str | None = None
        if isinstance(inp.mission, dict):
            citynav_meta = inp.mission.get("citynav")
            if isinstance(citynav_meta, dict):
                cand = citynav_meta.get("map_name")
                if isinstance(cand, str) and cand:
                    _greedy_map_name = cand
            if _greedy_map_name is None:
                cand = inp.mission.get("map_name")
                if isinstance(cand, str) and cand:
                    _greedy_map_name = cand
        if _greedy_map_name is None and isinstance(inp.tile_name, str):
            if inp.tile_name.startswith("citynav::"):
                _greedy_map_name = inp.tile_name[len("citynav::") :]
        greedy_cityrefer_contours = load_cityrefer_contours(
            _greedy_map_name, inp.objects_json_path
        )
        # Any ctx's _feature_index points at the shared runtime graph
        # so pre_segmented matching is reasoner-independent.
        _greedy_shared_fi = None
        for _h_for_fi in parseable:
            _ctx_for_fi = ctxs_by_rid.get(int(_h_for_fi["reasoner_id"]))
            _fi = getattr(_ctx_for_fi, "_feature_index", None)
            if _fi:
                _greedy_shared_fi = _fi
                break
        greedy_sam_outlines = load_sam_pixel_outlines(
            ckpt.turn_root() / "union",
            _greedy_shared_fi,
            inp.satellite_view,
            float(cell_size_m),
        )
        # Depth-projected per-frame outlines (top priority on the
        # dashboard). Available the moment the drone has actually
        # observed an object; empty pre-flight when only the static
        # satellite SAM has run.
        greedy_depth_outlines = load_depth_pixel_outlines(
            inp.graph,
            inp.satellite_view,
        )

        # ---- Phase: Stage 2 (LLM tools + tour plan) ----
        resolve_phase_t0 = time.monotonic()
        stage23_ms_by_rid: dict[int, float] = {}
        if True:
            # Resume paths that skipped through ingest enter here:
            # stage1_stubs is populated and we rebuild fresh reasoner
            # agents from the saved plans before running the tool
            # loop. Live stage1_outputs take precedence when present
            # (full or stage1+segment runs).
            if not stage1_outputs and stage1_stubs:
                stage1_outputs = self._rebuild_stage1_from_stubs(
                    stubs=stage1_stubs,
                    parseable=parseable,
                )
            stream_prior_summary = None
            # Tour-preview metadata so each Stage 2/3 worker can drop a
            # greedy per-reasoner preview tile the moment it finishes.
            # Header (tile_bounds + altitude + intel_text) lands once
            # pre-race; per-reasoner previews land via _greedy_persist.
            preview_grid_h, preview_grid_w = (
                (int(grid_shape[0]), int(grid_shape[1])) if grid_shape else (0, 0)
            )
            preview_tile_x0, preview_tile_y0 = (
                (float(tile_origin_xy[0]), float(tile_origin_xy[1]))
                if tile_origin_xy
                else (0.0, 0.0)
            )
            preview_tile_bounds = (
                preview_tile_x0,
                preview_tile_y0,
                preview_tile_x0 + preview_grid_w * float(cell_size_m),
                preview_tile_y0 + preview_grid_h * float(cell_size_m),
            )
            # Tour altitude precedence: CompilerInput.start_altitude_m
            # (set by the runner via SearchLoop.update_compile's
            # altitude_m param) > sensor_config dict's altitude_m >
            # hardcoded 50 m fallback. Without the start_altitude_m
            # fallback, runners that pass a sensor_config string (not
            # a dict — the canonical shape for the gcs_search and SITL
            # co-sim paths) got the 50 m default regardless of the
            # cruise altitude they requested, and the viewpoint picker
            # ended up scoring poses at 50 m AGL even when 100 m+ was
            # asked for. Mirrors the resolver context's altitude_hint_m
            # precedence in tour_synth._build_viewpoint_request.
            preview_tour_altitude_m = 50.0
            start_alt = getattr(inp, "start_altitude_m", None)
            if start_alt is not None:
                try:
                    preview_tour_altitude_m = float(start_alt)
                except (TypeError, ValueError):
                    pass
            preview_sensor = getattr(inp, "sensor_config", None)
            if preview_sensor is None:
                preview_ws = getattr(inp, "world_state", None)
                preview_sensor = (
                    getattr(preview_ws, "sensor_config", None)
                    if preview_ws is not None
                    else None
                )
            if isinstance(preview_sensor, dict) and "altitude_m" in preview_sensor:
                try:
                    preview_tour_altitude_m = float(preview_sensor["altitude_m"])
                except (TypeError, ValueError):
                    pass
            try:
                ckpt.write_tour_preview_header(
                    {
                        "turn": int(ckpt.turn_id),
                        "operator_text": instruction,
                        "intel_text": instruction,
                        "tile_bounds": list(preview_tile_bounds),
                        "altitude_m": float(preview_tour_altitude_m),
                        "fallback_mode": "pre_synthesis_preview",
                    }
                )
            except Exception:
                log.exception("tour preview header write failed; non-fatal")

            # Aggressive pose pre-warming: each reasoner's
            # greedy-finalise hook fires pose resolution for its
            # observations the moment Stage 2/3 emits a tour plan, in
            # parallel with the cross-grader's LLM tool loop (which
            # runs downstream and can take 30s-3min). Exact-tuple
            # dedup is identical to the synthesiser's dedup so multiple
            # reasoners agreeing on a tuple dispatch one compute.
            try:
                from worlds.search.parse_compile.tour_synth import (
                    PoseCache,
                    rasterise_height_map,
                )

                prewarm_pose_cache: "PoseCache | None" = PoseCache(max_workers=4)
                try:
                    prewarm_height_map = rasterise_height_map(
                        inp.graph,
                        (preview_grid_h, preview_grid_w),
                    )
                except Exception:
                    log.debug(
                        "pre-warm rasterise_height_map failed; pre-warm "
                        "will run pure-geometry only",
                        exc_info=True,
                    )
                    prewarm_height_map = None
                self._compile_pose_cache = prewarm_pose_cache
                self._compile_prewarm_height_map = prewarm_height_map
                self._compile_prewarm_tile_bounds = preview_tile_bounds
                self._compile_prewarm_tour_altitude_m = preview_tour_altitude_m
            except Exception:
                log.exception(
                    "pose pre-warm setup failed; synthesiser will resolve "
                    "poses serially after the grader"
                )
                prewarm_pose_cache = None
                self._compile_pose_cache = None

            finalized = self._run_stages_2_3_parallel(
                observation_backend=inp.observation_backend,
                stage1_outputs=stage1_outputs,
                ctxs_by_rid=ctxs_by_rid,
                parseable=parseable,
                scene=scene,
                grid_shape=grid_shape,
                parse_phase_t0=parse_phase_t0,
                robot_pose=inp.robot_pose,
                tile_origin_xy=tile_origin_xy,
                cell_size_m=cell_size_m,
                sam_concept_union=list(union_concepts),
                tile_georef=tile_georef,
                ckpt=ckpt,
                stage1_plans=stage1_plans,
                pose_cache=prewarm_pose_cache,
                prewarm_height_map=self._compile_prewarm_height_map,
                prewarm_tile_bounds=preview_tile_bounds,
                prewarm_sensor_config=preview_sensor,
                instruction=instruction,
                evidence_log=evidence_log,
                prior_belief_summary=stream_prior_summary,
                seed_base=seed_base,
                cityrefer_contours=greedy_cityrefer_contours,
                sam_outlines_by_fid=greedy_sam_outlines,
                depth_outlines_by_fid=greedy_depth_outlines,
                tour_altitude_m=preview_tour_altitude_m,
                delta_intel=delta_intel,
            )
            # Drain profile-only fields. Per-reasoner finalized
            # checkpoints were already written greedily inside the
            # thread pool (they filter underscore-prefixed keys), so
            # there's no batch write here on the fresh-compile path.
            stage23_ms_by_rid = {
                int(f["reasoner_id"]): float(f.pop("_stage23_ms", 0.0))
                for f in finalized
            }
        resolve_phase_ms = (time.monotonic() - resolve_phase_t0) * 1000
        log.info(
            "Stage 2: %d reasoners in %.0fms",
            len(parseable),
            resolve_phase_ms,
        )
        # Greedy stage2_3 snapshot in HID order (zeros for resume paths).
        _s23_per_hyp = [
            round(stage23_ms_by_rid.get(int(h["reasoner_id"]), 0.0), 1)
            for h in reasoners
        ]
        timing_detail["stage2_3"] = {
            "wall_ms": round(sum(_s23_per_hyp), 1),
            "per_reasoner_ms": _s23_per_hyp,
        }
        if self._last_stage123_race is not None:
            timing_detail["stage123_race"] = dict(self._last_stage123_race)
        if self._last_stage2_first_m is not None:
            timing_detail["stage2_first_m"] = dict(self._last_stage2_first_m)
        ckpt.write_profile(timing_detail)

        # Reasoners cancelled by the short-m@k cull finish Stage 2 with no
        # tour observations; their full finalized record (cancelled=True,
        # cull_reason) is written greedily to disk but is not in the
        # returned in-memory ``finalized`` list. Recover the cull set from
        # the race summary so the backfilled stub carries the flag and the
        # broken-vs-culled accounting below distinguishes a deliberate cull
        # from a genuinely broken plan.
        _race_summary = self._last_stage2_first_m or self._last_stage123_race or {}
        _culled_set = {
            int(r)
            for r in (
                _race_summary.get("cancelled_reasoners")
                or _race_summary.get("cancelled_indices")
                or []
            )
        }
        for h in reasoners:
            if h.get("parse_tree"):
                continue
            if any(
                int(f["reasoner_id"]) == int(h["reasoner_id"]) for f in finalized
            ):
                continue
            stub = {
                "reasoner_id": h["reasoner_id"],
                "seed": h.get("seed"),
                "program": None,
                "receipt": None,
                "error": h.get("error"),
            }
            if int(h["reasoner_id"]) in _culled_set:
                stub["cancelled"] = True
                stub["cull_reason"] = "stage2_3_cancelled"
            finalized.append(stub)
        finalized.sort(key=lambda x: x["reasoner_id"])

        # ---- Phase: Broken filter (deterministic) ----
        grade_t0 = time.monotonic()
        grader_out = self._phase_grade(finalized=finalized)
        grade_ms = (time.monotonic() - grade_t0) * 1000
        timing_detail["grade"] = {"wall_ms": round(grade_ms, 1)}
        ckpt.write_profile(timing_detail)

        alive_rids = [int(h) for h in (grader_out.get("alive_rids") or [])]
        broken_rids_set: set[int] = {
            int(h) for h in (grader_out.get("broken_rids") or [])
        }
        # Short-m@k culls land in broken_rids_set (their cancelled record
        # carries no observations), but they are a deliberate cancellation,
        # not a genuinely broken plan. Recover them from the race summary
        # (authoritative) rather than the per-record flag, which the
        # in-memory finalized list does not reliably carry.
        culled_rids = sorted(_culled_set & broken_rids_set)
        genuine_broken = len(broken_rids_set) - len(culled_rids)
        log.info(
            "Reasoners finalized: %d alive / %d broken / %d culled (short-m@k): %s / %d total",
            len(alive_rids),
            genuine_broken,
            len(culled_rids),
            culled_rids,
            n,
        )

        # Best reasoner = lowest reasoner_id among alive (deterministic
        # tie-break). When alive is empty, the runtime pre-flight gate
        # aborts before takeoff.
        if alive_rids:
            best_rid_int = min(alive_rids)
            best = next(h for h in finalized if int(h["reasoner_id"]) == best_rid_int)
        elif finalized:
            best = finalized[0]
        else:
            errs = [h.get("error") for h in finalized if h.get("error")]
            return _empty_result(
                grid_shape,
                f"all {n} reasoners broken (no grounded tour-plan observations): {errs[:3]}",
                error_kind="all_reasoners_broken",
                reason=f"{n}/{n} reasoners broken at stage 2/3",
            )

        # Always cache the best reasoner's bindings for the next turn.
        # No quality threshold: the runtime reasoner lifecycle owns
        # whether the binding survives.
        binding_seed_hits = 1 if prior_bindings is not None else 0
        binding_rebinds = 0
        if self._binding_cache is not None and inp.tile_name:
            best_rid = best["reasoner_id"]
            best_plan = stage1_plans.get(best_rid)
            new_bindings = _extract_winner_bindings(
                best_plan, best.get("program"), source_turn=int(inp.step_idx)
            )
            if new_bindings is not None:
                if prior_bindings is not None:
                    prior_fid = prior_bindings.get("target_feature_id")
                    new_fid = new_bindings.get("target_feature_id")
                    if prior_fid and new_fid and prior_fid != new_fid:
                        binding_rebinds += 1
                self._binding_cache[(inp.tile_name, instruction)] = new_bindings

        if cache_enabled:
            counters = self._tool_cache_counters or {}
            hits = int(counters.get("hits", 0))
            misses = int(counters.get("misses", 0))
            log.info(
                "tool cache: %d hits / %d misses; binding cache: %d seed hits / %d rebinds",
                hits,
                misses,
                binding_seed_hits,
                binding_rebinds,
            )
            timing_detail["compile_cache"] = {
                "tool_hits": hits,
                "tool_misses": misses,
                "binding_seed_hits": binding_seed_hits,
                "binding_rebinds": binding_rebinds,
            }
            ckpt.write_profile(timing_detail)

        resolver_evidence: list[EvidenceItem] = []

        elapsed = time.monotonic() - t0

        result: dict = {
            "reasoners": finalized,
            "ensemble": {
                "n_reasoners": n,
                "alive_rids": list(alive_rids),
                "broken_rids": sorted(broken_rids_set),
                "best_reasoner_id": best["reasoner_id"],
            },
            "alive_rids": list(alive_rids),
            "broken_rids": sorted(broken_rids_set),
            "best_reasoner_id": best["reasoner_id"],
            "instruction": instruction,
            "mission": inp.mission,
            "model": self.model,
            "program": best.get("program"),
            "receipt": best.get("receipt"),
            "resolver_evidence": resolver_evidence,
            "sam_concepts_union": list(union_concepts),
            "sam_concepts_union_specs": [
                {"class": s.get("class"), "roles": list(s.get("roles") or [])}
                for s in (union_result.union_specs or [])
            ],
            "discriminators_union": _build_discriminators_union(parseable),
            "unresolved_anchors": [],
            "warnings": [],
            "timing_ms": {
                "parse_phase": round(parse_phase_ms, 1),
                "sam_phase": round(sam_phase_ms, 1),
                "resolve_phase": round(resolve_phase_ms, 1),
                "broken_filter": round(grade_ms, 1),
                "total": round(elapsed * 1000, 1),
            },
            "timing_detail": dict(timing_detail),
            "compile_started_at": compile_started_at,
            "compile_finished_at": time.time(),
        }

        if not synthesize:
            # Mid-flight follow-on (delta) turn: the reasoners have re-armed
            # their observations; skip the whole-tour re-synthesis and the
            # tour.json write so the in-flight tour is not replaced. The
            # runner extends the live FeatureTour from these observations.
            log.info(
                "compile: synthesize=False (follow-on); returning %d "
                "alive reasoners without re-synthesizing the tour",
                len(alive_rids),
            )
            return result

        # Emit the synthesized tour artefact alongside the existing belief
        # output. ``receipt_to_plan`` adapts each finalized reasoner's
        # Stage 2 receipt into a ReasonerPlan with one waypoint per
        # resolved candidate; the synthesizer then dedups + orders the
        # merged waypoint set by a shortest straight-line path.
        # plan_score is sourced from the
        # grader's existing alpha until the grader prompt rewrite lands.
        try:
            from worlds.search.parse_compile.receipt_to_plan import (
                plans_from_finalized,
                plans_from_tour_plans,
            )
            from worlds.search.parse_compile.tour_synth import (
                TourSynthesizerConfig,
                reasoner_plan_to_dict,
                rasterise_height_map,
                synthesize_tour,
            )

            grid_h, grid_w = (
                (int(grid_shape[0]), int(grid_shape[1])) if grid_shape else (0, 0)
            )
            tile_x0, tile_y0 = (
                (float(tile_origin_xy[0]), float(tile_origin_xy[1]))
                if tile_origin_xy
                else (0.0, 0.0)
            )
            tile_bounds = (
                tile_x0,
                tile_y0,
                tile_x0 + grid_w * float(cell_size_m),
                tile_y0 + grid_h * float(cell_size_m),
            )

            # Tour altitude precedence: CompilerInput.start_altitude_m
            # (set by the runner via SearchLoop.update_compile's
            # altitude_m param) > sensor_config dict's altitude_m >
            # 50 m fallback. Matches the preview altitude path above.
            tour_altitude_m = 50.0
            start_alt = getattr(inp, "start_altitude_m", None)
            if start_alt is not None:
                try:
                    tour_altitude_m = float(start_alt)
                except (TypeError, ValueError):
                    pass
            sensor = getattr(inp, "sensor_config", None)
            if sensor is None:
                ws = getattr(inp, "world_state", None)
                sensor = getattr(ws, "sensor_config", None) if ws is not None else None
            if isinstance(sensor, dict) and "altitude_m" in sensor:
                try:
                    tour_altitude_m = float(sensor["altitude_m"])
                except (TypeError, ValueError):
                    pass

            # ``SEARCH_VIEWPOINT_COLLECTIVE=0`` opts out of the CP-SAT
            # collective-cover planner. Useful for high-altitude runs
            # where one large target's coverage threshold exceeds what
            # the picker's chosen poses can hit (a stadium-sized target
            # at 100 m AGL), which would otherwise produce zero stops.
            # Single-pose pick is the legacy fallback.
            import os as _os

            _collective = (
                _os.environ.get("SEARCH_VIEWPOINT_COLLECTIVE", "1").strip().lower()
                not in ("0", "false", "no", "off")
            )
            tour_cfg = TourSynthesizerConfig(
                voxel_picker_altitude_m=float(tour_altitude_m),
                viewpoint_collective=_collective,
            )
            start_xy_for_tour: tuple[float, float] = (
                float(tile_bounds[0] + 0.5 * (tile_bounds[2] - tile_bounds[0])),
                float(tile_bounds[1] + 0.5 * (tile_bounds[3] - tile_bounds[1])),
            )
            robot_pose = getattr(inp, "robot_pose", None)
            if robot_pose is not None:
                try:
                    start_xy_for_tour = (
                        float(robot_pose.x),
                        float(robot_pose.y),
                    )
                except AttributeError:
                    pass

            # ``alive_rids`` (from the broken filter) is the canonical
            # set of reasoners that contribute to the tour. Build a
            # filtered list whose order matches HID order, stashing each
            # reasoner's Stage 1 plan inline (stage1_plans is keyed by
            # reasoner_id, not included in the finalized dict by
            # default).
            alive_rid_set = set(alive_rids)
            valid_finalized = [
                dict(h)
                for h in finalized
                if int(h.get("reasoner_id", -1)) in alive_rid_set
                and not h.get("dropped")
            ]
            for vh in valid_finalized:
                rid = vh.get("reasoner_id")
                if rid is None:
                    continue
                plan_from_stage1 = (stage1_plans or {}).get(int(rid))
                if isinstance(plan_from_stage1, dict):
                    vh["plan"] = plan_from_stage1

            # Rasterise a per-tile height map from the runtime graph so
            # the resolver can occlusion-check viewpoints against the
            # candidate's neighbours. Build is O(sum of node cell
            # counts); typical block ~1 ms.
            try:
                height_map_for_resolver = rasterise_height_map(
                    inp.graph, (grid_h, grid_w)
                )
            except Exception:
                log.debug(
                    "rasterise_height_map failed; visibility resolver "
                    "will fall back to fixed-standoff geometry",
                    exc_info=True,
                )
                height_map_for_resolver = None

            # Prefer the reasoner's structured tour_plan_observations
            # (submit_tour_plan output) when present. The legacy
            # receipt-based adapter (plans_from_finalized) is the
            # fallback for resumed runs that predate the cut-over.
            has_tour_plan_observations = any(
                isinstance(h.get("tour_plan_observations"), list)
                and h.get("tour_plan_observations")
                for h in valid_finalized
            )
            if has_tour_plan_observations:
                plans = plans_from_tour_plans(
                    finalized=valid_finalized,
                    altitude_m=tour_altitude_m,
                    intel_text=instruction,
                )
            else:
                plans = plans_from_finalized(
                    finalized=valid_finalized,
                    runtime_graph=inp.graph,
                    bounds=tile_bounds,
                    cell_size_m=float(cell_size_m),
                    altitude_m=tour_altitude_m,
                    intel_text=instruction,
                    height_map=height_map_for_resolver,
                    sensor_config=sensor,
                )

            # Parallel per-reasoner target_noun list (for tour.json's
            # per_reasoner_plans section + dashboard tile titles).
            target_nouns_by_plan: list[str | None] = []
            for i, vh in enumerate(valid_finalized):
                plan_dict = vh.get("plan") if isinstance(vh.get("plan"), dict) else None
                tn = None
                if plan_dict:
                    tn = plan_dict.get("target_noun")
                target_nouns_by_plan.append(tn if isinstance(tn, str) else None)
            tour_stops = synthesize_tour(
                plans=plans,
                runtime_graph=inp.graph,
                start_xy=start_xy_for_tour,
                bounds=tile_bounds,
                cell_size_m=float(cell_size_m),
                cfg=tour_cfg,
                operator_text=instruction,
                intel_text=instruction,
                utility_text="",
                turn=int(ckpt.turn_id),
                height_map=height_map_for_resolver,
                sensor_config=sensor,
                pose_cache=getattr(self, "_compile_pose_cache", None),
                observation_backend=inp.observation_backend,
                start_altitude_m=getattr(inp, "start_altitude_m", None),
                ortho_ground_z_m=getattr(inp, "ortho_ground_z_m", None),
            )
            per_reasoner_plans = [
                reasoner_plan_to_dict(
                    plan,
                    target_noun=target_nouns_by_plan[i]
                    if i < len(target_nouns_by_plan)
                    else None,
                    observation_backend=inp.observation_backend,
                    runtime_graph=inp.graph,
                    bounds=tile_bounds,
                    cell_size_m=float(cell_size_m),
                    cfg=tour_cfg,
                    height_map=height_map_for_resolver,
                    sensor_config=sensor,
                )
                for i, plan in enumerate(plans)
            ]
            ckpt.write_tour(
                tour_stops,
                header={
                    "turn": int(ckpt.turn_id),
                    "operator_text": instruction,
                    "intel_text": instruction,
                    "utility_text": "",
                    "spatial_scope": None,
                    "altitude_m": float(tour_altitude_m),
                    "tile_bounds": list(tile_bounds),
                    "start_xy": list(start_xy_for_tour),
                    "ordering_policy": "shortest_hamiltonian_path",
                    "per_reasoner_plans": per_reasoner_plans,
                    "fallback_mode": (
                        "no_plans"
                        if not plans
                        else ("empty_after_synthesis" if not tour_stops else None)
                    ),
                },
            )
            # Mirror the empty-tour signal onto the result dict as
            # ``error_kind`` / ``reason`` so downstream (predictions.jsonl,
            # SPA) can branch on a stable tag. Deliberately do NOT set
            # ``error``: that key gates ``agentic.py``'s ``last_intel_text``
            # update (see ``agentic.py:2558``), so setting it on the
            # empty-tour path would force the next frame to re-compile
            # the same instruction against the same world state and
            # produce the same empty result. The compile here did run
            # to completion; the empty tour is the result.
            if not tour_stops:
                if not plans:
                    detail = f"{len(valid_finalized)} finalized; receipt_to_plan yielded none"
                else:
                    from worlds.search.parse_compile.tour_synth import (
                        is_reasoner_plan_broken,
                    )

                    broken = sum(1 for p in plans if is_reasoner_plan_broken(p))
                    detail = f"{broken}/{len(plans)} reasoners broken"
                result["error_kind"] = "no_resolvable_observation"
                result["reason"] = detail
                result.setdefault("warnings", []).append(
                    f"no_resolvable_observation: {detail}"
                )
                log.warning(
                    "tour synthesis emitted no stops [no_resolvable_observation]: %s",
                    detail,
                )
        except Exception as exc:
            from worlds.drone_utils.cuda_device import (
                gpu_mem_snapshot,
                is_cuda_oom,
                util_cuda_device,
            )

            from worlds.search.parse_compile.errors import CompileInfraError

            if is_cuda_oom(exc):
                dev = util_cuda_device()
                mem = gpu_mem_snapshot(dev)
                dev_str = mem.get("device", str(dev))
                log.error(
                    "tour synthesis hit a CUDA device fault during pose "
                    "resolution: %r. This is an INFRASTRUCTURE failure "
                    "(GPU OOM / device error on %s), NOT a model or "
                    "grounding miss -- the reasoners were valid. GPU "
                    "mem: %s. Re-run with DRONE_UTIL_CUDA_DEVICE pointed "
                    "at a free GPU.",
                    exc,
                    dev_str,
                    mem,
                )
                raise CompileInfraError(
                    f"pose-resolution CUDA fault: {exc}",
                    cause_tag="pose_resolution_oom",
                    device=dev_str,
                    mem_snapshot=mem,
                ) from exc
            log.exception("tour artefact emission failed; non-fatal")

        return result

    # ------------------------------------------------------------------
    # Phase helpers (called from compile())
    # ------------------------------------------------------------------

    def _phase_segment(
        self,
        *,
        parseable: list[dict],
        satellite_view: object | None,
        stats_out: dict[str, float] | None = None,
    ) -> tuple[ConceptUnionResult, dict[str, list] | None]:
        """Run the cross-reasoner concept unionizer.

        Returns ``(union_result, None)``. ``pre_segmented`` is always
        ``None`` — the historical SAM 3.1 image-mode call against the
        satellite tile has been removed for CityNav protocol fairness
        (the drone must discover features in flight, not from a
        privileged top-down peek). The concept-union string-dedup step
        stays because it is cheap and the dashboard surfaces its chips.
        ``satellite_view`` is accepted for signature compatibility and
        ignored.

        Greedy-writes the dashboard-facing ``segment_summary.json`` so
        the union concept chips surface immediately. When ``stats_out``
        is provided, fills it with ``concept_union_ms`` for telemetry.
        Other historical keys (``segment_ms``, ``tiles``, ``raw_dets``,
        ``post_nms``) default to 0 on the caller side and are no
        longer written here.
        """
        del satellite_view  # unused; see docstring
        per_reasoner_specs: dict[int, list[tuple[str, str]]] = {
            h["reasoner_id"]: _extract_reasoner_concepts(h["parse_tree"])
            for h in parseable
        }
        proposals: dict[str, list[tuple[str, str]]] = {
            f"r{rid}": list(specs)
            for rid, specs in per_reasoner_specs.items()
            if specs
        }
        raw_count = sum(len(v) for v in proposals.values())

        from worlds.search.parse_compile.concept_union import ConceptUnionBuilder

        union_builder = ConceptUnionBuilder()
        union_t0 = time.monotonic()
        union_result = union_builder.build(proposals)
        if stats_out is not None:
            stats_out["concept_union_ms"] = (time.monotonic() - union_t0) * 1000.0

        union_concepts = list(union_result.union)
        union_mutations = {
            tid: dict(per) for tid, per in union_result.mutations.items()
        }
        log.info(
            "Concept union: %d raw -> %d canonical",
            raw_count,
            len(union_concepts),
        )

        if union_concepts:
            self._write_union_summary(
                union_concepts,
                per_concept_counts=None,
                mutations=union_mutations,
                raw_to_canonical=dict(union_result.raw_to_canonical),
                segment_status="disabled",
                union_specs=list(union_result.union_specs or []),
            )
        return union_result, None

    def _phase_grade(self, *, finalized: list[dict]) -> dict:
        """Deterministic alive/broken partition over the finalized reasoners.

        A reasoner is broken iff it has zero ``tour_plan_observations``
        or every observation's ``question_ids`` references zero leaves
        with a non-empty ``referent_fid`` on the question tree. Alive
        reasoners contribute observations to the tour synth.

        The runtime pilot (examiner + per-stop reasoner round) owns
        target-yes decisions against live perception evidence; the
        broken filter is the only pre-flight signal the tour synth
        needs.
        """
        from worlds.search.parse_compile.receipt_to_plan import plans_from_tour_plans
        from worlds.search.parse_compile.tour_synth import is_reasoner_plan_broken

        plans = plans_from_tour_plans(finalized=finalized, altitude_m=0.0)
        alive_rids: list[int] = []
        broken_rids: list[int] = []
        for h, plan in zip(finalized, plans):
            rid = int(h["reasoner_id"])
            if h.get("dropped") or is_reasoner_plan_broken(plan):
                broken_rids.append(rid)
            else:
                alive_rids.append(rid)
        broken_set = set(broken_rids)
        # Distinguish short-m@k culls (deliberate cancellation, no
        # observations) from genuinely broken plans using the race summary.
        _race = self._last_stage2_first_m or self._last_stage123_race or {}
        _culled = {
            int(r)
            for r in (
                _race.get("cancelled_reasoners")
                or _race.get("cancelled_indices")
                or []
            )
        }
        culled_rids = sorted(_culled & broken_set)
        log.info(
            "Broken filter: %d alive, %d broken / %d culled (short-m@k) "
            "(alive=%s broken=%s culled=%s)",
            len(alive_rids),
            len(broken_rids) - len(culled_rids),
            len(culled_rids),
            alive_rids,
            sorted(broken_set - _culled),
            culled_rids,
        )
        return {"alive_rids": alive_rids, "broken_rids": broken_rids}

    def _rebuild_stage1_from_stubs(
        self,
        *,
        stubs: dict[int, Stage1Stub],
        parseable: list[dict],
    ) -> dict[int, Stage1Output]:
        """Materialise live agents from saved stubs for the resume path.

        Used when ``--resume-from=stage3``: the saved Stage-1 plans drive
        Stage 2/3, but the original reasoner/critic conversation history
        was never serialized. Fresh agents start with system prompts only;
        Stage 2's tools packet provides ``plan_summary`` explicitly so
        the reasoner does not need a Stage-1 transcript to proceed.
        """
        out: dict[int, Stage1Output] = {}
        for h in parseable:
            rid = int(h["reasoner_id"])
            stub = stubs.get(rid)
            if stub is None:
                continue
            seed = h.get("seed")
            seed_int = int(seed) if isinstance(seed, int) else None
            out[rid] = stub.rebuild_for_stage2_3(
                vllm_url=self.vllm_url,
                model=self.model,
                api_key=self.api_key,
                seed=seed_int,
                reasoner_index=rid,
                sensor_description=self.sensor_description,
            )
        return out
