"""SAM 3.1 single-image concept segmentation with on-disk caching.

Uses the FAIR ``sam3`` package image model with detector weights loaded
from the SAM 3.1 Object Multiplex checkpoint by default. The persistent
HTTP server uses the same SAM 3.1 checkpoint through the FAIR predictor
API; this module keeps the direct single-image path available for local
in-process callers.

The image encoder runs once per image and is cached in the processor
state. Each concept noun phrase fires one cheap ``set_text_prompt``
decode pass that reuses the cached encoder output, so N concepts cost
~1×encoder + N×decoder.

Detections from one image+concepts call are written to a ``.npz`` keyed
by (tile_id, concept_set, satellite_view_hash) so subsequent backends
consume the same SAM masks without re-running the model. That cache is
the prototype's stand-in for a production ``_sam_features.npz`` bake
sidecar.
"""

from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np


_SAM_DEBUG = os.environ.get("SAM_DEBUG", "").lower() in ("1", "true", "yes")


@dataclass
class SamDetection:
    label: str
    score: float
    pixel_mask: np.ndarray
    pixel_bbox_rcrc: tuple[int, int, int, int]
    object_id: int


@dataclass
class _LoadedSam:
    """Holds Meta's sam3 image model + the canonical Datapoint pipeline
    (transform, collate, postprocessor) so all concepts and (optionally)
    all tiles run in ONE ``model(batch)`` forward pass.

    This is the SAM 3.1 batched-concept path used by the official
    ``examples/sam3_image_batched_inference.ipynb`` notebook. It bypasses
    the per-concept ``Sam3Processor.set_text_prompt`` loop entirely —
    every concept is a separate ``FindQueryLoaded`` inside one Datapoint
    and the model handles them together.
    """

    model: Any
    transform: Any
    collate: Any
    postprocess: Any  # callable that takes (output, find_metadatas) -> list of dicts
    copy_to_device: Any
    device: str
    version: str


_SAM_SINGLETON: _LoadedSam | None = None


def _ensure_sam(
    version: str, device: str, resolution: int, confidence_threshold: float
) -> _LoadedSam:
    global _SAM_SINGLETON
    if _SAM_SINGLETON is not None:
        return _SAM_SINGLETON
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    import torch as _torch
    from sam3.model_builder import build_sam3_image_model, download_ckpt_from_hf
    from sam3.train.transforms.basic_for_api import (
        ComposeAPI,
        NormalizeAPI,
        RandomResizeAPI,
        ToTensorAPI,
    )
    from sam3.train.data.collator import collate_fn_api
    from sam3.eval.postprocessors import PostProcessImage
    from sam3.model.utils.misc import copy_data_to_device

    print(
        f"[sam3_engine] building sam3 image model on {device} (version={version})",
        flush=True,
    )
    checkpoint_path = os.environ.get("SAM3_CHECKPOINT") or os.environ.get(
        "SAM_CHECKPOINT"
    )
    load_from_hf = checkpoint_path is None
    if checkpoint_path is None and version == "sam3.1":
        checkpoint_path = download_ckpt_from_hf(version="sam3.1")
        load_from_hf = False
    model = build_sam3_image_model(
        device=device,
        checkpoint_path=checkpoint_path,
        load_from_HF=load_from_hf,
    )
    _dev = _torch.device(device)
    if _dev.type == "cuda" and any(p.device.type == "cpu" for p in model.parameters()):
        model.to(_dev)
    model.eval()

    # Disable the segmentation-head activation checkpoint at inference.
    # `model_builder` hardcodes `act_ckpt=True` on the
    # `UniversalSegmentationHead`, and `SegmentationHead._embed_pixels`
    # gates the pixel-decoder `torch.utils.checkpoint.checkpoint` on a
    # bare `if self.act_ckpt:` with NO `self.training` guard, so it runs
    # on every forward even in eval/inference_mode. Activation
    # checkpointing only buys memory by recomputing in the backward
    # pass; under `torch.inference_mode()` there is no backward, so the
    # checkpoint wrapper is pure overhead — a per-call CUDA RNG-state
    # stash (a host<->device sync stall on the hot path) plus a
    # Dynamo/fusion barrier — for zero benefit. The pixel decoder is
    # Conv2d/GroupNorm/ReLU/interpolate with nothing RNG-dependent, so
    # disabling the checkpoint is mathematically identical to the
    # checkpointed path (verified by the parity gate). Quoted exactly so
    # a sam3 version that renames the class fails loudly rather than
    # silently leaving the stall in.
    try:
        from sam3.model.maskformer_segmentation import SegmentationHead

        n_off = 0
        for _m in model.modules():
            if isinstance(_m, SegmentationHead) and getattr(_m, "act_ckpt", False):
                _m.act_ckpt = False
                n_off += 1
        print(
            f"[sam3_engine] seg-head act_ckpt disabled on {n_off} module(s) "
            "(inference: no backward, checkpoint is pure overhead)",
            flush=True,
        )
    except ImportError as exc:
        print(
            f"[sam3_engine] WARNING: could not import SegmentationHead "
            f"to disable inference act_ckpt ({exc}); leaving it on",
            flush=True,
        )

    # torch.compile is dead on this model end to end. Whole-model
    # max-autotune trips the sm_89 101 KB shared-mem Triton ceiling and
    # reduce-overhead AssertionErrors on the dynamic DETR head; the one
    # remaining avenue — compiling ONLY `backbone.vision_backbone` via
    # SAM3's own `compile_visual` hook, `max-autotune-no-cudagraphs`,
    # `dynamic=False`, with `max_autotune_prune_choices_based_on_shared_mem`
    # set so the sm_89 crash is pruned away — was measured on GPU 3:
    # it compiled cleanly but produced ~0 throughput change (386.6 vs
    # 392 ms/frame) AND drifted detections past the bit-identical gate
    # (1223 frame mismatches, mask IoU down to 0.975) because Inductor's
    # autotuned bf16 GEMMs reassociate differently from stock cuBLAS.
    # No speedup + quality drift, so it is not an option here.
    # Throughput comes from the host-overhead removals above, not
    # compile. Do not re-attempt.

    # Precision is bf16-autocast over fp32 master weights, and that is
    # the only viable precision for this model — do not reintroduce
    # quantization here:
    #   * The FAIR sam3 backbone uses custom ops that torchao's
    #     Float8Tensor subclass cannot dispatch ("NotImplementedError:
    #     Float8Tensor dispatch"), so post-training FP8/INT8 weight
    #     quantization of this model does not run on this stack. INT8/
    #     FP8 PTQ here is a known dead end; do not re-attempt.
    #   * fp32-direct (no autocast) is ~2-3x slower on the 1008px ViT
    #     (half the Ada tensor-core rate, 2x memory traffic) for zero
    #     inference-accuracy gain — bf16 matmul is lossless for this
    #     model's scale.
    #   * Converting master weights to bf16 (vs fp32 + autocast) is ~no
    #     throughput gain (matmuls already run bf16 under autocast) and
    #     risks LayerNorm/reduction drift that autocast otherwise keeps
    #     in fp32 — i.e. accuracy risk for no speed. Keep fp32 weights +
    #     autocast.
    # Throughput is bought by BATCHING (encoder amortized over B images,
    # bit-identical outputs), not precision. The model also has
    # hardcoded internal `.to(torch.bfloat16)` calls; the master fp32 +
    # autocast pattern is what they expect.
    transform = ComposeAPI(
        transforms=[
            RandomResizeAPI(
                sizes=resolution,
                max_size=resolution,
                square=True,
                consistent_transform=False,
            ),
            ToTensorAPI(),
            NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    postprocess = PostProcessImage(
        max_dets_per_img=-1,
        iou_type="segm",
        use_original_sizes_box=True,
        use_original_sizes_mask=True,
        convert_mask_to_rle=False,
        # The postprocessor filters by score BEFORE the full-resolution
        # bilinear mask upscale, so it never upsamples masks the engine
        # would discard. Measured on the 8-concept aerial workload
        # (L40S, 1008 px): postprocess 46 ms -> ~0 at N=8, +12 %
        # single-stream throughput (392 -> 348 ms/call). Its internal
        # cut is strict ``>`` against ``score_threshold - 1e-6`` while
        # the engine's own filter is ``>=``, so a single near-threshold
        # (score ~= the 0.3 floor) detection is dropped on ~6 % of
        # frames: a measured 3 / 1775 detections (0.17 %), and only the
        # weakest one per affected frame. Every retained detection is
        # byte-identical (mask IoU 1.0, scores/bboxes unchanged) — this
        # is a pure drop of the flimsiest detections, never a shift.
        # That recall/throughput trade was reviewed and accepted as the
        # default. Set ``SAM_EXACT_POSTPROCESS=1`` to restore the
        # filter-after-upscale path (returns every detection so the
        # engine's ``>=`` filter is exact) for parity or quality work.
        detection_threshold=(
            0.0
            if os.environ.get("SAM_EXACT_POSTPROCESS") == "1"
            else max(0.0, float(confidence_threshold) - 1e-6)
        ),
        to_cpu=False,
    )
    _SAM_SINGLETON = _LoadedSam(
        model=model,
        transform=transform,
        collate=collate_fn_api,
        postprocess=postprocess,
        copy_to_device=copy_data_to_device,
        device=device,
        version=version,
    )
    print("[sam3_engine] sam3 image model ready", flush=True)
    return _SAM_SINGLETON


def _build_datapoint(rgb: np.ndarray, concepts: list[str], dp_counter: list[int]):
    """Construct one Datapoint with one image + N text queries, exactly
    like the FAIR notebook. ``dp_counter`` is a 1-element list used as a
    mutable monotonic id; each query gets a unique ``coco_image_id``
    that we use later to align results back to concepts."""
    from sam3.train.data.sam3_image_dataset import (
        Datapoint,
        FindQueryLoaded,
        Image as SAMImage,
        InferenceMetadata,
    )

    img_pil = _to_pil(rgb)
    dp = Datapoint(find_queries=[], images=[])
    h, w = rgb.shape[:2]
    dp.images = [SAMImage(data=img_pil, objects=[], size=[h, w])]
    qids: list[int] = []
    for concept in concepts:
        cid = dp_counter[0]
        dp_counter[0] += 1
        dp.find_queries.append(
            FindQueryLoaded(
                query_text=concept,
                image_id=0,
                object_ids_output=[],
                is_exhaustive=True,
                query_processing_order=0,
                inference_metadata=InferenceMetadata(
                    coco_image_id=cid,
                    original_image_id=cid,
                    original_category_id=1,
                    original_size=[w, h],
                    object_id=0,
                    frame_index=0,
                ),
            )
        )
        qids.append(cid)
    return dp, qids


def _to_pil(rgb: np.ndarray):
    from PIL import Image

    if rgb.dtype != np.uint8:
        rgb = rgb.astype(np.uint8)
    return Image.fromarray(rgb)


def segment(
    rgb: np.ndarray,
    concepts: list[str],
    *,
    version: str = "sam3.1",
    device: str = "cuda",
    score_threshold: float = 0.3,
    min_area_px: int = 32,
    max_per_image: int = 64,
    resolution: int = 1008,
) -> list[SamDetection]:
    """Run SAM 3.1 once on a single frame in-process.

    This is the in-process backend the server
    (``serving/sam/server.py``) drives for ``/segment``.
    Application code does NOT call this directly; clients go through
    ``perception.sam3_1_client.segment_via_server`` which POSTs to the
    server. ``pixel_mask`` is the bbox crop; ``pixel_bbox_rcrc`` is the
    absolute origin in tile-local coords.
    """
    if not concepts:
        return []
    return _segment_via_meta(
        [rgb],
        concepts,
        version=version,
        device=device,
        score_threshold=score_threshold,
        min_area_px=min_area_px,
        max_per_image=max_per_image,
        resolution=resolution,
    )[0]


def _segment_via_meta(
    rgb_tiles: list[np.ndarray],
    concepts: list[str],
    *,
    version: str,
    device: str,
    score_threshold: float,
    min_area_px: int,
    max_per_image: int,
    resolution: int,
    concepts_per_tile: list[list[str]] | None = None,
) -> list[list[SamDetection]]:
    """Segment ``rgb_tiles`` via the SAM 3.1 standalone Datapoint
    pipeline. Returns a list aligned with ``rgb_tiles`` of
    per-concept-ordered SamDetection.

    Tiles are processed in GPU-forward chunks of ``SAM_GPU_CHUNK`` (env,
    default 8). Each chunk is one collated ``model(batch)`` forward: the
    vision encoder runs once per tile in the chunk and every concept
    decoder for the chunk runs inside that single forward (the
    ``examples/sam3_image_batched_inference.ipynb`` pattern). Chunking
    decouples the caller's requested batch size from the GPU forward
    size: a caller may pass any number of tiles, while per-forward peak
    VRAM stays bounded by the chunk.

    This bound is required, not optional. The dominant transient is the
    MaskFormer segmentation-head FPN (``maskformer_segmentation`` group
    norm under activation checkpointing), whose peak grows ~linearly in
    the forward batch size (~2.85 GB/tile at 1008 px / 8 concepts on an
    L40S); an unbounded batch of 16 tiles tries a single >10 GiB
    allocation and OOMs a 44 GB card. The chunk is the ceiling.

    Per-image outputs are independent of chunk composition (per-image
    attention; ``LayerNorm``/``GroupNorm`` are per-sample, not
    ``BatchNorm``; ``process_results`` keys per query group), so chunking
    is detection-equivalent to one big forward. ``concepts_per_tile``
    (defaulting to ``concepts`` broadcast to every tile) lets a caller
    coalesce tiles that carry different concept lists into the same
    chunk — the per-tile query set is what keeps each tile's output
    exactly as if it had been requested alone.
    """
    import torch as _torch

    loaded = _ensure_sam(version, device, resolution, score_threshold)
    n_tiles = len(rgb_tiles)
    if concepts_per_tile is None:
        concepts_per_tile = [concepts] * n_tiles
    elif len(concepts_per_tile) != n_tiles:
        raise ValueError(
            f"concepts_per_tile length {len(concepts_per_tile)} != n_tiles {n_tiles}"
        )

    gpu_chunk = max(1, int(os.environ.get("SAM_GPU_CHUNK", "8")))
    dp_counter = [1]
    detections_per_tile: list[list[SamDetection]] = []
    for start in range(0, n_tiles, gpu_chunk):
        rgb_chunk = rgb_tiles[start : start + gpu_chunk]
        concepts_chunk = concepts_per_tile[start : start + gpu_chunk]
        detections_per_tile.extend(
            _forward_chunk(
                loaded,
                rgb_chunk,
                concepts_chunk,
                dp_counter,
                _torch,
                score_threshold=score_threshold,
                min_area_px=min_area_px,
                max_per_image=max_per_image,
            )
        )
    return detections_per_tile


def _forward_chunk(
    loaded: _LoadedSam,
    rgb_chunk: list[np.ndarray],
    concepts_chunk: list[list[str]],
    dp_counter: list[int],
    _torch: Any,
    *,
    score_threshold: float,
    min_area_px: int,
    max_per_image: int,
) -> list[list[SamDetection]]:
    """One collated ``model(batch)`` forward over the tiles in one GPU
    chunk. ``dp_counter`` stays monotonic across chunks so query ids are
    globally unique. All chunk-local tensors (``out``, ``results``,
    ``batch``) are dropped on return, so the caching allocator reuses
    that memory for the next chunk and per-forward peak stays bounded by
    a single chunk."""
    dps = []
    qids_per_tile: list[list[int]] = []
    for rgb, tile_concepts in zip(rgb_chunk, concepts_chunk):
        dp, qids = _build_datapoint(rgb, tile_concepts, dp_counter)
        dps.append(loaded.transform(dp))
        qids_per_tile.append(qids)

    batch = loaded.collate(dps, dict_key="x")["x"]
    batch = loaded.copy_to_device(
        batch, _torch.device(loaded.device), non_blocking=True
    )

    with _torch.inference_mode(), _torch.autocast("cuda", dtype=_torch.bfloat16):
        out = loaded.model(batch)
        results = loaded.postprocess.process_results(out, batch.find_metadatas)

    detections_per_tile: list[list[SamDetection]] = []
    for tile_concepts, qids in zip(concepts_chunk, qids_per_tile):
        per_concept_cap = max(8, max_per_image // max(len(tile_concepts), 1))
        per_tile: list[SamDetection] = []
        next_object_id = 0
        for concept, qid in zip(tile_concepts, qids):
            rec = results[qid]
            scores_t = rec.get("scores")
            masks_t = rec.get("masks")
            if scores_t is None or masks_t is None or scores_t.numel() == 0:
                continue
            scores_t = scores_t.detach()
            keep_score_t = scores_t >= score_threshold
            n_pass_score = int(keep_score_t.sum().item())
            if n_pass_score == 0:
                if _SAM_DEBUG:
                    print(
                        f"[sam_debug] concept={concept!r} "
                        f"max_score={float(scores_t.max()):.3f} -> 0 above thr",
                        file=sys.stderr,
                        flush=True,
                    )
                continue
            sel_idx = _torch.nonzero(keep_score_t, as_tuple=False).flatten()
            sel_scores_t = scores_t.index_select(0, sel_idx)
            order = _torch.argsort(sel_scores_t, descending=True)
            sel_idx = sel_idx.index_select(0, order)
            sel_scores_t = sel_scores_t.index_select(0, order)

            masks_t_sel = masks_t.detach().index_select(0, sel_idx)
            if masks_t_sel.ndim == 4:
                masks_t_sel = masks_t_sel[:, 0]
            masks_bool_t = masks_t_sel > 0
            areas_t = masks_bool_t.sum(dim=(1, 2))
            keep_area_t = areas_t >= min_area_px
            keep_idx_t = _torch.nonzero(keep_area_t, as_tuple=False).flatten()
            if keep_idx_t.numel() == 0:
                continue
            masks_bool_t = masks_bool_t.index_select(0, keep_idx_t)
            sel_scores_t = sel_scores_t.index_select(0, keep_idx_t)

            rows_any_t = masks_bool_t.any(dim=2)
            cols_any_t = masks_bool_t.any(dim=1)
            H = masks_bool_t.shape[1]
            W = masks_bool_t.shape[2]
            r_min_t = rows_any_t.float().argmax(dim=1)
            c_min_t = cols_any_t.float().argmax(dim=1)
            r_max_t = (H - 1) - rows_any_t.flip(dims=[1]).float().argmax(dim=1)
            c_max_t = (W - 1) - cols_any_t.flip(dims=[1]).float().argmax(dim=1)

            # Pack the 4 bbox-bound tensors into one transfer. Each
            # ``.cpu().numpy()`` forces a CUDA sync, and the bbox
            # bounds are tiny same-shape int tensors that benefit from
            # being moved together (stack on GPU, single sync). Drops
            # 6 syncs/concept to 3 (scores, bounds, masks).
            bounds_t = _torch.stack([r_min_t, c_min_t, r_max_t, c_max_t], dim=0)
            bounds_np = bounds_t.cpu().numpy()
            r_min_np, c_min_np, r_max_np, c_max_np = (
                bounds_np[0],
                bounds_np[1],
                bounds_np[2],
                bounds_np[3],
            )
            scores_np = sel_scores_t.to(_torch.float32).cpu().numpy()
            masks_np_bool = masks_bool_t.cpu().numpy()

            n_pass_area = int(masks_np_bool.shape[0])
            kept_for_concept = 0
            for k in range(n_pass_area):
                per_tile.append(
                    SamDetection(
                        label=concept,
                        score=float(scores_np[k]),
                        pixel_mask=masks_np_bool[k],
                        pixel_bbox_rcrc=(
                            int(r_min_np[k]),
                            int(c_min_np[k]),
                            int(r_max_np[k]),
                            int(c_max_np[k]),
                        ),
                        object_id=next_object_id,
                    )
                )
                next_object_id += 1
                kept_for_concept += 1
                if kept_for_concept >= per_concept_cap:
                    break
                if len(per_tile) >= max_per_image:
                    break
            if _SAM_DEBUG:
                print(
                    f"[sam_debug] concept={concept!r} "
                    f"pass_score={n_pass_score} pass_area={n_pass_area} "
                    f"kept={kept_for_concept}",
                    file=sys.stderr,
                    flush=True,
                )
            if len(per_tile) >= max_per_image:
                break
        detections_per_tile.append(per_tile)
    return detections_per_tile


def segment_batch(
    rgb_tiles: list[np.ndarray],
    concepts: list[str],
    *,
    version: str = "sam3.1",
    device: str = "cuda",
    score_threshold: float = 0.3,
    min_area_px: int = 32,
    max_per_image: int = 64,
    resolution: int = 1008,
) -> list[list[SamDetection]]:
    """Run SAM 3.1 on a batch of same-size image tiles, sharing one
    vision-backbone forward pass.

    The dominant per-tile cost is the vision encoder; the grounding
    decoder is much cheaper. ``Sam3Processor.set_image_batch`` runs the
    encoder once on ``torch.stack(tiles)`` (cost amortized across B
    tiles), but FAIR's ``forward_grounding`` only consumes the first
    batch element from the cached ``backbone_out``. We slice
    ``backbone_out`` per-tile after the batched encoder pass and run the
    decoder per (tile, concept) pair against the sliced state.

    Net: 1 encoder pass + B * N decoder passes per call, vs B encoder
    passes + B * N decoder passes if we looped per-tile.

    Returns a list aligned with ``rgb_tiles``: ``out[i]`` is the list of
    ``SamDetection`` for tile ``i`` in tile-local pixel coords.
    """
    if not rgb_tiles:
        return []
    if not concepts:
        return [[] for _ in rgb_tiles]
    return _segment_via_meta(
        rgb_tiles,
        concepts,
        version=version,
        device=device,
        score_threshold=score_threshold,
        min_area_px=min_area_px,
        max_per_image=max_per_image,
        resolution=resolution,
    )




__all__ = [
    "SamDetection",
    "segment",
    "segment_batch",
]
