"""Per-leaf vision-grounded MLLM subagent.

One vision call per (leaf question, pose) pair. The MLLM is a pure
visual-question-answering tool: it sees one image (the raw camera crop
plus the catalogue polygons the planner asked it to anchor on), reads
ONE question, and returns ONE 1-3 sentence prose answer. No ordinal
verdict. No structured response schema. No grounding gate.

The image carries no SAM layer. SAM populates the world-state
ObjectGraph upstream of the examiner (per-frame ``/segment`` ->
``geolocate`` -> ``world_tracker`` -> upsert), and the reasoner's tool
calls read that enriched graph. The examiner identifies dynamic
objects from raw pixels and uses the catalogue polygons as its anchor
frame. Polygons render as solid thin white outlines + 20% white fill
+ ``C<id> <name>`` labels, with ``TARGET `` prefixed on the leaf's
referent.

The observations accumulate on ``_State.mllm_leaf_observations`` keyed
by ``(stop_id, leaf_id)``. The per-stop drain renders them into the
reasoner's stop-decision packet; the monotonic archive feeds
the tour-end judge.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from worlds.llm.vlm import build_image_part, vision_chat_completion
from worlds.perception.mllm_overlay import render_prior_overlay

log = logging.getLogger(__name__)


_MLLM_LEAF_SYSTEM_PROMPT = """\
You are the vision-grounded subagent of a drone autonomy pipeline.
The drone has arrived at a pose chosen to answer ONE specific question
the operator's parser distilled from the operator's intent. The user
gives you the camera's current view with catalogue polygons painted on
top, the one question to answer, and the polygon table.

Answer the question in 1-3 sentences of prose based on what you can
see in the image. Cite catalogue polygons by their ``C<id>`` short
label when a polygon is the load-bearing piece of your answer (e.g.
``C47``). A non-citing answer is fine when the relevant evidence is in
raw pixels (vehicles, signage, surface materials) outside any drawn
polygon.

If the question cannot be answered from this image -- the relevant
face is hidden, the target is occluded or out of frame, the band is
wrong for the question -- say so explicitly in your answer and briefly
describe what view would resolve it ("not visible from this side view;
a top-down pass would show the roof"). Saying you cannot tell from
this pose is an honest answer; do not invent evidence.

The polygons drawn on the image are the planner's anchor frame. The
TARGET polygon is the referent of THIS question; other polygons (when
present) are spatial cues (anchors named in the question, road
membership, between-relations). There is no SAM overlay this turn,
so identify dynamic objects (cars, people, etc.) from the raw pixels
visible through and around the polygon outlines.

Concise reasoning. Keep each thinking step to a short draft (~5
words), reach an answer quickly, then emit the prose AFTER
``</think>``. Plain text only -- no JSON, no headers, no enumeration.
"""


@dataclass
class MLLMLeafObservation:
    """One per-leaf MLLM call's prose output.

    Carries one prose paragraph answering the leaf's question from the
    pose the synthesizer picked. ``view_spec`` is the spec the picker
    satisfied (``band`` / ``face`` / ``view_from_fid`` / ``range_hint_m``).
    No ordinal verdict, no scene-scout fields.
    """

    leaf_id: str
    h_index: int
    anchor_fid: str
    stop_id: str
    target_world_xy: tuple[float, float]
    view_spec: dict[str, Any]
    gimbal_pitch_deg: float
    gimbal_yaw_deg: float
    question_text: str
    attribute_axis: str
    prose_answer: str = ""
    raw_response: dict[str, Any] = field(default_factory=dict)
    cityref_table: list[dict[str, Any]] = field(default_factory=list)
    overlay_path: Path | None = None
    request_path: Path | None = None
    response_path: Path | None = None
    latency_s: float = 0.0
    skipped_reason: str | None = None


def _render_cityref_table_inline(
    cityref_table: list[dict[str, Any]] | None,
) -> str:
    """Render a short text table of the polygons the planner drew.

    The table is inline in the user message rather than a separate
    helper; per-leaf calls only see the polygons relevant to one leaf
    so the table is short (often 1-6 rows).
    """
    if not cityref_table:
        return "  (no catalogue polygons highlighted this frame)"
    lines: list[str] = []
    for row in cityref_table:
        tag = " [TARGET]" if row.get("is_target_anchor") else ""
        wx = row.get("world_xy")
        if wx is not None:
            wx_str = f"world_xy=({wx[0]:.1f}, {wx[1]:.1f})"
        else:
            wx_str = "world_xy=(?, ?)"
        name = row.get("name") or ""
        name_str = f" name={name!r}" if name else ""
        lines.append(
            f"  - {row['short_id']}: class={row['class_name']} {wx_str}{name_str}{tag}"
        )
    return "\n".join(lines)


def _build_leaf_user_text(
    *,
    stop_id: str,
    leaf_id: str,
    anchor_fid: str,
    target_world_xy: tuple[float, float],
    view_spec: dict[str, Any],
    gimbal_pitch_deg: float,
    gimbal_yaw_deg: float,
    question_text: str,
    attribute_axis: str,
    cityref_table: list[dict[str, Any]] | None,
) -> str:
    band = str(view_spec.get("band", "any"))
    face = str(view_spec.get("face", "any"))
    from_fid = str(view_spec.get("view_from_fid", "") or "").strip()
    try:
        range_hint = float(view_spec.get("range_hint_m", 0.0) or 0.0)
    except (TypeError, ValueError):
        range_hint = 0.0
    from_line = f" view_from_fid={from_fid}" if from_fid else ""
    range_line = (
        f"\nExpected slant range: ~{range_hint:.0f} m." if range_hint > 0.0 else ""
    )
    header = (
        f"=== STOP {stop_id} LEAF {leaf_id} (ref {anchor_fid}) ===\n"
        f"View spec: band={band} face={face}{from_line}\n"
        f"Gimbal pitch / yaw (deg): "
        f"{gimbal_pitch_deg:.1f} / {gimbal_yaw_deg:.1f}\n"
        f"Target referent world XY (metres): "
        f"({target_world_xy[0]:.1f}, {target_world_xy[1]:.1f})"
        f"{range_line}\n\n"
    )
    manifest = (
        "IMAGE THIS TURN:\n"
        "  Image 1: camera crop with catalogue polygons drawn as "
        "solid white outlines; the TARGET polygon is this leaf's "
        "referent.\n\n"
    )
    table_block = (
        "CITYREF TABLE (catalogue polygons drawn on the overlay):\n"
        f"{_render_cityref_table_inline(cityref_table)}\n\n"
    )
    question_block = (
        f"QUESTION (attribute_axis={attribute_axis}):\n  {question_text}\n\n"
    )
    return (
        header
        + manifest
        + table_block
        + question_block
        + "Answer the question in 1-3 sentences of prose after "
        + "``</think>``. Cite ``C<id>`` polygons in prose when one "
        + "anchors your answer; otherwise just describe what you see. "
        + "If the answer is not visible from this pose, say so."
    )


def _extract_text_from_response(response: Any) -> str:
    """Return the assistant content string from a chat-completion result."""
    try:
        choices = getattr(response, "choices", None) or response.get("choices")
    except Exception:
        return ""
    if not choices:
        return ""
    first = choices[0]
    msg = getattr(first, "message", None) or (
        first.get("message") if isinstance(first, dict) else None
    )
    if msg is None:
        return ""
    content = getattr(msg, "content", None) or (
        msg.get("content") if isinstance(msg, dict) else None
    )
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            text = (
                part.get("text")
                if isinstance(part, dict)
                else getattr(part, "text", None)
            )
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return ""


def _persist_leaf_artifacts(
    workdir: Path | str | None,
    *,
    stop_id: str,
    leaf_id: str,
    anchor_fid: str,
    h_index: int,
    frame_idx: int,
    image_jpeg: bytes,
    request_payload: dict[str, Any],
    response_text: str,
    prose_answer: str,
    latency_s: float,
    cityref_table: list[dict[str, Any]] | None,
    view_spec: dict[str, Any],
) -> tuple[Path | None, Path | None, Path | None]:
    """Write request / response / overlay / observation under flight/mllm/.

    Returns ``(overlay_path, request_path, response_path)``; any of
    these is ``None`` when the corresponding write failed.
    """
    if workdir is None:
        return None, None, None
    import json

    base = Path(workdir) / "flight" / "mllm"
    safe_leaf = (leaf_id or "leaf").replace("/", "_")
    safe_stop = (stop_id or "stop").replace("/", "_")
    call_id = (
        f"{safe_leaf}__{safe_stop}__{int(frame_idx):06d}__{uuid.uuid4().hex[:8]}"
    )
    call_dir = base / call_id
    try:
        call_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log.warning("mllm leaf artifact dir mkdir failed: %s", exc)
        return None, None, None

    request_path: Path | None = call_dir / "request.json"
    response_path: Path | None = call_dir / "response.json"
    observation_path = call_dir / "observation.json"

    overlay_path: Path | None = call_dir / "overlay.jpg"
    try:
        assert overlay_path is not None
        overlay_path.write_bytes(image_jpeg)
    except OSError as exc:
        log.warning("mllm leaf overlay write failed: %s", exc)
        overlay_path = None
    try:
        assert request_path is not None
        request_path.write_text(json.dumps(request_payload, indent=2))
    except OSError as exc:
        log.warning("mllm leaf request write failed: %s", exc)
        request_path = None
    try:
        assert response_path is not None
        response_path.write_text(
            json.dumps(
                {
                    "raw_text": response_text,
                    "prose_answer": prose_answer,
                    "latency_s": latency_s,
                },
                indent=2,
            )
        )
    except OSError as exc:
        log.warning("mllm leaf response write failed: %s", exc)
        response_path = None
    try:
        observation_path.write_text(
            json.dumps(
                {
                    "leaf_id": leaf_id,
                    "h_index": h_index,
                    "anchor_fid": anchor_fid,
                    "stop_id": stop_id,
                    "view_spec": dict(view_spec),
                    "prose_answer": prose_answer,
                    "cityref_table": cityref_table or [],
                },
                indent=2,
            )
        )
    except OSError as exc:
        log.warning("mllm leaf observation write failed: %s", exc)

    return overlay_path, request_path, response_path


# Per-leaf multimodal commit sends no client-side ``max_tokens``. vLLM
# bounds the completion (the ``<think>...</think>`` reasoning span plus
# the post-``</think>`` free-text answer) by ``max_model_len`` minus
# the prompt, so a fixed ceiling can never truncate the reasoning
# before the closing ``</think>`` + answer.


def score_leaf_mllm(
    *,
    rgb: np.ndarray,
    leaf_id: str,
    h_index: int,
    anchor_fid: str,
    target_world_xy: tuple[float, float],
    view_spec: dict[str, Any],
    gimbal_pitch_deg: float,
    gimbal_yaw_deg: float,
    question_text: str,
    attribute_axis: str,
    stop_id: str,
    frame_idx: int,
    vllm_url: str,
    api_key: str,
    model: str,
    workdir: Path | str | None = None,
    cancel_event: threading.Event | None = None,
    jpeg_quality: int = 85,
    timeout_s: float = 14400.0,
    detail: str = "high",
    prior_polys: list[dict[str, Any]] | None = None,
    cityref_table: list[dict[str, Any]] | None = None,
    max_steps: int | None = None,
) -> MLLMLeafObservation:
    """Fire one MLLM call against one (leaf question, pose) pair.

    The function is synchronous; callers that need parallelism should
    wrap it in a thread / executor (the runtime fan-out across leaves
    on one stop uses ``asyncio.gather`` over an executor pool). An
    empty ``question_text`` short-circuits to a skipped observation.

    ``prior_polys`` is the planner-authored catalogue overlay built by
    :func:`perception.viewpoint.overlay.build_prior_polys_ortho` for
    this leaf's ``objects_to_mask`` set. The examiner ships one image:
    the camera crop with these polygons painted on top. No SAM layer.
    """
    spec_dict = dict(view_spec or {})
    observation = MLLMLeafObservation(
        leaf_id=str(leaf_id),
        h_index=int(h_index),
        anchor_fid=str(anchor_fid),
        stop_id=str(stop_id),
        target_world_xy=(float(target_world_xy[0]), float(target_world_xy[1])),
        view_spec=spec_dict,
        gimbal_pitch_deg=float(gimbal_pitch_deg),
        gimbal_yaw_deg=float(gimbal_yaw_deg),
        question_text=str(question_text or ""),
        attribute_axis=str(attribute_axis or "other"),
    )
    if not observation.question_text.strip():
        observation.skipped_reason = "no_question"
        return observation
    if rgb is None:
        observation.skipped_reason = "no_rgb"
        return observation
    if cancel_event is not None and cancel_event.is_set():
        observation.skipped_reason = "cancelled"
        return observation

    try:
        image_jpeg = render_prior_overlay(
            rgb,
            prior_polys,
            jpeg_quality=jpeg_quality,
            step_idx=int(frame_idx),
            max_steps=int(max_steps) if max_steps is not None else None,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("mllm leaf overlay render failed: %s", exc)
        observation.skipped_reason = f"overlay_failed:{type(exc).__name__}"
        return observation

    has_prior = bool(prior_polys)
    if has_prior:
        observation.cityref_table = list(cityref_table or [])

    user_text = _build_leaf_user_text(
        stop_id=observation.stop_id,
        leaf_id=observation.leaf_id,
        anchor_fid=observation.anchor_fid,
        target_world_xy=observation.target_world_xy,
        view_spec=spec_dict,
        gimbal_pitch_deg=observation.gimbal_pitch_deg,
        gimbal_yaw_deg=observation.gimbal_yaw_deg,
        question_text=observation.question_text,
        attribute_axis=observation.attribute_axis,
        cityref_table=observation.cityref_table if has_prior else None,
    )
    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    user_content.append(build_image_part(image_jpeg, detail=detail))
    messages = [
        {"role": "system", "content": _MLLM_LEAF_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    log_user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    log_user_content.append(
        {
            "type": "image_url",
            "image_url": {
                "detail": detail,
                "bytes_len": len(image_jpeg),
                "_image_bytes_inline_omitted": True,
                "image_label": (
                    "camera crop with catalogue overlay" if has_prior else "camera crop"
                ),
            },
        }
    )
    request_log_payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": _MLLM_LEAF_SYSTEM_PROMPT},
            {"role": "user", "content": log_user_content},
        ],
        "stop_id": observation.stop_id,
        "leaf_id": observation.leaf_id,
        "h_index": observation.h_index,
        "anchor_fid": observation.anchor_fid,
        "view_spec": spec_dict,
        "question_text": observation.question_text,
        "attribute_axis": observation.attribute_axis,
        "has_prior_overlay": has_prior,
    }

    t0 = time.perf_counter()
    raw_content = ""
    prose_answer = ""
    try:
        response = vision_chat_completion(
            vllm_url=vllm_url,
            api_key=api_key,
            model=model,
            messages=messages,
            timeout=float(timeout_s),
            transport_kind="examiner_leaf",
            transport_subagent_id=f"{observation.stop_id}/{observation.leaf_id}",
            cancel_event=cancel_event,
            site="examiner.score_leaf_mllm",
        )
        raw_content = _extract_text_from_response(response)
        prose_answer = raw_content.strip()
        if not prose_answer:
            observation.skipped_reason = "empty_response"
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "mllm leaf call raised %s for stop=%s leaf=%s",
            type(exc).__name__,
            observation.stop_id,
            observation.leaf_id,
        )
        observation.skipped_reason = f"call_failed:{type(exc).__name__}"

    latency_s = time.perf_counter() - t0
    observation.prose_answer = prose_answer
    observation.raw_response = {"raw_text": raw_content}
    observation.latency_s = latency_s

    overlay_path, request_path, response_path = _persist_leaf_artifacts(
        workdir,
        stop_id=observation.stop_id,
        leaf_id=observation.leaf_id,
        anchor_fid=observation.anchor_fid,
        h_index=observation.h_index,
        frame_idx=frame_idx,
        image_jpeg=image_jpeg,
        request_payload=request_log_payload,
        response_text=raw_content,
        prose_answer=prose_answer,
        latency_s=latency_s,
        cityref_table=observation.cityref_table if has_prior else None,
        view_spec=spec_dict,
    )
    observation.overlay_path = overlay_path
    observation.request_path = request_path
    observation.response_path = response_path

    log.info(
        "mllm leaf: stop=%s leaf_id=%s fid=%s view_spec=%s "
        "prose_chars=%d latency=%.2fs",
        observation.stop_id,
        observation.leaf_id,
        observation.anchor_fid,
        f"{spec_dict.get('band', '?')}/{spec_dict.get('face', '?')}",
        len(prose_answer),
        latency_s,
    )
    return observation


def observation_to_dict(o: MLLMLeafObservation) -> dict[str, Any]:
    """Serialisable form of an MLLMLeafObservation for state persistence."""
    return {
        "leaf_id": o.leaf_id,
        "h_index": o.h_index,
        "anchor_fid": o.anchor_fid,
        "stop_id": o.stop_id,
        "target_world_xy": list(o.target_world_xy),
        "view_spec": dict(o.view_spec),
        "gimbal_pitch_deg": o.gimbal_pitch_deg,
        "gimbal_yaw_deg": o.gimbal_yaw_deg,
        "question_text": o.question_text,
        "attribute_axis": o.attribute_axis,
        "prose_answer": o.prose_answer,
        "raw_response": dict(o.raw_response),
        "cityref_table": list(o.cityref_table),
        "overlay_path": str(o.overlay_path) if o.overlay_path else None,
        "request_path": str(o.request_path) if o.request_path else None,
        "response_path": str(o.response_path) if o.response_path else None,
        "latency_s": o.latency_s,
        "skipped_reason": o.skipped_reason,
    }


def format_leaf_evidence_block(
    observations: list[MLLMLeafObservation] | list[dict[str, Any]],
) -> str:
    """Render per-leaf MLLM observations as a flat memory block.

    Each line shows one leaf's prose answer plus its anchor and view
    spec. Used by long-form prompts (the judge's per-anchor
    prose map renders directly from the archive; this helper is the
    legacy memory-block format).
    """
    if not observations:
        return ""
    lines: list[str] = [
        "MLLM LEAF EVIDENCE (per-(leaf, pose) prose answers captured "
        "during the gimbal sweep):"
    ]
    for o in observations:
        if isinstance(o, MLLMLeafObservation):
            d = observation_to_dict(o)
        elif isinstance(o, dict):
            d = o
        else:
            continue
        if d.get("skipped_reason"):
            lines.append(
                f"  leaf {d.get('leaf_id', '?')} at stop "
                f"{d.get('stop_id', '?')}: skipped ({d['skipped_reason']})"
            )
            continue
        spec = d.get("view_spec") or {}
        band = str(spec.get("band", "?"))
        face = str(spec.get("face", "?"))
        prose = (d.get("prose_answer") or "").strip() or "(no prose)"
        lines.append(
            f"  leaf {d.get('leaf_id', '?')} (ref {d.get('anchor_fid', '?')}) "
            f"@ stop {d.get('stop_id', '?')} view={band}/{face}:"
        )
        lines.append(f"    {prose}")
    return "\n".join(lines)


__all__ = [
    "MLLMLeafObservation",
    "score_leaf_mllm",
    "observation_to_dict",
    "format_leaf_evidence_block",
]
