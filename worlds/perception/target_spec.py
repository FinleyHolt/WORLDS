"""Structured representation of the parser's target intel.

The compiler's parse stage emits a structured target description (noun,
habitat, anchors, visual concepts, attributes). Downstream consumers —
notably the conversational scout — read it as a ``TargetSpec`` so they
can verify candidate detections against the operator's intent.

This module owns ``TargetSpec`` only. The runtime no longer scores
detections heuristically; verification happens via LLM tool calls in
``worlds.search.parse_compile.scout_session``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


_COLOR_TOKENS = frozenset(
    {
        "red",
        "orange",
        "yellow",
        "green",
        "blue",
        "purple",
        "violet",
        "pink",
        "black",
        "white",
        "gray",
        "grey",
        "brown",
        "tan",
        "beige",
        "cream",
        "gold",
        "silver",
        "bronze",
        "copper",
        "navy",
        "teal",
        "maroon",
        "olive",
    }
)


def _extract_visual_attrs(text: str | None) -> dict[str, set[str]]:
    """Pull color tokens out of a free-form prose string."""
    out: dict[str, set[str]] = {}
    if not text:
        return out
    s = text.lower()
    colors = {m for m in re.findall(r"[a-z]+", s) if m in _COLOR_TOKENS}
    if colors:
        out["color"] = colors
    return out


@dataclass
class TargetSpec:
    """Structured representation of the parser's target intel.

    Built from the parser output's clauses: the ``role='target'`` clause
    contributes the target_noun + visual concepts + visual attributes;
    ``role='anchor_reference'`` clauses contribute named anchors with
    their spatial relations.
    """

    target_noun: str
    target_habitat: str = ""
    visual_concepts: list[str] = field(default_factory=list)
    visual_concept_specs: list[dict] = field(default_factory=list)
    visual_attributes: dict[str, set[str]] = field(default_factory=dict)
    anchor_names: list[str] = field(default_factory=list)
    neighbor_classes: list[str] = field(default_factory=list)
    raw_instruction: str = ""

    @classmethod
    def from_parser_output(
        cls,
        parsed: dict[str, Any],
        raw_instruction: str = "",
        union_concepts: list[dict] | list[str] | None = None,
    ) -> "TargetSpec":
        """Build a TargetSpec.

        ``union_concepts``, when supplied, is the Stage-1.5 SAM concept
        union (preferred shape: list of ``{class, roles}`` dicts; flat
        list of strings also accepted for legacy callers). When set,
        the union becomes the canonical ``visual_concepts`` and
        ``visual_concept_specs`` instead of the per-clause / per-
        reasoner derivation; this keeps preflight and runtime SAM in
        lockstep.
        """
        target_noun = str(parsed.get("target_noun") or "").strip().lower()
        target_habitat = str(parsed.get("target_habitat") or "")
        clauses = parsed.get("clauses") or []
        target_clause_id = parsed.get("target_clause_id")

        visual_concepts: list[str] = []
        visual_concept_specs: list[dict] = []
        visual_attrs: dict[str, set[str]] = {}
        anchor_names: list[str] = []
        neighbor_classes: list[str] = []

        for c in clauses:
            if not isinstance(c, dict):
                continue
            role = c.get("role")
            sam_concept = c.get("sam_concept")
            anchor = (c.get("anchor") or "").strip()
            anchor_kind = c.get("anchor_kind") or ""
            spatial_intent = c.get("spatial_intent") or ""
            raw = c.get("raw") or ""

            if c.get("id") == target_clause_id or role == "target":
                for src in (raw, spatial_intent, sam_concept):
                    for k, v in _extract_visual_attrs(src).items():
                        visual_attrs.setdefault(k, set()).update(v)
            else:
                if anchor and anchor_kind == "proper":
                    anchor_names.append(anchor)
                if anchor and anchor_kind == "common":
                    head = anchor.lower().split()[-1]
                    neighbor_classes.append(head)

        if union_concepts:
            seen: set[str] = set()
            for entry in union_concepts:
                if isinstance(entry, dict):
                    cls_str = str(entry.get("class") or "").strip().lower()
                    roles = [str(r) for r in (entry.get("roles") or ["target"])]
                else:
                    cls_str = str(entry or "").strip().lower()
                    roles = ["target"]
                if not cls_str or cls_str in seen:
                    continue
                seen.add(cls_str)
                visual_concepts.append(cls_str)
                visual_concept_specs.append({"class": cls_str, "roles": roles})
        else:
            for c in clauses:
                if not isinstance(c, dict):
                    continue
                if c.get("id") == target_clause_id or c.get("role") == "target":
                    sam_concept = c.get("sam_concept")
                    if sam_concept:
                        visual_concepts.append(str(sam_concept).strip().lower())
            for sc in parsed.get("sam_concepts") or []:
                if isinstance(sc, dict):
                    cls_str = str(sc.get("class") or "").strip().lower()
                    roles = [
                        str(r)
                        for r in (sc.get("roles") or [sc.get("role") or "target"])
                    ]
                elif isinstance(sc, str):
                    cls_str = sc.strip().lower()
                    roles = ["target"]
                else:
                    continue
                if not cls_str:
                    continue
                visual_concepts.append(cls_str)
                visual_concept_specs.append({"class": cls_str, "roles": roles})

        for k, v in _extract_visual_attrs(raw_instruction).items():
            visual_attrs.setdefault(k, set()).update(v)

        return cls(
            target_noun=target_noun,
            target_habitat=target_habitat,
            visual_concepts=visual_concepts,
            visual_concept_specs=visual_concept_specs,
            visual_attributes=visual_attrs,
            anchor_names=anchor_names,
            neighbor_classes=neighbor_classes,
            raw_instruction=raw_instruction,
        )


__all__ = ["TargetSpec"]
