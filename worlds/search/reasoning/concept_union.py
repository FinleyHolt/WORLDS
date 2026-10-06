"""The concept union, frozen for the episode (§III-C "Interpretation", Algorithm 1 line 4).

Each Reasoner's Interpret plan proposes short segmentation concepts (text
prompts for the open-vocabulary segmenter, each tagged as the target or an
anchor). Their union over the Reasoners is what perception segments at
every stop, so it searches for exactly the objects the hypotheses refer to.
:func:`extract_reasoner_concepts` reads one plan's concepts;
:class:`ConceptUnionBuilder` unions every Reasoner's into one canonical set.

The collapse is a deterministic case-fold + whitespace normalisation
(case and whitespace variants of the same phrase fold to one canonical
form), so the segmenter is never asked the same question twice. SAM 3.1
image-mode batches across concepts in one image-encoder pass and the
per-concept text encode + decode is cheap, so heavier dedup is not worth a
round trip. No segmentation runs before takeoff; the union only travels to
the runtime.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


@dataclass
class ConceptUnionResult:
    """Output of one ConceptUnionBuilder.build() call.

    ``union`` is the canonical class-string set fed to SAM 3.1 this
    turn (SAM does not consume roles). ``union_specs`` carries the
    same classes with their merged role tags
    (``{"class": str, "roles": list[str]}``). ``mutations[thread_id]
    [raw_concept] == canonical_concept`` for every raw concept the
    thread proposed; entries where raw == canonical mean the
    proposal was accepted as-is. ``raw_to_canonical`` is a flat
    accumulation over every thread's proposals.
    """

    union: list[str] = field(default_factory=list)
    union_specs: list[dict] = field(default_factory=list)
    mutations: dict[str, dict[str, str]] = field(default_factory=dict)
    raw_to_canonical: dict[str, str] = field(default_factory=dict)


def _normalize_concept(raw: str) -> str:
    """Case-fold and collapse whitespace; empty input returns ``""``."""
    return " ".join((raw or "").strip().lower().split())


class ConceptUnionBuilder:
    """Deterministic canonicalizer for per-thread SAM concept proposals.

    Accepts either flat string proposals or role-tagged
    ``(class, role)`` tuples. The ``union`` returned to SAM is always
    flat class strings (SAM does not consume roles); ``union_specs``
    carries the same classes with their merged roles for downstream
    triage.
    """

    def build(
        self,
        proposals: dict[str, list],
    ) -> ConceptUnionResult:
        """Canonicalize per-thread concepts into a single union.

        Empty thread proposals are silently dropped. Empty (or
        whitespace-only) class strings are also dropped. When the
        same class appears under multiple roles across threads, the
        ``union_specs`` entry merges both roles.
        """
        union: list[str] = []
        seen: set[str] = set()
        mutations: dict[str, dict[str, str]] = {}
        raw_to_canonical: dict[str, str] = {}
        roles_by_class: dict[str, list[str]] = {}
        for thread_id, raws in proposals.items():
            per: dict[str, str] = {}
            for raw in raws or []:
                if isinstance(raw, tuple) and len(raw) == 2:
                    raw_class, raw_role = raw
                else:
                    raw_class, raw_role = raw, "target"
                if not isinstance(raw_class, str):
                    continue
                normalized = _normalize_concept(raw_class)
                if not normalized:
                    continue
                role = str(raw_role).strip().lower() if raw_role else "target"
                if role not in ("target", "anchor"):
                    role = "target"
                per[raw_class] = normalized
                raw_to_canonical[raw_class] = normalized
                if normalized not in seen:
                    seen.add(normalized)
                    union.append(normalized)
                bucket = roles_by_class.setdefault(normalized, [])
                if role not in bucket:
                    bucket.append(role)
            mutations[thread_id] = per
        union_specs = [
            {"class": c, "roles": list(roles_by_class.get(c) or ["target"])}
            for c in union
        ]
        return ConceptUnionResult(
            union=union,
            union_specs=union_specs,
            mutations=mutations,
            raw_to_canonical=raw_to_canonical,
        )


_NULL_CONCEPT_TOKENS = frozenset({"none", "null", "n/a", "na"})


def _is_null_token(s: str) -> bool:
    return s.strip().lower() in _NULL_CONCEPT_TOKENS


def extract_reasoner_concepts(plan: dict) -> list[tuple[str, str]]:
    """Role-tagged SAM concept specs for one reasoner.

    Reads ``sam_concepts`` from the Interpret plan. Each entry is
    ``{"class": <phrase>, "role": "target"|"anchor"}``.
    Returns a list of ``(class_phrase, role)`` tuples. The class phrase is
    case-folded + whitespace-collapsed before being fed to SAM.

    Also accepts a bare ``list[str]`` shape (each string treated as
    ``role="target"``) so plans and on-disk workdir artefacts that carry
    only class phrases still load. Empty strings and placeholder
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
        s = _normalize_concept(raw_class)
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
