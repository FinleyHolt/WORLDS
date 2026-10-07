"""The concept union, frozen for the episode (§III-C "Interpretation", Algorithm 1 line 4).

Each Reasoner's Interpret plan proposes short segmentation concepts (text
prompts for the open-vocabulary segmenter). Their union over the Reasoners
is what perception segments at every stop, so it searches for exactly the
objects the hypotheses refer to.

The collapse is a deterministic case-fold + whitespace normalisation
(case and whitespace variants of the same phrase fold to one canonical
form), so the segmenter is never asked the same question twice. SAM 3.1
image-mode batches across concepts in one image-encoder pass and the
per-concept text encode + decode is cheap, so heavier dedup is not worth a
round trip. No segmentation runs before takeoff; the union only travels to
the runtime.
"""

from __future__ import annotations

_NULL_CONCEPT_TOKENS = frozenset({"none", "null", "n/a", "na"})


def concept_union(parse_trees: list[dict]) -> list[str]:
    """The canonical union of the plans' ``sam_concepts``, in first-seen
    order.

    Each entry is ``{"class": <phrase>, "role": ...}`` or a bare phrase
    (plans and on-disk workdir artefacts that carry only class phrases
    still load); the role is not read, since SAM does not consume it. Each
    phrase is case-folded and whitespace-collapsed; empty strings and the
    placeholder tokens ``"none"`` / ``"null"`` / ``"n/a"`` / ``"na"`` are
    dropped.
    """
    union: list[str] = []
    for tree in parse_trees:
        for entry in tree.get("sam_concepts") or []:
            raw = entry.get("class") if isinstance(entry, dict) else entry
            if not isinstance(raw, str) or raw.strip().lower() in _NULL_CONCEPT_TOKENS:
                continue
            concept = " ".join(raw.strip().lower().split())
            if concept and concept not in union:
                union.append(concept)
    return union
