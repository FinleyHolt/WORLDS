"""The concept union, frozen for the episode (§III-C "Interpretation", Algorithm 1 line 4).

Each Reasoner's Interpret plan proposes short segmentation concepts (text
prompts for the open-vocabulary segmenter); their union is what perception
segments at every stop. Case and whitespace variants fold to one phrase.
SAM 3.1 batches all concepts through one image-encoder pass, so heavier
dedup would not save a round trip.
"""

from __future__ import annotations

_NULL_CONCEPT_TOKENS = frozenset({"none", "null", "n/a", "na"})


def concept_union(parse_trees: list[dict]) -> list[str]:
    """The canonical union of the plans' ``sam_concepts``, in first-seen order.

    An entry is ``{"class": <phrase>, "role": ...}`` or a bare phrase; the
    role is not read. Empty phrases and placeholder tokens are dropped.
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
