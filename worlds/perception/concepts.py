"""The concept provider: what the segmenter looks for on each frame.

:class:`ReasonerUnionConceptProvider` returns a ``list[str]`` of short noun
phrases for SAM 3.1's concept-prompt segmenter: the case- and
whitespace-normalised union of every active Reasoner's ``sam_concepts``
(``ConceptUnionBuilder``), which the runner pushes in through
:meth:`ReasonerUnionConceptProvider.set_concepts` after a compile. Every
per-frame ``detect`` call is served that list verbatim; a CityNav episode
freezes it after its pre-flight compile.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable

log = logging.getLogger(__name__)


@dataclass
class ReasonerUnionConceptProvider:
    """Holds the concept union a compile pushed. Empty before the first
    compile, a valid state: ``SamDetectClient.detect`` returns ``[]`` when
    there are no concepts.

    A CityNav episode's pre-flight calls :meth:`freeze` after its compile
    (``benchmarks/citynav/run/preflight.py``), so the tour is flown with
    the concepts it was planned against.
    """

    _concepts: list[str] = field(default_factory=list)
    _frozen: bool = False

    def set_concepts(self, concepts: Iterable[str]) -> None:
        """Replace the served concept union, deduplicated (case- and
        whitespace-insensitive) in order; a no-op once frozen."""
        if self._frozen:
            return
        self._concepts = _dedup_preserve_order(concepts)

    def freeze(self) -> None:
        """Keep the current concepts: later :meth:`set_concepts` calls are
        ignored."""
        if not self._frozen:
            self._frozen = True
            log.info("concept provider frozen with %d concepts: %s",
                     len(self._concepts), self._concepts)

    def concepts_for(self) -> list[str]:
        """The concept union, as every SAM call is served it."""
        return list(self._concepts)


def _dedup_preserve_order(seq: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in seq or []:
        key = (s or "").strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(s.strip())
    return out
