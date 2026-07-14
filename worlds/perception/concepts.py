"""Concept providers — what to look for on each frame.

A ``ConceptProvider`` returns a ``list[str]`` of short noun phrases for
SAM 3.1's concept-prompt segmenter. The source of truth in the v1
parse-first stack is the canonicalized union of every active reasoner
thread's ``sam_concepts``: the reasoning engine's ``ConceptUnionBuilder``
deduplicates and rewrites synonyms to a single canonical form, capped at
32 entries, and the runner pushes that union into the provider via
:meth:`ReasonerUnionConceptProvider.set_concepts` after the pre-flight
compile turn. The provider then serves the same list verbatim on every
per-frame ``detect`` call for the rest of the episode.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable, Protocol

from worlds.perception.observation import Observation

log = logging.getLogger(__name__)


class ConceptProvider(Protocol):
    """Duck-typed source of the SAM 3.1 concept-prompt list for a frame."""

    def concepts_for(
        self, obs: Observation | None, instruction_hint: str | None = None
    ) -> list[str]:
        """Return the short noun-phrase concepts to segment on this frame."""
        ...


@dataclass
class ReasonerUnionConceptProvider:
    """Holds the LLM-canonicalized concept union from the pre-flight compile.

    The compiler's ``ConceptUnionBuilder.build()`` produces a deduped,
    canonicalized list across every active reasoner thread (capped at
    32). The runner calls :meth:`set_concepts` once with the pre-flight
    union, then :meth:`freeze` to lock the catalogue for the rest of the
    episode. ``concepts_for`` returns the frozen list on every per-frame
    SAM call. Empty list (pre-first-compile) is a valid state —
    ``Sam3_1VideoConceptsAdapter.detect`` short-circuits to ``[]`` when
    concepts are empty.

    Why freeze: SAM 3.1 video-mode tracks masklets across frames within
    a session. Re-pushing concepts mid-flight would either grow the
    server's session set forever (its ``_ensure_session`` only appends)
    or, if the runtime union shrinks, leave the tracker watching dead
    classes. The user spec is unambiguous: video-mode concepts are
    pre-flight-only.
    """

    _concepts: list[str] = field(default_factory=list)
    _frozen: bool = False

    def set_concepts(self, concepts: Iterable[str]) -> None:
        """Replace the served concept union, deduped order-preserving.

        No-op once :meth:`freeze` has run, so an in-flight compile turn
        cannot disturb the pre-flight catalogue.
        """
        # Wholesale replacement until frozen. The union builder already
        # produced the deduped, canonicalized set across every active
        # thread, so carrying stale entries from a prior call would
        # defeat the canonicalization that just happened. After freeze,
        # in-flight compile turns may still call this (the SearchLoop
        # is unconditionally wired) — those calls are no-ops. Any future
        # scout / orchestrator that wants to grow the SAM class set
        # MUST do so by writing additions back into reasoner threads'
        # sam_concepts and re-running the union — never by patching
        # this field directly.
        if self._frozen:
            return
        self._concepts = _dedup_preserve_order(concepts)

    def freeze(self) -> None:
        """Lock the current concept list. Subsequent :meth:`set_concepts`
        calls are silently ignored."""
        if self._frozen:
            return
        self._frozen = True
        log.info(
            "concept provider frozen with %d concepts: %s",
            len(self._concepts),
            self._concepts,
        )

    @property
    def frozen(self) -> bool:
        """Whether the concept list is locked against further updates."""
        return self._frozen

    def concepts_for(
        self, obs: Observation | None = None, instruction_hint: str | None = None
    ) -> list[str]:
        """Return the frozen concept union verbatim.

        Ignores the per-frame ``obs`` and ``instruction_hint``: the union
        is fixed pre-flight and served identically on every SAM call.
        """
        del obs, instruction_hint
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
