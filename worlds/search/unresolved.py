"""Per-episode registry of parser anchors waiting on runtime grounding.

When the parser names an anchor the prebake graph cannot ground (a sign on a
specific store, a temporary landmark, a colloquial place name), the resolver
flags it as unresolved. The runtime loop queues these per compile turn; once
a downstream detection lands with a matching ``name`` attribute,
``try_resolve_from_detection`` records the grounding and the next compile
can cite that detection in a layer source as if it had been known at bake
time.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class UnresolvedAnchor:
    """One anchor the parser named that the prior bake couldn't ground."""

    anchor: str
    anchor_kind: str
    spatial_intent: str | None = None
    first_seen_step: int = 0
    last_seen_step: int = 0
    mention_count: int = 1
    resolved_detected_id: str | None = None

    def bump(self, step_idx: int) -> None:
        """Record another compile-turn mention: advance ``last_seen_step``
        to ``step_idx`` and increment ``mention_count``."""
        self.last_seen_step = step_idx
        self.mention_count += 1

    def resolve(self, detected_id: str) -> None:
        """Mark this anchor grounded to a runtime detection by stamping
        ``resolved_detected_id``."""
        self.resolved_detected_id = detected_id


@dataclass
class UnresolvedAnchorQueue:
    """Per-episode registry of unresolved anchors."""

    entries: dict[str, UnresolvedAnchor] = field(default_factory=dict)

    def fold_in(self, compile_anchors: list[dict] | None, step_idx: int) -> None:
        """Merge a compile turn's unresolved anchors into the registry.

        Each entry is keyed by its lowercased ``anchor`` string: a new
        key mints an :class:`UnresolvedAnchor` seeded at ``step_idx``, a
        repeat key bumps the existing entry's mention count and
        last-seen step. Empty or anchor-less input is a no-op.
        """
        if not compile_anchors:
            return
        for a in compile_anchors:
            key = str(a.get("anchor") or "").strip().lower()
            if not key:
                continue
            existing = self.entries.get(key)
            if existing is None:
                self.entries[key] = UnresolvedAnchor(
                    anchor=str(a.get("anchor")),
                    anchor_kind=str(a.get("anchor_kind") or "unknown"),
                    spatial_intent=a.get("spatial_intent"),
                    first_seen_step=step_idx,
                    last_seen_step=step_idx,
                )
            else:
                existing.bump(step_idx)

    def outstanding(self) -> list[UnresolvedAnchor]:
        """Return the anchors still awaiting a runtime detection (those
        whose ``resolved_detected_id`` is unset)."""
        return [e for e in self.entries.values() if e.resolved_detected_id is None]

    def try_resolve_from_detection(
        self,
        detected_id: str,
        attributes: dict[str, str] | None,
        label: str | None,
    ) -> UnresolvedAnchor | None:
        """If a detection carries a name/label matching a queued anchor, resolve it."""
        candidates: list[str] = []
        if attributes:
            for key in ("name", "text", "label"):
                v = attributes.get(key)
                if v:
                    candidates.append(str(v))
        if label:
            candidates.append(str(label))
        for cand in candidates:
            key = cand.strip().lower()
            if not key:
                continue
            entry = self.entries.get(key)
            if entry and entry.resolved_detected_id is None:
                entry.resolve(detected_id)
                return entry
        return None
