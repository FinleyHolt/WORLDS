"""Deterministic Stage-2 receipt validators.

What lives here:
  - ``validate_resolution_receipt``: schema check on the Stage-2
    submit_resolution_receipt payload.
  - ``repair_receipt_against_tool_history``: post-hoc repair of a
    receipt against the live tool-call cache, so unrecognised ids are
    resolved to the right binding before downstream consumers see
    them.
  - ``receipt_unresolved_names``: enumerate the receipt's unresolved
    binding names for the orchestrator's retry packet.
  - ``format_receipt``: human-readable receipt rendering for logs.
  - ``_parse_ids_token``: pull the raw id tokens out of a
    ``features:ids=`` source string (used by
    ``worlds/bench/feature_tour.py``).
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stage-2 resolution-receipt schema validation
# ---------------------------------------------------------------------------


def _parse_ids_token(source: str) -> list[str]:
    """Pull the raw id tokens out of a ``features:ids=`` source string.

    Splits on ``&`` (hull-join) and ``|`` (parallel) so each individual
    feature id can be checked against the graph independently. Empty
    tokens are dropped.
    """
    body = source[len("features:ids=") :]
    raw = body.replace("|", "&")
    return [t.strip() for t in raw.split("&") if t.strip()]


