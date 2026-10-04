"""``_parse_ids_token``: the raw id tokens of a ``features:ids=`` source
string (used by ``worlds/bench/feature_tour.py``)."""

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


