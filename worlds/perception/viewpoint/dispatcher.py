"""Viewpoint dispatcher: ``backend`` string -> picker.

One ``ViewpointPicker`` per observation backend. ``pick_viewpoint``
(single-pose) and ``pick_viewpoint_set`` (collective-coverage) look up the
picker by ``backend`` and delegate. An unknown backend raises ``ValueError``
rather than silently falling back -- the runtime config is YAML-authoritative
and a typo there is a bug we want loud.

CityNav runs the orthographic (top-down) backend only.
"""

from __future__ import annotations

from typing import Sequence

from worlds.perception.viewpoint.base import (
    CandidatePose,
    ViewpointPicker,
    ViewpointRequest,
    ViewpointResult,
)
from worlds.perception.viewpoint.orthographic import OrthographicPicker

_REGISTRY: dict[str, ViewpointPicker] = {
    "citynav_native": OrthographicPicker(),
}


def pick_viewpoint(req: ViewpointRequest) -> ViewpointResult | None:
    """Dispatch ``req`` to the picker registered for ``req.backend``."""
    picker = _REGISTRY.get(req.backend)
    if picker is None:
        raise ValueError(
            f"pick_viewpoint: unknown observation_backend {req.backend!r}; "
            f"registered: {sorted(_REGISTRY)}"
        )
    return picker.pick(req)


def pick_viewpoint_set(
    reqs: Sequence[ViewpointRequest],
    req_keys: Sequence[str],
) -> list[CandidatePose]:
    """Dispatch a batch of reqs to the picker for collective coverage.

    All ``reqs`` must share one ``backend``. Returns the candidate-pose pool
    with coverage sets computed against every req; the collective planner
    (``worlds.perception.viewpoint.planner.plan_collective_tour``) consumes it.
    """
    if not reqs:
        return []
    if len(reqs) != len(req_keys):
        raise ValueError(
            "pick_viewpoint_set: len(reqs) != len(req_keys); "
            f"{len(reqs)} vs {len(req_keys)}"
        )
    backends = {req.backend for req in reqs}
    if len(backends) != 1:
        raise ValueError(
            f"pick_viewpoint_set: all reqs must share a backend; got {sorted(backends)}"
        )
    backend = next(iter(backends))
    picker = _REGISTRY.get(backend)
    if picker is None:
        raise ValueError(
            f"pick_viewpoint_set: unknown observation_backend {backend!r}; "
            f"registered: {sorted(_REGISTRY)}"
        )
    return picker.pick_set(reqs, req_keys)
