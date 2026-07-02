"""Inert profiling seam.

The engine marks pipeline phases with ``with stage(...)``. No telemetry
backend is shipped, so ``stage`` is a no-op context manager:
the instrumentation points stay as documentation of the pipeline's phases
(stage-1 intel, stage-2 tools, examiner rounds, ...) without any measurement
machinery attached.
"""

from __future__ import annotations

import contextlib
from typing import Iterator


@contextlib.contextmanager
def stage(*_args, **_kwargs) -> Iterator[None]:
    yield
