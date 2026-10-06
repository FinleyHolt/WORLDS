"""The CityNav runner: the ``worlds-bench`` CLI and the episode engine it drives.

``cli.py`` is the split loop (selection, resume, discovery, the manifest,
worker fan-out, ``--check``); ``episode_runner.py`` flies one episode into
its own attempt directory and ``record.py`` lands its row. ``config.py`` is
the run config; ``episode.py`` the per-episode engine (block loading, the
policy seam, the compliant-parallel sweep, the rows); ``replay.py`` the
discrete six-action replay over ``flight_model.py`` and ``action_snap.py``.

Importing the runner gives the root logger the runner's line format
(timestamp, level, message) at INFO, unless the process configured logging
first.
"""

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(message)s",
    datefmt="%H:%M:%S",
)
