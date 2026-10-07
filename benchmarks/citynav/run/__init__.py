"""The CityNav runner: the ``worlds-bench`` CLI and the episode engine it drives.

``cli.py`` is the split loop, ``config.py`` the run config, ``record.py``
an attempt's ledger row. ``episode.py`` flies one episode in the order of
the paper's Algorithm 1 and lists the phase modules in that order.

Importing the runner sets the root logger's format at INFO, unless the
process configured logging first.
"""

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(message)s",
    datefmt="%H:%M:%S",
)
