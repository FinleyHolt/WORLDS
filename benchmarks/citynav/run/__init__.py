"""The CityNav runner: the ``worlds-bench`` CLI and the episode engine it drives.

``cli.py`` is the split loop (selection, resume, discovery, the manifest,
worker fan-out, ``--check``); ``episode_runner.py`` flies one episode into
its own attempt directory and ``record.py`` lands its row. ``config.py`` is
the run config. ``episode.py`` flies one episode in the order of the paper's
Algorithm 1 and holds the seam's public names; each phase is a module:

  ``block.py``          a block's baked prior, loaded and checked
  ``episode_setup.py``  Algorithm 1's inputs: G, the start pose, the
                        perception client, the search loop
  ``preflight.py``      lines 1-5: the compile, the concept freeze, the tour
  ``pass_sweep.py``     lines 6-14, pass by pass, over
  ``perceive.py``       Phase A (line 8): render, segment, fold into G
  ``stop_round.py``     Phases B and C (lines 9-10): the Examiner and the
                        Reasoners' stop rounds, one round per pass
  ``adjudicate.py``     lines 11-15: the Judge, its extensions, the
                        post-replay fallback
  ``replay.py``         lines 16-18: the discrete six-action replay, cut at
                        the budget, over ``flight_model.py`` and
                        ``action_snap.py``
  ``finish.py``         line 18: the reached pose scored, every row built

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
