"""A pass sweep with no ``SEARCH_COMPILE_WORKDIR`` is refused before it
flies a stop, naming the variable, as the compile and the Judge are."""

from __future__ import annotations

import os

import pytest

from benchmarks.citynav.run.pass_sweep import run_pass_sweep


def test_a_sweep_with_no_workdir_names_the_variable():
    os.environ.pop("SEARCH_COMPILE_WORKDIR", None)
    with pytest.raises(KeyError, match="SEARCH_COMPILE_WORKDIR"):
        run_pass_sweep(cfg=None, state=None, assets=None, episode=None, tile_frame=None,
                       perception=None, search_loop=None, feature_tour=None)
