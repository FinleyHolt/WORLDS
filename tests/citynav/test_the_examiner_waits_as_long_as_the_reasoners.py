"""The control's Examiner call waits as long as a Reasoner call does.

A call that outruns its timeout is abandoned and sent again, and the re-send
samples a new answer; the Examiner's calls go to the same serve as the
Reasoners', so a shorter wait resamples its verdicts under the same load.
"""

from __future__ import annotations

import yaml

from benchmarks.citynav.paths import REPO_ROOT
from worlds.llm.http import REASONER_TIMEOUT_DEFAULT_S


def test_the_controls_examiner_timeout_is_the_reasoners_default():
    control = yaml.safe_load((REPO_ROOT / "configs" / "citynav.yaml").read_text())
    assert control["examiner_timeout_s"] == REASONER_TIMEOUT_DEFAULT_S == 1800.0


def test_a_loop_built_without_a_config_waits_as_long_too():
    from worlds.search.loop_state import SearchLoopConfig

    assert SearchLoopConfig().examiner_timeout_s == REASONER_TIMEOUT_DEFAULT_S
