"""A config whose effective arm knobs no run can fly as stamped is refused at
load, a shell override included, the variable named: M in [1, L], at least
one Examiner call in flight, an integer seed, deadlines and timeouts
that are positive and within what a wait can take, a non-negative extension cap, at least one tool turn, an Examiner
switch of 0/1/true/false; and ``worlds-bench`` refuses a negative
``--sample-offset`` or ``--limit``. Vacuity floor: the shipped config loads,
and so do valid overrides.
"""

from __future__ import annotations

import os

import pytest
import yaml

from benchmarks.citynav.paths import REPO_ROOT
from benchmarks.citynav.run import config as run_config
from benchmarks.citynav.run.cli import _parser
from benchmarks.citynav.run_manifest import ARM_ENV_FLAGS

CONTROL = REPO_ROOT / "configs" / "citynav.yaml"
KNOBS = ARM_ENV_FLAGS


@pytest.fixture(autouse=True)
def _unset_knobs(monkeypatch):
    for name in KNOBS:
        monkeypatch.setenv(name, "")  # restored at teardown, whatever a test sets
        monkeypatch.delenv(name)


def _config(tmp_path, **ensemble) -> str:
    data = yaml.safe_load(CONTROL.read_text())
    data["ensemble"].update(ensemble)
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


def test_the_shipped_config_loads():
    run_config.load_config(str(CONTROL))


@pytest.mark.parametrize("ensemble", [{"launch_l": 0}, {"keep_m": 0}, {"launch_l": 2, "keep_m": 3}])
def test_an_m_outside_one_to_l_is_refused(tmp_path, ensemble):
    with pytest.raises(RuntimeError, match="keep_m"):
        run_config.load_config(_config(tmp_path, **ensemble))


@pytest.mark.parametrize("name, value", [("SEARCH_LAUNCH_L", "2"), ("SEARCH_EXAMINER_MAX_CONCURRENT", "0"),
                                         ("SEARCH_EXAMINER_MAX_CONCURRENT", "-1")])
def test_a_shell_override_no_run_can_fly_is_refused(name, value):
    os.environ[name] = value
    with pytest.raises(RuntimeError, match=name):
        run_config.load_config(str(CONTROL))


@pytest.mark.parametrize("name, value", [
    ("SEARCH_SEED_BASE", "abc"), ("SEARCH_INTERPRET_DEADLINE_S", "0"),
    ("SEARCH_INTERPRET_DEADLINE_S", "abc"), ("SEARCH_GROUND_AND_ASK_DEADLINE_S", "-5"),
    ("SEARCH_EXAMINER_TIMEOUT_S", "0"), ("SEARCH_REASONER_TIMEOUT_S", "nan"),
    ("SEARCH_JUDGE_MAX_EXTENSIONS", "-1"), ("SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP", "0"),
    ("SEARCH_EXAMINER", "maybe"), ("SEARCH_EXAMINER_MAX_CONCURRENT", "x"),
    ("SEARCH_COMPACT_REASONER_BUDGET", "abc"), ("SEARCH_COMPACT_REASONER_BUDGET", "0"),
    ("SEARCH_COMPACT_EXAMINER_BUDGET", "-5"), ("PERCEPTION_MIN_VALID_DEPTH_PIXELS", "abc"),
    ("SEARCH_INTERPRET_DEADLINE_S", "inf"), ("SEARCH_GROUND_AND_ASK_DEADLINE_S", "1e12"),
    ("SEARCH_EXAMINER_TIMEOUT_S", "inf"), ("SEARCH_REASONER_TIMEOUT_S", "inf"),
    ("SEARCH_SAMPLING_REASONING_EFFORT", "nan"), ("SEARCH_SAMPLING_REASONING_EFFORT", "inf"),
    ("SEARCH_SAMPLING_REASONING_EFFORT", "1.5"), ("SEARCH_SAMPLING_REASONING_EFFORT", "-2"),
    ("SEARCH_SAMPLING_REASONING_EFFORT", "hihg"),
])
def test_an_arm_flag_no_run_can_fly_is_refused_by_name(name, value):
    os.environ[name] = value
    with pytest.raises(RuntimeError, match=f"{name}={value!r}"):
        run_config.load_config(str(CONTROL))


@pytest.mark.parametrize("name, value, words", [
    ("SEARCH_COMPACT_REASONER_BUDGET", "38000.0", "must be an integer >= 1"),
    ("SEARCH_JUDGE_MAX_EXTENSIONS", "2.0", "must be an integer >= 0"),
    ("SEARCH_LAUNCH_L", "5.0", "must be an integer"),
    ("SEARCH_KEEP_M", "x", "must be an integer"),
    ("SEARCH_EXAMINER_MAX_CONCURRENT", "4.5", "must be an integer"),
    ("SEARCH_SEED_BASE", "1e3", "must be an integer"),
])
def test_an_integer_flag_is_refused_in_plain_words(name, value, words):
    os.environ[name] = value
    with pytest.raises(RuntimeError, match=f"{name}={value!r}: {words}") as refused:
        run_config.load_config(str(CONTROL))
    assert "invalid literal" not in str(refused.value)


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), 1e12])
def test_a_stop_round_deadline_no_wait_can_take_is_refused(tmp_path, value):
    data = yaml.safe_load(CONTROL.read_text())
    data["stop_round_deadline_s"] = value
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(RuntimeError, match="stop_round_deadline_s"):
        run_config.load_config(str(path))


@pytest.mark.parametrize("name, value", [("SEARCH_SEED_BASE", "7"), ("SEARCH_EXAMINER", "true"),
                                         ("SEARCH_JUDGE_MAX_EXTENSIONS", "0"),
                                         ("SEARCH_INTERPRET_DEADLINE_S", "60.5"),
                                         ("SEARCH_COMPACT_EXAMINER_BUDGET", "9000"),
                                         ("PERCEPTION_MIN_VALID_DEPTH_PIXELS", "1"),
                                         ("SEARCH_SAMPLING_REASONING_EFFORT", "0"),
                                         ("SEARCH_SAMPLING_REASONING_EFFORT", "0.99"),
                                         ("SEARCH_SAMPLING_REASONING_EFFORT", "MAX"),
                                         ("SEARCH_SAMPLING_REASONING_EFFORT", "minimal")])
def test_a_valid_arm_flag_loads(name, value):
    os.environ[name] = value
    run_config.load_config(str(CONTROL))


@pytest.mark.parametrize("name, one, other", [
    ("SEARCH_EXAMINER", "TRUE", "1"), ("SEARCH_EXAMINER", " false", "0"),
    ("SEARCH_EXAMINER_TIMEOUT_S", "1800", "1800.0"), ("SEARCH_JUDGE_MAX_EXTENSIONS", "02", "2"),
    ("SEARCH_LAUNCH_L", "05", "5"), ("SEARCH_SEED_BASE", "+7", "7"),
    ("SEARCH_SAMPLING_REASONING_EFFORT", "0.990", "0.99"),
    ("SEARCH_SAMPLING_REASONING_EFFORT", " .99 ", "0.99"),
    ("SEARCH_SAMPLING_REASONING_EFFORT", "-0", "0"),
    ("SEARCH_SAMPLING_REASONING_EFFORT", "None", "none"),
])
def test_one_value_spelled_two_ways_stamps_one_arm(name, one, other):
    """Load writes each flag back in one spelling, so the stamp, a resume's
    comparison and every reader see one value."""
    from benchmarks.citynav.run_manifest import arm_env_stamp

    stamps = []
    for spelling in (one, other):
        os.environ[name] = spelling
        run_config.load_config(str(CONTROL))
        stamps.append(arm_env_stamp()[name])
    assert stamps[0] == stamps[1]


@pytest.mark.parametrize("flag", ["--sample-offset", "--limit"])
def test_a_negative_selection_argument_is_refused(flag):
    with pytest.raises(SystemExit):
        _parser().parse_args([flag, "-1"])
    assert getattr(_parser().parse_args([flag, "0"]), flag[2:].replace("-", "_")) == 0


def test_the_examiner_switch_is_on_only_where_load_reads_it_on():
    from worlds.search.loop_state import _parse_bool

    assert [_parse_bool(v) for v in ("1", "true", " TRUE ")] == [True] * 3
    assert [_parse_bool(v) for v in ("0", "false", "yes", "on")] == [False] * 4
