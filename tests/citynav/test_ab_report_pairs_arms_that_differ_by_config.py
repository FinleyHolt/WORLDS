"""An arm comparison pairs runs that differ in config and refuses runs that differ in what they score.

Two arms of one study differ in config by design, so a config difference is
printed key by key and never refused. A different episode selection, tile
bake, served model or split makes the two numbers answer different
questions: the pairing refuses unless that class is overridden by name, and a
full run pairs against an arm whose window nests inside its own, and a
pairing that misses an episode of the inner selection is refused. The 2x2 cells name the arms, so the
Examiner contrast reads the same whichever arm is A.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.analysis import ab_report
from tests.citynav.synthetic_run import CONTROL_CONFIG, episode, finish_run, manifest

NO_EXAMINER = {**CONTROL_CONFIG, "examiner_enabled": False}


def _arm(root, m, outcomes: dict[str, int]) -> None:
    for eid, sr in outcomes.items():
        episode(root, eid, sr=sr)
    finish_run(root, m)


# 2x2 over ten episodes: both=3, only control=4, only arm=1, neither=2.
CONTROL = {f"e{i}": sr for i, sr in enumerate([1, 1, 1, 1, 1, 1, 1, 0, 0, 0])}
ARM = {f"e{i}": sr for i, sr in enumerate([1, 1, 1, 0, 0, 0, 0, 1, 0, 0])}


def test_the_documented_examiner_pairing_exits_zero_and_names_the_config_key(tmp_path, capsys):
    _arm(tmp_path / "control", manifest(), CONTROL)
    _arm(tmp_path / "no_examiner", manifest(NO_EXAMINER, config_sha256="e" * 64,
                                            search_env_flags={"SEARCH_EXAMINER": "0"}), ARM)

    assert ab_report.main([str(tmp_path / "control"), str(tmp_path / "no_examiner")]) == 0
    out = capsys.readouterr().out
    assert "selection: identical" in out and "bake: identical" in out and "model: identical" in out
    assert "arm env SEARCH_EXAMINER: None -> '0'" in out
    assert "code commit" not in out  # one commit: nothing to list
    assert "n=10" in out
    assert ("only A (control) succeeds=4  only B (no_examiner) succeeds=1  both succeed=3  "
            "neither=2") in out
    assert "Δ (B - A)=-0.300" in out
    assert "exact_binomial" in out


@pytest.mark.parametrize(
    ("cls", "override"),
    [
        ("model", {"endpoints": {"model_id": "another-model"}}),
        ("bake", {"perception": {"bake_sha256": "f" * 64}}),
        ("selection", {"selection": {"sample_seed": 99, "selection_sha": "0" * 12}}),
        ("inputs", {"inputs": {"split_sha256": "f" * 64}}),
        ("inputs", {"inputs": {"split_sha256": None}}),
    ],
)
def test_a_different_selection_bake_or_model_refuses_unless_overridden(tmp_path, capsys, cls, override):
    _arm(tmp_path / "a", manifest(), CONTROL)
    _arm(tmp_path / "b", manifest(**override), ARM)
    with pytest.raises(SystemExit) as refused:
        ab_report.main([str(tmp_path / "a"), str(tmp_path / "b")])
    assert cls in str(refused.value)
    capsys.readouterr()

    assert ab_report.main([str(tmp_path / "a"), str(tmp_path / "b"), "--allow-mismatch", cls]) == 0
    assert f"{cls}: *** OVERRIDDEN ***" in capsys.readouterr().out


def test_an_unrecorded_model_refuses(tmp_path):
    _arm(tmp_path / "a", manifest(), CONTROL)
    _arm(tmp_path / "b", manifest(endpoints={"model_id": None}), ARM)
    with pytest.raises(SystemExit, match="model"):
        ab_report.main([str(tmp_path / "a"), str(tmp_path / "b")])


def test_a_full_run_pairs_against_an_arm_nested_in_its_window(tmp_path, capsys):
    full = {**CONTROL, "outside_0": 1, "outside_1": 0}
    _arm(tmp_path / "full", manifest(selection={"sample_offset": 0, "limit": 0,
                                                "selection_sha": "f00"}), full)
    _arm(tmp_path / "arm", manifest(NO_EXAMINER), ARM)

    assert ab_report.main([str(tmp_path / "full"), str(tmp_path / "arm")]) == 0
    out = capsys.readouterr().out
    assert "selection: nested" in out and "B draws [2656, 3656)" in out
    assert "n=10" in out and "scored by A alone=2" in out


def test_one_window_under_another_selection_hash_refuses(tmp_path):
    # The same seed and window over a different split file selects other ids.
    _arm(tmp_path / "a", manifest(), CONTROL)
    _arm(tmp_path / "b", manifest(selection={"selection_sha": "0ther5p1it00"}), ARM)
    with pytest.raises(SystemExit, match="selection"):
        ab_report.main([str(tmp_path / "a"), str(tmp_path / "b")])


def test_windows_that_overlap_without_nesting_refuse(tmp_path):
    _arm(tmp_path / "a", manifest(selection={"sample_offset": 0, "limit": 3000,
                                             "selection_sha": "a1"}), CONTROL)
    _arm(tmp_path / "b", manifest(), ARM)
    with pytest.raises(SystemExit, match="selection"):
        ab_report.main([str(tmp_path / "a"), str(tmp_path / "b")])


def test_a_different_code_commit_is_listed_not_refused(tmp_path, capsys):
    _arm(tmp_path / "a", manifest(), CONTROL)
    _arm(tmp_path / "b", manifest(git_commit="1" * 40), ARM)
    assert ab_report.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    assert f"code commit: A={'c0ffee' * 6 + 'c0ff'} B={'1' * 40}" in capsys.readouterr().out


def test_a_root_without_a_manifest_is_not_compared(tmp_path):
    _arm(tmp_path / "a", manifest(), CONTROL)
    (tmp_path / "b").mkdir()
    episode(tmp_path / "b", "e0", sr=1)
    with pytest.raises(SystemExit, match="run_manifest.json"):
        ab_report.main([str(tmp_path / "a"), str(tmp_path / "b")])


def test_a_pairing_that_misses_an_inner_episode_refuses(tmp_path, capsys):
    # The full run's selection holds the arm's, yet its ledger names another
    # episode where the arm's e9 should be: the pair is lost, not unpaired.
    full = {**{e: v for e, v in CONTROL.items() if e != "e9"}, "elsewhere": 0, "outside_0": 1}
    _arm(tmp_path / "full", manifest(selection={"sample_offset": 0, "limit": 0,
                                                "selection_sha": "f00"}), full)
    _arm(tmp_path / "arm", manifest(NO_EXAMINER), ARM)
    with pytest.raises(SystemExit, match="misses 1 of the 10 episodes the inner selection scores"):
        ab_report.main([str(tmp_path / "full"), str(tmp_path / "arm")])
    assert ab_report.main([str(tmp_path / "full"), str(tmp_path / "arm"), "--allow-partial"]) == 0
    assert "n=9" in capsys.readouterr().out


def test_one_tokenizer_at_two_paths_pairs_and_two_tokenizers_do_not(tmp_path, capsys):
    """The manifest names the tokenizer by the sha256 of the tokenizer.json
    it loaded; where a host keeps it is no part of what a run measures."""
    _arm(tmp_path / "a", manifest(endpoints={"tokenizer": "/scratch/a/tok", "tokenizer_sha256": "1" * 64}),
         CONTROL)
    _arm(tmp_path / "b", manifest(endpoints={"tokenizer": "/home/b/tok", "tokenizer_sha256": "1" * 64}), ARM)
    assert ab_report.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    assert "model: identical" in capsys.readouterr().out
    _arm(tmp_path / "c", manifest(endpoints={"tokenizer": "/scratch/a/tok", "tokenizer_sha256": "2" * 64}),
         ARM)
    with pytest.raises(SystemExit, match="model"):
        ab_report.main([str(tmp_path / "a"), str(tmp_path / "c")])


def test_an_effort_or_policy_change_is_listed_once(tmp_path, capsys):
    """The effort's identity is its arm env flag and the policy's its config
    key; the method stamp only records them."""
    effort = {"reasoning_effort": "0.6"}
    _arm(tmp_path / "a", manifest(), CONTROL)
    _arm(tmp_path / "b", manifest(method=effort, search_env_flags={"SEARCH_SAMPLING_REASONING_EFFORT": "0.6"}),
         ARM)
    _arm(tmp_path / "c", manifest({**CONTROL_CONFIG, "policy": "visa"}, method={"policy": "visa"}), ARM)
    assert ab_report.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    assert capsys.readouterr().out.count("'0.6'") == 1
    assert ab_report.main([str(tmp_path / "a"), str(tmp_path / "c")]) == 0
    assert capsys.readouterr().out.count("'visa'") == 1


def test_a_config_knob_the_run_exports_to_its_arm_env_is_listed_once(tmp_path, capsys):
    """The arm env carries an exported knob as the run resolved it, a shell
    override included, so its config key is not listed beside it."""
    control = manifest(search_env_flags={"SEARCH_EXAMINER": "1", "SEARCH_LAUNCH_L": "5",
                                         "SEARCH_KEEP_M": "3"})
    arm_config = {**NO_EXAMINER, "ensemble": {**CONTROL_CONFIG["ensemble"], "launch_l": 1, "keep_m": 1}}
    arm = manifest(arm_config, config_sha256="e" * 64,
                   search_env_flags={"SEARCH_EXAMINER": "0", "SEARCH_LAUNCH_L": "1", "SEARCH_KEEP_M": "1"})
    _arm(tmp_path / "a", control, CONTROL)
    _arm(tmp_path / "b", arm, ARM)
    assert ab_report.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    listed = [line for line in capsys.readouterr().out.splitlines()
              if "examiner" in line.lower() or "launch_l" in line.lower() or "keep_m" in line.lower()]
    assert [line.strip().removeprefix("- ") for line in listed] == [
        "arm env SEARCH_EXAMINER: '1' -> '0'", "arm env SEARCH_KEEP_M: '3' -> '1'",
        "arm env SEARCH_LAUNCH_L: '5' -> '1'"]
