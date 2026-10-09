"""Every command in the readers' paper-number table runs as written.

``benchmarks/citynav/analysis/README.md`` maps each number in the paper to a
reader command over the run roots the repository README's commands write.
This builds those roots from one run the runner itself writes (the ``flown_run`` fixture),
each arm's manifest stamped as that arm's run would stamp it, runs every
command in the table with ``output/`` under the test's directory and its globs
expanded as a shell would, and checks that each exits 0 and prints every line
or column the table tells a reader to read. A command that changed its
arguments, a reader that refuses the roots it documents, or a name the reader
does not print fails here.
"""

from __future__ import annotations

import importlib
import json
import re
import shlex
import shutil
from pathlib import Path

from benchmarks.citynav.paths import REPO_ROOT

README = REPO_ROOT / "benchmarks" / "citynav" / "analysis" / "README.md"

#: Each root the table names, as the arm's manifest differs from the full run's.
ARMS = {
    "full": {},
    "no_examiner": {"config_sha256": "e" * 64, "config_resolved": {"examiner_enabled": False}},
    **{f"reasoners_{k}": {"config_sha256": f"{k}" * 64, "search_env_flags": {
        "SEARCH_LAUNCH_L": str(k), "SEARCH_KEEP_M": str(k)}} for k in (1, 2, 4, 8)},
    "visa": {"method": {"policy": "visa"}},
    "geonav": {"method": {"policy": "geonav"}},
    **{f"effort/{policy}_{effort}": {"method": {"policy": policy, "reasoning_effort": effort}}
       for policy in ("worlds", "visa", "geonav") for effort in ("0.5", "0.9")},
}


def _arms(root: Path, out: Path) -> None:
    for name, changes in ARMS.items():
        arm = out / name
        shutil.copytree(root, arm)
        manifest = json.loads((arm / "run_manifest.json").read_text())
        # As a run that discovered its serve stamps it.
        manifest["endpoints"].update(model_id="inkling-small", tokenizer="inkling-small-nvfp4",
                                     tokenizer_sha256="7" * 64)
        for key, value in changes.items():
            if isinstance(value, dict):
                manifest.setdefault(key, {}).update(value)
            else:
                manifest[key] = value
        (arm / "run_manifest.json").write_text(json.dumps(manifest))


def _table(header: str = "| Paper number | Command |") -> list[tuple[str, list[str]]]:
    """``(command, the names the row tells a reader to read)`` per row."""
    lines = README.read_text().splitlines()
    start = lines.index(header)
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        cell = re.split(r"(?<!\\)\|", line.strip().strip("|"))[-1]
        spans = [s.replace("\\|", "|") for s in re.findall(r"`([^`]+)`", cell)]
        rows.append((spans[0], spans[1:]))
    return rows


def _argv(command: str, base: Path) -> list[str]:
    argv = []
    for token in shlex.split(command)[1:]:
        if token.startswith("output/") and "*" in token:
            matched = sorted(str(p) for p in base.glob(token))
            argv += matched or [str(base / token)]
        elif token.startswith("output/"):
            argv.append(str(base / token))
        else:
            argv.append(token)
    return argv


def test_every_paper_number_command_runs_as_written(tmp_path, monkeypatch, capsys, flown_run):
    root, resume = flown_run.root, flown_run.resume
    resume()
    _arms(root, tmp_path / "output")

    ran = 0
    previous = ""
    for command, names in _table():
        reader = command.split()[0]
        try:
            module = importlib.import_module(f"benchmarks.citynav.analysis.{reader}")
        except ModuleNotFoundError:
            # A row that points into the command above it.
            for name in (command, *names):
                assert name in previous, f"{name!r} is not in the output of the command above"
            continue
        capsys.readouterr()
        assert module.main(_argv(command, tmp_path)) == 0, command
        previous = capsys.readouterr().out
        for name in names:
            assert name in previous, f"{command}: prints no {name!r}"
        ran += 1
    assert ran == 14


def test_every_panel_command_runs_as_written(tmp_path, flown_run):
    """The panels' table runs the same way, over the same roots."""
    flown_run.resume()
    _arms(flown_run.root, tmp_path / "output")
    panels = _table("| Panel | Command |")
    for command, _names in panels:
        module = importlib.import_module(f"benchmarks.citynav.analysis.{command.split()[0]}")
        assert module.main(_argv(command, tmp_path)) == 0, command
    assert len(panels) == 3
