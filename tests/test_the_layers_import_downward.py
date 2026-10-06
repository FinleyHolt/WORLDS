"""The three packages are layers, and every import points down them.

``worlds`` is the method (the Structured World State, the perception client,
the Reasoners, Examiner and Judge, the LLM client); ``benchmarks`` is the
harness that drives it (the CityNav runner, its readers, the flight
executor); ``baselines`` are the comparison policies, which fill the
runner's policy seam. So the method imports neither harness nor baseline,
and the harness imports no baseline: the runner resolves a baseline's entry
by the name its policy table holds (``benchmarks.citynav.run.config.
POLICIES``) when an episode dispatches. Every import statement counts, at
any depth, a function-local one included, and so does a module named to
``importlib.import_module`` as a string literal. Vacuity floor: the scan
reads the three trees' modules and finds the imports the layering allows
(the harness importing the method, a baseline importing the runner's seam).
"""

from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: What each layer may not import.
FORBIDDEN = {
    "worlds": {"benchmarks", "baselines"},
    "benchmarks": {"baselines"},
}


def _imported_tops(path: pathlib.Path) -> set[str]:
    """The top-level package of every module ``path`` imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tops: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            tops.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            tops.add(node.module.split(".")[0])
        elif (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", getattr(node.func, "id", None)) in ("import_module", "__import__")
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            tops.add(node.args[0].value.split(".")[0])
    return tops


def _modules(layer: str) -> list[pathlib.Path]:
    return sorted((ROOT / layer).rglob("*.py"))


def test_no_layer_imports_one_above_it():
    crossings = [
        f"{path.relative_to(ROOT)} imports {top}"
        for layer, forbidden in FORBIDDEN.items()
        for path in _modules(layer)
        for top in sorted(_imported_tops(path) & forbidden)
    ]
    assert not crossings, crossings


def test_the_scan_sees_the_imports_the_layering_allows():
    assert len(_modules("worlds")) > 50 and len(_modules("benchmarks")) > 10
    assert "worlds" in _imported_tops(ROOT / "benchmarks" / "citynav" / "run" / "episode.py")
    assert "benchmarks" in _imported_tops(ROOT / "baselines" / "seam.py")
