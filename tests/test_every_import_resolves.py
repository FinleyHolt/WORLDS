"""Every intra-repo ``from X import Y`` names something X defines.

A function-local import of a removed name raises only when that function
runs, and a broad handler around the call can turn the ImportError into a
silent fallback. This walks every import statement, at any depth, and
checks it statically against the imported module.
"""

from __future__ import annotations

import ast
import importlib
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGES = ("worlds", "benchmarks", "baselines")
#: Where the imports are read: the packages, and the suite, whose own imports
#: of the packages must resolve as well.
SCANNED = (*PACKAGES, "tests")


def _imports():
    for pkg in SCANNED:
        for path in sorted((ROOT / pkg).rglob("*.py")):
            rel = path.relative_to(ROOT).with_suffix("")
            parts = list(rel.parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if node.level:
                    base = parts[: len(parts) - node.level + (1 if path.name == "__init__.py" else 0)]
                    module = ".".join(base + ([node.module] if node.module else []))
                else:
                    module = node.module or ""
                if module.split(".")[0] not in PACKAGES:
                    continue
                for alias in node.names:
                    if alias.name != "*":
                        yield f"{path.relative_to(ROOT)}:{node.lineno}", module, alias.name


@pytest.mark.parametrize("where,module,name", list(_imports()))
def test_the_import_resolves(where, module, name):
    mod = importlib.import_module(module)
    if hasattr(mod, name):
        return
    importlib.import_module(f"{module}.{name}")  # a submodule imported by name
