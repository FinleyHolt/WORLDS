"""No function in the tree reads a name nothing defines.

A parameter accepted by a public method and never forwarded to the
worker it wraps left the worker reading a global that did not exist; the
suite stayed green because the one test on that path stubbed the method.
The compiler's own symbol tables say which names a function reads as
globals; every one must be a module-level name or a builtin.
"""
from __future__ import annotations

import builtins
import pathlib
import symtable

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGES = ("worlds", "benchmarks", "baselines")


def undefined_globals(path: pathlib.Path) -> list[tuple[str, str]]:
    src = path.read_text()
    top = symtable.symtable(src, str(path), "exec")
    module_names = {s.get_name() for s in top.get_symbols()}
    out: list[tuple[str, str]] = []

    def walk(table):
        for child in table.get_children():
            if child.get_type() == "function":
                for sym in child.get_symbols():
                    name = sym.get_name()
                    if (
                        sym.is_global()
                        and sym.is_referenced()
                        and not sym.is_assigned()
                        and name not in module_names
                        and not hasattr(builtins, name)
                        and name not in ("__class__", "__file__", "__name__", "__doc__", "__spec__")
                    ):
                        out.append((child.get_name(), name))
            walk(child)

    walk(top)
    return out


def test_every_global_a_function_reads_exists():
    # A ``tests`` part of the path RELATIVE to the repo: a checkout that itself
    # sits under a directory named tests must still be read.
    files = [p for pkg in PACKAGES for p in (ROOT / pkg).rglob("*.py")
             if "tests" not in p.relative_to(ROOT).parts]
    assert len(files) > 60, len(files)  # vacuity floor
    bad = {str(p.relative_to(ROOT)): undefined_globals(p) for p in files}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, bad
