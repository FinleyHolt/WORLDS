"""Bootstrap for the pinned upstream CityNav checkout.

The upstream benchmark repo (water-cookie/citynav, package
``gsamllavanav``) ships no Python packaging — no ``pyproject.toml`` and
no ``__init__.py`` — so it cannot be pip-installed. We depend on it as
a git submodule pinned at a known commit (``third_party/citynav``; see
``.gitmodules`` and ``VENDOR.md``) and import its modules as namespace
packages by putting the checkout on ``sys.path``.

``upstream_root()`` resolves the checkout: ``CITYNAV_UPSTREAM_DIR`` env
override first, else ``<repo_root>/third_party/citynav``. It raises a
clear error naming ``git submodule update --init`` when the checkout is
missing (e.g. a non-recursive clone).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]


def upstream_root() -> Path:
    """Return the upstream CityNav checkout, adding it to ``sys.path``."""
    override = os.environ.get("CITYNAV_UPSTREAM_DIR", "").strip()
    root = Path(override).expanduser() if override else _REPO_ROOT / "third_party" / "citynav"
    if not (root / "gsamllavanav" / "mapdata.py").is_file():
        raise ImportError(
            f"upstream CityNav checkout not found at {root} (gsamllavanav/"
            "mapdata.py missing). Clone this repo with --recursive, or run "
            "`git submodule update --init`, or point CITYNAV_UPSTREAM_DIR "
            "at a checkout of https://github.com/water-cookie/citynav."
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root
