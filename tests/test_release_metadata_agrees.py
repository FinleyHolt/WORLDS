"""The package metadata and the citation file name one release and one paper.

``CITATION.cff``'s version is the package's, its software title is the
paper's title, and both list the paper's authors in the paper's order.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[1]


def test_citation_and_pyproject_agree():
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text())["project"]
    cff = yaml.safe_load((_ROOT / "CITATION.cff").read_text())
    assert cff["cff-version"] == "1.2.0"
    assert str(cff["version"]) == project["version"]
    assert cff["title"] == cff["preferred-citation"]["title"]
    assert cff["preferred-citation"]["doi"] == "10.48550/arXiv.2609.23841"
    cff_authors = [f"{a['given-names']} {a['family-names']}" for a in cff["authors"]]
    assert cff_authors == [a["name"] for a in project["authors"]]
    assert project["urls"]["Paper"].endswith("2609.23841")
