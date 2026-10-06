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


def _requirement(requirements: list[str], name: str) -> str:
    (req,) = [r for r in requirements if r.split(";")[0].replace(" ", "").startswith(name)]
    return req.replace(" ", "")


def test_the_versions_that_move_numbers_are_pinned_alike():
    """CP-SAT's covers differ between ortools releases, and OpenCV 4's
    ``warpAffine`` differs from 5's on half the pixels of an ortho crop: the
    package, the conda spec and the lock hold one ortools and one OpenCV 5.0."""
    deps = tomllib.loads((_ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    assert _requirement(deps, "ortools") == "ortools==9.11.4210"
    assert _requirement(deps, "opencv-python-headless") == "opencv-python-headless>=5.0,<5.1"
    env = yaml.safe_load((_ROOT / "environment.yml").read_text())["dependencies"]
    (pip,) = [d["pip"] for d in env if isinstance(d, dict)]
    assert _requirement(pip, "ortools") == "ortools==9.11.4210"
    assert _requirement([d for d in env if isinstance(d, str)], "opencv") == "opencv>=5.0,<5.1"
    lock = yaml.safe_load((_ROOT / "environment.lock.yml").read_text())["dependencies"]
    (locked_pip,) = [d["pip"] for d in lock if isinstance(d, dict)]
    assert "ortools==9.11.4210" in locked_pip
    (opencv,) = [d for d in lock if isinstance(d, str) and d.startswith("opencv=")]
    assert opencv.split("=")[1].startswith("5.0.")


def test_the_license_expression_names_every_license_the_wheel_ships():
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text())["project"]
    assert project["license"] == "MIT AND Apache-2.0"
    assert (_ROOT / "LICENSES" / "Apache-2.0.txt").is_file()


def test_the_vendored_parser_names_both_copies_it_came_from():
    """The file header names the Hugging Face Qwen3-Coder copy it was taken
    from and the vLLM file it equals; the notices table names both."""
    rel = "worlds/llm/vendor/qwen3coder_tool_parser.py"
    header = (_ROOT / rel).read_text()[:600]
    (row,) = [line for line in (_ROOT / "THIRD_PARTY_NOTICES.md").read_text().splitlines()
              if line.startswith(f"| `{rel}`")]
    for source in ("huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct", "vllm"):
        assert source in header and source in row, source
