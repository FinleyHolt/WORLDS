"""The ``benchmarks`` package root: run provenance shared by the eval harness.

The CityNav harness lives in ``benchmarks.citynav`` (row contract, scoring
seam, run manifest, fleet driver); the canonical SR readers in
``benchmarks.citynav.analysis``. This root holds only the provenance stamp.

Provenance is the audit surface behind every SR number. Two packages ship
(``worlds`` and ``benchmarks``), so an editable install can in principle bind
them to different checkouts; ``stamp_repo_provenance()`` records each
package's resolved path so cross-package skew is visible rather than silent.
What it records is *which code ran*: the git commit (or the ``.eval_commit``
rsync stamp), the resolved package paths, and the run's config hash / split /
seed / served model. That triple -- ``(sha, run, config)`` -- is what lets any
number be reproduced or contested.
"""

from __future__ import annotations

import pathlib

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _git_provenance() -> dict:
    """Best-effort commit + dirty flag for this checkout. Never raises.

    The deploy stamp outranks git, and the order matters more than it looks.
    ``.eval_commit`` exists only because a deploy put this code here, so it
    describes what is ON DISK; a ``.git`` on a deploy target describes a
    checkout rsync has since written over, and the two disagree the moment the
    clone falls behind. A site carries no ``.git`` at all, so git-first there
    leaves every number provenance-less -- which is the same as unquotable.

    A dev checkout has no stamp, so git still answers there, which is what
    makes the precedence safe rather than merely different.

    """
    import subprocess

    out: dict = {"git_commit": None, "git_dirty": None}
    try:
        stamp = (_REPO_ROOT / ".eval_commit").read_text().strip()
        if stamp:
            out["git_commit"] = stamp
            out["git_dirty"] = (_REPO_ROOT / ".eval_dirty").exists()
            return out
    except Exception:  # noqa: BLE001
        pass
    try:
        commit = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if commit.returncode == 0:
            out["git_commit"] = commit.stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        )
        if status.returncode == 0:
            out["git_dirty"] = bool(status.stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    return out


def _resolved_package_paths() -> dict:
    """Resolve each installed package's origin WITHOUT importing it.

    ``importlib.util.find_spec`` walks the same ``sys.path`` a future import
    will, so each path is what ``import <pkg>`` binds to -- making editable
    skew visible in the record rather than silent.
    """
    import importlib.util

    out: dict = {}
    for pkg in ("worlds", "benchmarks"):
        try:
            spec = importlib.util.find_spec(pkg)
            out[pkg] = spec.origin if spec is not None else None
        except Exception:  # noqa: BLE001
            out[pkg] = None
    return out


def sha256_file(path: str | pathlib.Path) -> str | None:
    """Hex sha256 of a file's bytes (pins config identity). None on error."""
    import hashlib

    try:
        return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    except Exception:  # noqa: BLE001
        return None


def repo_provenance(
    *,
    config_path: str | pathlib.Path | None = None,
    split: str | None = None,
    seed: int | None = None,
    limit: int | None = None,
    search_flags: dict | None = None,
    served_model: str | None = None,
    served_build: str | None = None,
) -> dict:
    """The full provenance record: git + resolved package paths + (optional)
    the run's config hash, split/seed/limit, flag set, and served model. Pure
    data, so it embeds into a row as readily as it logs."""
    prov: dict = {
        "repo_root": str(_REPO_ROOT),
        **_git_provenance(),
        "packages": _resolved_package_paths(),
    }
    if config_path is not None:
        prov["config"] = str(config_path)
        prov["config_sha256"] = sha256_file(config_path)
    if split is not None:
        prov["split"] = split
    if seed is not None:
        prov["seed"] = seed
    if limit is not None:
        prov["limit"] = limit
    if search_flags is not None:
        prov["search_env_flags"] = dict(search_flags)
    if served_model is not None:
        prov["served_model"] = served_model
    # The served ALIAS is not the served build: two sites serve one set of
    # weights under different names, and a pair read as a NULL through any
    # comparability check. The tokenizer identity is the finest-grained build
    # fact the endpoint spec measures.
    if served_build is not None:
        prov["served_build"] = served_build
    return prov


def stamp_repo_provenance(*, logger=None, **kwargs) -> dict:
    """Log a grep-able ``EVAL-PROVENANCE`` block and return the record. Call
    at the top of every bench entry point with whatever run context is known."""
    import logging

    prov = repo_provenance(**kwargs)
    log = logger or logging.getLogger("benchmarks.provenance")
    lines = [
        "EVAL-PROVENANCE "
        f"commit={prov.get('git_commit')} dirty={prov.get('git_dirty')} "
        f"repo_root={prov['repo_root']}",
    ]
    for name, path in prov["packages"].items():
        lines.append(f"  {name}.__file__={path}")
    if "config" in prov:
        lines.append(f"  config={prov['config']} sha256={prov.get('config_sha256')}")
    ctx = {k: prov[k] for k in ("split", "seed", "limit", "served_model") if k in prov}
    if ctx:
        lines.append("  " + "  ".join(f"{k}={v}" for k, v in ctx.items()))
    if "search_env_flags" in prov:
        lines.append(f"  search_env_flags={prov['search_env_flags']}")
    log.info("\n".join(lines))
    return prov
