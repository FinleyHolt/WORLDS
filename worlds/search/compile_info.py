"""Per-turn compile-info shape returned by ``SearchLoop.update_compile``.

Splits the engine's turn output into two views:

* ``info`` — the dashboard-facing summary the recorder writes into
  ``step.compile``: parsed-instruction string, resolver clause lines,
  ensemble counts, timing, unresolved anchors. Stable shape, JSON-safe
  values.
* ``raw`` — the full ``WorldsCompiler`` dict (alive_rids, broken_rids,
  layers, receipt, ensemble, ...). Consumed by the per-turn receipt
  writer and the per-turn log summary.

The ``extract_*`` helpers below pull the human-readable bits out of
``raw`` so callers don't have to navigate the receipt schema themselves.
They are pure functions of the compiler result; no engine state needed.
"""

from __future__ import annotations

from dataclasses import dataclass


def extract_resolver_clauses(result: dict) -> list[str]:
    """Flatten the receipt's per-clause resolutions into human-readable strings."""
    receipt = result.get("receipt") or {}
    clauses = receipt.get("clauses")
    out: list[str] = []
    if isinstance(clauses, list):
        for c in clauses:
            if not isinstance(c, dict):
                continue
            cid = c.get("id", "?")
            raw = str(c.get("raw") or c.get("anchor") or "").strip()
            resolved = (
                c.get("resolved_ids")
                or c.get("matches")
                or c.get("source")
                or c.get("result")
            )
            if isinstance(resolved, list):
                resolved_s = ", ".join(str(r) for r in resolved[:6])
            else:
                resolved_s = str(resolved or "").strip()
            line = f"[{cid}] {raw}"
            if resolved_s:
                line += f"  →  {resolved_s}"
            out.append(line)
    program = result.get("program") or {}
    layers = program.get("layers") or []
    for i, layer in enumerate(layers):
        src = layer.get("source", "?")
        tfs = layer.get("transforms") or []
        out.append(f"  paint[{i}] {src}  transforms={tfs}")
    return out


def extract_program_summary(result: dict) -> str:
    """Compact summary built from the receipt (source-of-truth)."""
    receipt = result.get("receipt") or {}
    noun = receipt.get("target_noun") or "?"
    n_clauses = len(receipt.get("clauses") or [])
    alive = result.get("alive_rids") or []
    broken = result.get("broken_rids") or []
    return (
        f"target={noun} | clauses={n_clauses} | alive={len(alive)} broken={len(broken)}"
    )


@dataclass(frozen=True)
class CompileTurnResult:
    """Engine output of one ``update_compile`` call.

    ``info`` is the dashboard-facing dict (stable keys, JSON-safe).
    ``raw`` is the full compiler result; the harness passes it into the
    per-turn receipt writer and the summary logger.
    """

    info: dict
    raw: dict


def build_compile_info(
    *,
    result: dict,
    instruction: str,
    wall_s: float,
) -> dict:
    """Assemble the ``info`` dict from a compiler ``result``.

    Centralised so the engine and any out-of-loop tooling agree on the
    dashboard-facing shape.
    """
    ensemble = result.get("ensemble") or {}
    return {
        "wall_s": round(float(wall_s), 3),
        "parsed_instruction": extract_program_summary(result),
        "resolver_clauses": extract_resolver_clauses(result),
        "instruction": instruction,
        "ensemble_n": int(ensemble.get("n_reasoners") or 0),
        "ensemble_valid": int(ensemble.get("n_valid") or 0),
        "alive_rids": list(ensemble.get("alive_rids") or []),
        "broken_rids": list(ensemble.get("broken_rids") or []),
        "timing_ms": result.get("timing_ms") or {},
        "unresolved_anchors": [
            a.get("anchor") for a in (result.get("unresolved_anchors") or [])
        ],
    }
