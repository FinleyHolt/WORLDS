#!/usr/bin/env python3
"""Build the offline GT colour table for the gt_perfect diagnostic tier.

CityRefer's human descriptions encode each car's true appearance, so a
per-object colour is parsed from them instead of from pixels. Output:
``{map_name: {object_id: {"color": <word>, "color_conf": "1.000"}}}``, the
file ``configs/citynav_gtperfect.yaml`` names under
``gt_perfect.color_table_path`` and ``worlds/bench/perception_adapter.py``
reads per map.

Anti-cheat, the part that makes the diagnostic valid:

* Cue independence. The episode cue is the target's ``descriptions[0]``
  (``adapter.parse_episode``). For any object that is an episode target,
  its cue strings are EXCLUDED from its colour vote; the colour comes only
  from its other descriptions. ``--include-cue`` disables the guard for the
  "true colour of every car" stance the inclusive table takes.
* Every object, not target-only: a target-only table is a target hint.
* Vocabulary: only recognised colour words are emitted; anything else is
  dropped, never injected.

Run from the repo root:
``python -m worlds.bench.build_gt_color_table --split train_seen --out data/gt_color_table_inclusive.json --include-cue``
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from worlds.bench.adapter import load_objects, load_split, parse_episode
from worlds.bench.paths import OBJECTS_JSON, split_path

_RECOGNIZED = {
    "white", "silver", "gray", "black", "red", "maroon", "orange",
    "brown", "tan", "beige", "gold", "yellow", "green", "blue", "purple",
}
_NORMALIZE = {"grey": "gray", "golden": "gold", **{c: c for c in _RECOGNIZED}}
# "pink" is matched so it can be DROPPED rather than read as another word.
_COLOR_RE = re.compile(
    r"\b(" + "|".join(sorted({*_NORMALIZE, "pink"}, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _colors_in(text: str) -> list[str]:
    out = []
    for m in _COLOR_RE.finditer(text or ""):
        norm = _NORMALIZE.get(m.group(1).lower())
        if norm in _RECOGNIZED:
            out.append(norm)
    return out


def build_cue_excludes(rows: list[dict]) -> dict[tuple[str, str], set[str]]:
    """``{(map, object_id): {normalised cue strings}}`` over the split rows."""
    excludes: dict[tuple[str, str], set[str]] = {}
    for idx, row in enumerate(rows):
        ep = parse_episode(row, row_index=idx)
        cue = _norm_text(ep.description)
        for tid in ep.target_object_ids:
            excludes.setdefault((ep.map_name, str(int(tid))), set())
            if cue:
                excludes[(ep.map_name, str(int(tid)))].add(cue)
    return excludes


def vote_color(descriptions: list[str], exclude_norm: set[str] | None) -> str | None:
    """Modal recognised colour over ``descriptions`` minus the excluded cue
    strings; ties break alphabetically; ``None`` when no colour is named."""
    counts: Counter[str] = Counter()
    for d in descriptions:
        if exclude_norm and _norm_text(d) in exclude_norm:
            continue
        counts.update(_colors_in(d))
    if not counts:
        return None
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def build_table(
    objects_by_map: dict, cue_excludes: dict, car_only: bool
) -> tuple[dict, dict]:
    table: dict[str, dict[str, dict]] = {}
    stats = Counter()
    for mn, objs in objects_by_map.items():
        for obj in objs:
            stats["objects"] += 1
            is_car = obj.object_type.lower() == "car"
            if car_only and not is_car:
                continue
            stats["cars"] += is_car
            excl = cue_excludes.get((mn, str(obj.id)))
            stats["targets"] += excl is not None
            color = vote_color(obj.descriptions, excl)
            if color is None and excl is not None:
                stats["targets_lost_to_cue_guard"] += vote_color(obj.descriptions, None) is not None
            if color is not None:
                table.setdefault(mn, {})[str(obj.id)] = {"color": color, "color_conf": "1.000"}
                stats["with_color"] += 1
                stats["targets_with_color"] += excl is not None
    return table, dict(stats)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--objects", default=str(OBJECTS_JSON), help="cityrefer/objects.json")
    ap.add_argument("--split", required=True, nargs="+", help="split name(s), e.g. train_seen")
    ap.add_argument("--out", required=True, help="output colour table JSON")
    ap.add_argument("--all-objects", action="store_true", help="every object_type, not cars only")
    ap.add_argument(
        "--include-cue", action="store_true",
        help="disable the cue-independence guard: a target's colour may come "
             "from its cue description too (the inclusive table)",
    )
    args = ap.parse_args()

    objects_by_map = load_objects(Path(args.objects))
    rows = [r for sp in args.split for r in load_split(split_path(sp))]
    cue_excludes = build_cue_excludes(rows)
    if args.include_cue:
        cue_excludes = {k: set() for k in cue_excludes}
    table, stats = build_table(objects_by_map, cue_excludes, car_only=not args.all_objects)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(table, indent=0, sort_keys=True))
    print(f"wrote {args.out}: {sum(len(v) for v in table.values())} coloured objects "
          f"across {len(table)} maps")
    for k, v in sorted(stats.items()):
        print(f"  {k:28s}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
