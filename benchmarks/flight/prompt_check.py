"""What the OSM prior makes of an instruction, before it is flown.

    python -m benchmarks.flight.prompt_check --map stanford_block_0 --target 205,185 \\
        "Fly to Memorial Way, the block just south of Frost Amphitheatre ..."
    python -m benchmarks.flight.prompt_check --row 1        # a paper set row, its target from the row

The Reasoners ground an instruction through the Find tool, which matches
words against OSM tag values verbatim, and through relations the graph
computes from geometry. This reads the bake the same way and reports:

- every named or addressed feature whose name the instruction contains,
  how many features share that name (an anchor with several is a weak
  one: "Barnes Court" is three segments and a parking aisle), and where
  each sits relative to the target;
- the target's same-class neighbours within a radius, the twins an
  Examiner has to tell apart at the frame's resolution;
- each compass word in the instruction, checked against the graph's
  own reading of anchor -> target with the bake's row direction;
- words that grade poorly at 13 cm a pixel: counts, superlatives.

It changes nothing; it is the check to run on a field-edited prompt
before pressing Prepare.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

from worlds.bench.paths import TILES_DIR, split_path

COMPASS_WORDS = ("north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest")
COUNT_WORDS = re.compile(r"\b(a dozen|dozens?|\d+ (?:stalls|cars|rows|spaces))\b|\b(only|smallest|largest|biggest|closest|nearest|farthest|at most|at least)\b", re.I)
_CLASS_OF = {"parking": "parking", "buildings": "building", "leisure": "leisure", "roads": "road", "pois": "poi",
             "natural": "natural", "landuse": "landuse", "water": "water", "man_made": "man_made"}


def _centroid(feat: dict) -> tuple[float, float]:
    c = feat["world_contour"]
    return (sum(p[0] for p in c) / len(c), sum(p[1] for p in c) / len(c))


#: Tag values the Find tool matches as words, beside names and addresses.
_WORD_TAGS = ("sport", "leisure", "amenity", "tourism", "shop", "natural", "landuse", "building")
#: Categories a target is looked for in, by default: the things an instruction names.
_TARGET_CATEGORIES = ("parking", "leisure", "buildings", "pois", "natural", "water", "man_made")


def _names(feat: dict) -> list[str]:
    out = []
    if feat.get("name"):
        out.append(str(feat["name"]))
    if feat.get("addr_housenumber") and feat.get("addr_street"):
        out.append(f"{feat['addr_housenumber']} {feat['addr_street']}")
    return out


def _words(feat: dict) -> list[str]:
    """Descriptive tag values ("baseball", "stadium"), matched as whole words."""
    out = []
    for k in _WORD_TAGS:
        v = feat.get(k)
        if isinstance(v, str) and len(v) >= 4 and v not in ("yes", "no"):
            out.append(v.replace("_", " "))
    return out


def load_features(map_name: str, tiles_dir: Path | None = None) -> dict:
    """The bake's features; a Stanford map reads ``tiles/stanford_v1`` unless told otherwise."""
    if tiles_dir is None:
        stanford = Path(__file__).resolve().parents[2] / "tiles" / "stanford_v1"
        tiles_dir = stanford if map_name.startswith("stanford") and stanford.is_dir() else TILES_DIR
    return json.loads((Path(tiles_dir) / f"{map_name}_features.json").read_text())


def check(text: str, features: dict, target_xy: tuple[float, float] | None, *, twin_radius_m: float = 100.0,
          target_categories: tuple[str, ...] | None = None) -> dict:
    """The report as a dict; ``render`` prints it."""
    from worlds.sws.spatial import cardinal_direction

    low = text.lower()
    by_name: dict[str, list[tuple[str, dict]]] = {}
    by_word: dict[str, list[tuple[str, dict]]] = {}
    for cat, feats in features.items():
        for i, f in enumerate(feats):
            for name in _names(f):
                by_name.setdefault(name.lower(), []).append((f"{cat}_{i}", f))
            for w in _words(f):
                by_word.setdefault(w.lower(), []).append((f"{cat}_{i}", f))
    anchors = []
    for name, hits in list(by_name.items()) + [(w, h) for w, h in by_word.items() if re.search(rf"\b{re.escape(w)}\b", low)]:
        if len(name) < 4 or name not in low or len(hits) > 12:
            continue  # a value dozens of features carry ("parking") anchors nothing
        rows = []
        for fid, f in hits:
            x, y = _centroid(f)
            entry = {"fid": fid, "xy": (round(x), round(y)), "cells": len(f.get("cells") or [])}
            if target_xy is not None:
                entry["dist_m"] = round(math.hypot(x - target_xy[0], y - target_xy[1]))
            rows.append(entry)
        anchors.append({"name": name, "n": len(hits), "features": sorted(rows, key=lambda r: r.get("dist_m", 0))[:6]})
    anchors.sort(key=lambda a: min((r.get("dist_m", 1e9) for r in a["features"]), default=1e9))

    twins = []
    target = None
    if target_xy is not None:
        best = None
        for cat, feats in features.items():
            if cat not in (target_categories or _TARGET_CATEGORIES):
                continue
            for i, f in enumerate(feats):
                if len(f.get("world_contour") or []) < 3 or len(f.get("cells") or []) < 10:
                    continue
                x, y = _centroid(f)
                d = math.hypot(x - target_xy[0], y - target_xy[1])
                if best is None or d < best[0]:
                    best = (d, cat, i, f)
        if best is not None:
            d, cat, i, f = best
            target = {"fid": f"{cat}_{i}", "cells": len(f.get("cells") or []), "dist_m": round(d), "names": _names(f)}
            tx, ty = _centroid(f)
            for j, g in enumerate(features[cat]):
                if j == i or len(g.get("world_contour") or []) < 3:
                    continue
                gx, gy = _centroid(g)
                dd = math.hypot(gx - tx, gy - ty)
                if dd <= twin_radius_m:
                    twins.append({"fid": f"{cat}_{j}", "dist_m": round(dd), "cells": len(g.get("cells") or []), "names": _names(g),
                                  "direction": cardinal_direction(f["centroid_row"], f["centroid_col"], g["centroid_row"], g["centroid_col"], n_ways=8)})
            twins.sort(key=lambda t: t["dist_m"])

    compass = []
    if target is not None:
        tcat, ti = target["fid"].rsplit("_", 1)
        tf = features[tcat][int(ti)]
        for a in anchors:
            for r in a["features"][:1]:
                acat, ai = r["fid"].rsplit("_", 1)
                af = features[acat][int(ai)]
                word = cardinal_direction(af["centroid_row"], af["centroid_col"], tf["centroid_row"], tf["centroid_col"], n_ways=8)
                back = cardinal_direction(tf["centroid_row"], tf["centroid_col"], af["centroid_row"], af["centroid_col"], n_ways=8)
                compass.append({"anchor": a["name"], "target_is": word, "anchor_is": back, "dist_m": r.get("dist_m")})
    said = [w for w in COMPASS_WORDS if re.search(rf"\b{w}\b", low)]
    weak = [m.group(0) for m in COUNT_WORDS.finditer(text)]
    return {"anchors": anchors, "target": target, "twins": twins, "compass": compass, "compass_words": said, "weak_words": weak}


def render(report: dict) -> str:
    out = []
    out.append("anchors (features whose OSM name the instruction contains):")
    if not report["anchors"]:
        out.append("  none: nothing here is a name the Find tool matches verbatim")
    for a in report["anchors"]:
        flag = "" if a["n"] == 1 else f"  <- {a['n']} features share this name"
        out.append(f"  {a['name']!r}{flag}")
        for r in a["features"]:
            out.append(f"      {r['fid']:<16} at {r['xy']}  {r['cells']:>5} cells" + (f"  {r['dist_m']:>4} m from target" if "dist_m" in r else ""))
    t = report["target"]
    if t:
        out.append(f"target: {t['fid']} ({t['cells']} cells{', ' + ', '.join(t['names']) if t['names'] else ''}), {t['dist_m']} m from the given xy")
        out.append("same-class neighbours within the radius (the Examiner must tell these apart):")
        if not report["twins"]:
            out.append("  none")
        for w in report["twins"]:
            out.append(f"  {w['fid']:<16} {w['dist_m']:>4} m {w['direction']:<10} {w['cells']:>5} cells" + (f"  {', '.join(w['names'])}" if w["names"] else ""))
        if report["compass"]:
            out.append("the graph's compass, anchor -> target (row direction as the bake declares):")
            for c in report["compass"]:
                out.append(f"  target is {c['target_is']} of {c['anchor']!r}; {c['anchor']!r} is {c['anchor_is']} of the target ({c['dist_m']} m)")
    if report["compass_words"]:
        out.append(f"compass words in the instruction: {', '.join(report['compass_words'])}  (check them against the lines above)")
    if report["weak_words"]:
        out.append(f"words that grade poorly at a frame's resolution: {', '.join(sorted(set(report['weak_words'])))}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("text", nargs="?", help="the instruction; or --row")
    ap.add_argument("--row", type=int, default=None, help="a row of the paper set (--set), its text and target")
    ap.add_argument("--set", default="stanford_paper")
    ap.add_argument("--map", default="stanford_block_0")
    ap.add_argument("--tiles", type=Path, default=None, help="the bake dir; a Stanford map defaults to tiles/stanford_v1")
    ap.add_argument("--target", default=None, help="tile-local x,y the instruction means")
    ap.add_argument("--radius", type=float, default=100.0, help="same-class neighbour radius, m")
    ap.add_argument("--category", default=None, help="the target's bake category (parking, leisure, buildings, pois, ...)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    text, target = args.text, None
    if args.target:
        x, y = args.target.split(",")
        target = (float(x), float(y))
    if args.row is not None:
        row = json.loads(split_path(args.set).read_text())[args.row]
        text = row["descriptions"][0]
        tp = (row.get("target_positions") or [[None]])[0]
        if tp and tp[0] is not None and target is None:
            target = (float(tp[0]), float(tp[1]))
    if not text:
        ap.error("an instruction or --row")
    os.environ.setdefault("SEARCH_ROWS_NORTHWARD", "1" if args.map.startswith("stanford") else "0")
    report = check(text, load_features(args.map, args.tiles), target, twin_radius_m=args.radius,
                   target_categories=(args.category,) if args.category else None)
    print(json.dumps(report, indent=2) if args.json else render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
