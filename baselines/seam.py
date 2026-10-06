"""The seam a baseline fills, and everything both baselines share.

``run_baseline_episode`` is what the runner
(:mod:`benchmarks.citynav.run.episode`) hands the loaded episode to when the
config names a policy other than ``worlds``: the runner's policy table
(``benchmarks.citynav.run.config.POLICIES``) names this function, and the
runner resolves it by that name, so the baselines import the runner's public
seam and the runner never imports them. It builds the harness a policy
computes against, calls the policy, replays the visited stops and the commit
through the same six-action synthesis the headline arm flies, stamps the
commit for the row readers, and scores through the same epilogue.

A policy is a module ``baselines.<name>.policy`` exposing
``run_episode(harness) -> BaselineResult``. It teleports freely while it
computes (``harness.observe`` at any pose is one ortho crop) and prices each
teleport against the action budget with ``harness.budget``; the replay is
the scored truth, so a policy that stops issuing moves at the budget is
never scored on a pose the replay could not reach.
"""

from __future__ import annotations

import difflib
import importlib
import io
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from benchmarks.citynav.paths import rgbd_dir
from benchmarks.citynav.run.action_snap import Pose, snap_to_actions
from benchmarks.citynav.run.episode import EpisodeState, finish_episode, make_perception
from benchmarks.citynav.run.replay import synthesize_compliant_trajectory
from worlds.llm.endpoint_spec import OUTPUT_RESERVE_CAP
from worlds.llm.vlm import build_vision_user_content
from worlds.perception.geolocate import TileFrame
from worlds.perception.observation import Observation, crop_observation
from worlds.search.feature_tour import TourViewpoint
from worlds.search.commit_decision import (
    COMMIT_TERMINAL,
    commit_decision_path,
    stamp_commit_path,
    write_commit_decision,
)

#: Each paper's sampling temperature. GeoNav's code sends none, so it rode its
#: server's default, 1.0 here; ViSA states 0.6.
TEMPERATURE: dict[str, float] = {"geonav": 1.0, "visa": 0.6}

@dataclass
class BaselineResult:
    """What a policy hands back: the stops it flew, and the commit."""

    # Visited poses in order, start excluded: ``((x, y), altitude_m)``.
    stops: list[tuple[tuple[float, float], float]]
    # The committed target's world xy; ``None`` commits the last stop.
    commit_xy: tuple[float, float] | None
    # A label for the commit, carried as ``commit_fid`` (a mark id, a graph
    # node id, ...). Never a CityRefer id.
    commit_label: str
    # The ``commit_path`` tier: ``"<policy>:<mechanism>"``, one string per
    # mechanism so ``run_report``'s histogram names how the commit was made.
    commit_tier: str
    # The policy's own step index at which it committed, if it did.
    lock_step: int | None = None
    # Extra per-episode numbers, landed under ``metrics.<policy>_<key>``.
    extra_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Landmark:
    """A named OSM prior row: the landmark prior both papers read."""

    name: str
    contour: list[tuple[float, float]]
    centroid: tuple[float, float]
    tags: dict


class Budget:
    """Prices teleports in the six-action space.

    ``move`` commits a leg from the current pose: the actions
    :func:`snap_to_actions` needs to reach the target, the pose it actually
    reaches. ``price`` asks without committing. The replay flies the same legs
    from the same start with the same snap, so the two agree, and then flies
    the commit leg with whatever budget the walk left.
    """

    def __init__(self, max_steps: int, start: Pose) -> None:
        self.max_steps = int(max_steps)
        self.pose = start
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.max_steps - self.used

    def _end(self, xy: tuple[float, float], altitude_m: float | None) -> Pose:
        return Pose(
            float(xy[0]),
            float(xy[1]),
            float(altitude_m) if altitude_m is not None else self.pose.altitude_m,
            self.pose.heading_deg,
        )

    def price(self, xy: tuple[float, float], altitude_m: float | None = None) -> int:
        actions, _ = snap_to_actions(self.pose, self._end(xy, altitude_m))
        return len(actions)

    def affords(self, xy: tuple[float, float], altitude_m: float | None = None) -> bool:
        return self.price(xy, altitude_m) <= self.remaining

    def move(self, xy: tuple[float, float], altitude_m: float | None = None) -> int:
        actions, reached = snap_to_actions(self.pose, self._end(xy, altitude_m))
        self.used += len(actions)
        self.pose = reached
        return len(actions)


class BaselineHarness:
    """The substrate, held fixed: one object a policy computes against."""

    def __init__(
        self,
        *,
        cfg,
        episode,
        assets,
        start_alt_m: float,
        ground_z_m: float,
        workdir: Path,
        policy: str,
    ) -> None:
        self.cfg = cfg
        self.episode = episode
        self.assets = assets
        self.start_alt_m = float(start_alt_m)
        self.ground_z_m = float(ground_z_m)
        self.workdir = Path(workdir)
        self.policy = policy
        self.log_dir = self.workdir / policy
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.tile_frame = TileFrame(
            x_min=float(assets.bounds.x_min),
            y_min=float(assets.bounds.y_min),
            cell_size_m=float(assets.cell_size_m),
            grid_shape=tuple(assets.grid_shape),
        )
        # The headline arm's start pose: upstream's start heading, so a
        # policy prices the turn to its first stop as the replay flies it.
        self.budget = Budget(
            cfg.max_steps,
            Pose(float(episode.start_xy[0]), float(episode.start_xy[1]), self.start_alt_m,
                 float(episode.start_heading_deg)),
        )
        # The same per-stop wall accounting the headline arm lands, so
        # run_report's ``phase s median`` line reads a baseline the same way.
        self.phase_s: dict[str, float] = {
            "render": 0.0, "segment": 0.0, "project": 0.0, "fold": 0.0, "examine": 0.0,
        }
        self.llm_calls = 0
        self.reasoning_tokens = 0
        self.extraction_calls = 0
        self.reasoning_truncated = 0
        self.calls: list[dict] = []
        self._sam = make_perception(cfg)
        self._concepts = self._sam.concept_provider
        self._landmarks: list[Landmark] | None = None

    # -- the sensor ---------------------------------------------------------

    def observe(self, pose_xy: tuple[float, float], altitude_m: float | None = None) -> Observation:
        """The headline arm's frame at this pose: upstream's view square,
        the 0.1 m/px ortho resampled to ``rgb_upscale_px``, north-up."""
        t0 = time.perf_counter()
        obs = crop_observation(
            (float(pose_xy[0]), float(pose_xy[1])),
            altitude_m=float(altitude_m if altitude_m is not None else self.start_alt_m),
            rgbd_dir=rgbd_dir(),
            map_name=self.episode.map_name,
            rgb_upscale_px=self.cfg.rgb_upscale_px,
        )
        obs.tile = self.tile_frame
        self.phase_s["render"] += time.perf_counter() - t0
        return obs

    def view_half_m(self, altitude_m: float | None = None) -> float:
        """Half the view-square side: ``altitude - ground``."""
        alt = float(altitude_m if altitude_m is not None else self.start_alt_m)
        return max(1.0, alt - self.ground_z_m)

    def pixel_to_world(self, obs: Observation, row: float, col: float) -> tuple[float, float]:
        """A frame pixel's ground point, through the crop's own corners."""
        h, w = obs.rgb.shape[:2]
        u = float(col) / max(w - 1, 1)
        v = float(row) / max(h - 1, 1)
        (flx, fly), (frx, fry), _br, (blx, bly) = obs.ortho_view_corners_xy
        return (flx + u * (frx - flx) + v * (blx - flx), fly + u * (fry - fly) + v * (bly - fly))

    # -- the detector -------------------------------------------------------

    def detect(self, obs: Observation, concepts: list[str]) -> list:
        """SAM 3.1 over the frame for these open-vocabulary concepts."""
        if not concepts:
            return []
        t0 = time.perf_counter()
        self._concepts.set_concepts(concepts)
        out = self._sam.detect(obs, obs.pose_xy if hasattr(obs, "pose_xy") else (0.0, 0.0))
        self.phase_s["segment"] += time.perf_counter() - t0
        return out

    # -- the prior ----------------------------------------------------------

    def prior_rows(self) -> list[dict]:
        """Every OSM row of the block, flat, each carrying its bake category
        (``roads``, ``buildings``, ``pois``, ...) under ``category``."""
        out: list[dict] = []
        for category, rows in (self.assets.base_features or {}).items():
            if not isinstance(rows, list):
                continue
            for r in rows:
                if isinstance(r, dict):
                    out.append({**r, "category": category})
        return out

    def landmarks(self) -> list[Landmark]:
        """The landmark prior: one landmark per OSM ``name``.

        A street is a polyline and a bus stop is a point, so each row's
        geometry is widened to an area first (a road to its carriageway from
        its OSM width, lanes or class; a point by ten metres); rows sharing a name (the segments of one
        street) are unioned and the largest piece stands for the name, the
        way GeoNav's own loader keeps the largest object per name.
        """
        if self._landmarks is None:
            self._landmarks = _landmarks_from_rows(self.prior_rows())
        return list(self._landmarks)

    # -- the model ----------------------------------------------------------

    def jpeg(self, rgb: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(
            buf, format="JPEG", quality=int(self.cfg.examiner_jpeg_quality)
        )
        return buf.getvalue()

    def user_message(self, text: str, images: list[np.ndarray | bytes] | None = None) -> dict:
        """One user turn: the text, then each image as a JPEG data URI."""
        jpegs = [im if isinstance(im, bytes) else self.jpeg(im) for im in (images or [])]
        return {"role": "user", "content": build_vision_user_content(text, jpegs)}

    def llm_json(
        self,
        messages: list[dict],
        schema: dict,
        schema_name: str,
        *,
        max_tokens: int | None = None,
        timeout: float = 1800.0,
        attempts: int = 2,
        array_key: str | None = None,
    ) -> dict:
        """One JSON answer at the policy's temperature and the arm's reasoning effort.

        Two calls at most. The first carries no output grammar: on this serve
        a grammar applies from the first token and the reasoning span never
        opens (measured on a recorded GeoNav action call: 49 completion tokens
        and no reasoning under ``json_schema`` strict, 8,192 tokens of
        reasoning without it), so a constrained call would run every baseline
        without thinking whatever the effort says. The model reasons, then
        answers, and the answer is parsed as JSON against the schema's
        required keys. An answer that is not that JSON goes through a second,
        grammar-constrained call with reasoning off that only reshapes it. A
        first call whose cap the reasoning exhausted (no answer) falls back
        to the constrained call at the arm's effort and is counted under
        ``reasoning_truncated``. The arm's effort is the run config's
        ``reasoning_effort`` (``thinking_sampling_kwargs``), the headline
        arm's: the controlled comparison holds the model AND its reasoning
        rung fixed.

        ``array_key`` is for a prompt that asks for a bare JSON array: that
        call carries no answer-shape sentence, and an array answer is read
        as ``{array_key: array}``.
        """
        from worlds.llm.http import chat_completions_raw
        from worlds.llm.sampling import thinking_sampling_kwargs

        base_url = endpoint_base_url()
        api_key = os.environ.get("LLM_API_KEY", "EMPTY")
        model = os.environ.get("LLM_MODEL") or self.cfg.llm_model
        site = f"{self.policy}:{schema_name}"
        required = list(schema.get("required") or [])

        def call(msgs, *, dial, cap, response_format=None):
            kw = thinking_sampling_kwargs(
                temperature=TEMPERATURE.get(self.policy, 1.0), reasoning_effort=dial,
            )
            resp = chat_completions_raw(
                base_url, api_key, timeout=timeout, model=model, messages=msgs,
                max_tokens=cap, response_format=response_format, transport_kind="reasoner", **kw,
            )
            choice = resp.choices[0]
            self.llm_calls += 1
            self.reasoning_tokens += int(resp.usage.reasoning_tokens or 0)
            return (choice.message.content or ""), choice.finish_reason, resp.usage

        strict = {"type": "json_schema", "json_schema": {"name": schema_name, "schema": schema, "strict": True}}
        t0 = time.perf_counter()
        last: Exception | None = None
        try:
            for _ in range(max(1, attempts)):
                try:
                    text, finish, usage = call(
                        messages if array_key else _with_answer_shape(messages, schema),
                        dial=None, cap=max_tokens or FREE_CALL_MAX_TOKENS,
                    )
                    parsed = _extract_json(text, required, array_key=array_key)
                    if parsed is not None:
                        self.calls.append({"site": site, "mode": "free", "finish": finish,
                                           "reasoning_tokens": usage.reasoning_tokens, "completion_tokens": usage.completion_tokens})
                        return parsed
                    if text.strip():
                        # The answer exists but is not the schema's JSON: reshape it.
                        shaped, finish2, usage2 = call(
                            [{"role": "user", "content": EXTRACTION_PROMPT.format(answer=text[-12000:])}],
                            dial="none", cap=EXTRACTION_MAX_TOKENS, response_format=strict,
                        )
                        parsed = _extract_json(shaped, required)
                        if parsed is not None:
                            self.extraction_calls += 1
                            self.calls.append({"site": site, "mode": "free+extract", "finish": finish,
                                               "reasoning_tokens": usage.reasoning_tokens,
                                               "completion_tokens": usage.completion_tokens + usage2.completion_tokens})
                            return parsed
                        raise ValueError(f"{site}: the extraction call returned no schema JSON")
                    # No answer at all: the reasoning span ate the cap.
                    self.reasoning_truncated += 1
                    shaped, finish3, usage3 = call(messages, dial=None, cap=EXTRACTION_MAX_TOKENS, response_format=strict)
                    parsed = _extract_json(shaped, required)
                    if parsed is not None:
                        self.calls.append({"site": site, "mode": "truncated+constrained", "finish": finish,
                                           "reasoning_tokens": usage.reasoning_tokens,
                                           "completion_tokens": usage.completion_tokens + usage3.completion_tokens})
                        return parsed
                    raise ValueError(f"{site}: no schema JSON after a truncated reasoning span")
                except ValueError as exc:
                    last = exc
            raise RuntimeError(f"{site}: no JSON after {attempts} attempts") from last
        finally:
            self.phase_s["examine"] += time.perf_counter() - t0

    # -- the record ---------------------------------------------------------

    def record(self, name: str, payload: Any) -> Path:
        """Land one JSON artefact under ``<workdir>/<policy>/``."""
        p = self.log_dir / f"{name}.json"
        p.write_text(json.dumps(payload, indent=1, default=_jsonable))
        return p

    def save_image(self, name: str, rgb: np.ndarray | bytes) -> Path:
        p = self.log_dir / (f"{name}.jpg" if isinstance(rgb, bytes) else f"{name}.png")
        if isinstance(rgb, bytes):
            p.write_bytes(rgb)
        else:
            Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(p)
        return p


# A point feature (a bus stop, a shop node) is given a 10 m disc so "beside
# the Halifax" has a boundary.
_POINT_RADIUS_M = 10.0

# A street's half-width when its OSM row states none: the paved surface by
# highway class, kerb to kerb with parking, since CityRefer's road landmarks
# (the polygons both papers read) are the paved surface from the point cloud
# and a car "on Willmore Road" lies inside them. A ``width`` tag wins, then
# ``lanes`` at 3.25 m each.
_ROAD_HALF_WIDTH_BY_CLASS_M = {
    "motorway": 8.0, "trunk": 7.0, "primary": 6.5, "secondary": 6.0, "tertiary": 5.5,
    "residential": 5.0, "unclassified": 5.0, "living_street": 5.0, "service": 3.5,
    "footway": 2.0, "path": 2.0, "cycleway": 2.0, "pedestrian": 3.0, "steps": 1.5, "track": 2.5,
}
_ROAD_HALF_WIDTH_DEFAULT_M = 4.5


def _road_half_width_m(row: dict) -> float:
    w = str(row.get("width") or "").strip().lower().replace("m", "").strip()
    try:
        if w:
            return max(1.0, float(w) / 2.0)
    except ValueError:
        pass
    by_class = _ROAD_HALF_WIDTH_BY_CLASS_M.get(str(row.get("highway") or "").split("_link")[0], _ROAD_HALF_WIDTH_DEFAULT_M)
    try:
        lanes = int(str(row.get("lanes") or "").strip())
        return max(by_class, lanes * 3.25 / 2.0)
    except ValueError:
        return by_class


def _row_area(row: dict):
    """The row's footprint as a shapely polygon, or ``None``."""
    from shapely.geometry import LineString, Point, Polygon

    pts = [(float(p[0]), float(p[1])) for p in (row.get("world_contour") or []) if len(p) >= 2]
    if not pts:
        return None
    is_line = bool(row.get("highway")) or row.get("category") == "roads"
    try:
        if len(pts) == 1:
            geom = Point(pts[0]).buffer(_POINT_RADIUS_M)
        elif len(pts) == 2 or is_line:
            geom = LineString(pts).buffer(_road_half_width_m(row) if is_line else _POINT_RADIUS_M)
        else:
            geom = Polygon(pts).buffer(0)
            if geom.is_empty:
                geom = LineString(pts).buffer(_road_half_width_m(row))
    except (ValueError, TypeError):
        return None
    return None if geom.is_empty else geom


def _landmarks_from_rows(rows: list[dict]) -> list[Landmark]:
    from shapely.geometry import MultiPolygon
    from shapely.ops import unary_union

    by_name: dict[str, list[tuple[dict, object]]] = {}
    for r in rows:
        name = str(r.get("name") or "").strip()
        if not name:
            continue
        geom = _row_area(r)
        if geom is None:
            continue
        by_name.setdefault(name, []).append((r, geom))
    out: list[Landmark] = []
    for name, parts in by_name.items():
        union = unary_union([g for _r, g in parts])
        if isinstance(union, MultiPolygon):
            union = max(union.geoms, key=lambda g: g.area)
        if union.is_empty or not hasattr(union, "exterior"):
            continue
        ring = [(float(x), float(y)) for x, y in union.exterior.coords]
        # The tags of the largest contributing row: category, highway, ...
        row = max(parts, key=lambda rg: rg[1].area)[0]
        tags = {k: v for k, v in row.items() if k not in ("cells", "world_contour")}
        out.append(Landmark(name=name, contour=ring, centroid=(float(union.centroid.x), float(union.centroid.y)), tags=tags))
    out.sort(key=lambda lm: lm.name)
    return out


#: The free call's output cap: the headline arm's output reserve, so a
#: baseline's reasoning span is bounded the way WORLDS's is.
FREE_CALL_MAX_TOKENS = OUTPUT_RESERVE_CAP
#: The reshaping call only restates an answer; it never reasons.
EXTRACTION_MAX_TOKENS = 4096

EXTRACTION_PROMPT = (
    "Restate the answer below as one JSON object matching the schema you are "
    "given. Keep every value the answer states; invent nothing; where the "
    "answer names no value for a key, use null where the schema allows it, "
    "else an empty string, an empty list, 0 or false.\n\nAnswer:\n{answer}"
)


def _with_answer_shape(messages: list[dict], schema: dict) -> list[dict]:
    """The messages plus, on the last user turn, the JSON shape to answer in."""
    keys = ", ".join(schema.get("required") or [])
    shape = (
        f"\n\nAfter your reasoning, answer with ONE JSON object and nothing after it, "
        f"with exactly these keys: {keys}. Schema: {json.dumps(schema, separators=(',', ':'))}"
    )
    out = [dict(m) for m in messages]
    for m in reversed(out):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            m["content"] = c + shape
        elif isinstance(c, list):
            m["content"] = list(c) + [{"type": "text", "text": shape}]
        break
    return out


def _extract_json(text: str, required=(), *, array_key: str | None = None) -> dict | None:
    """The answer in ``text``: the last top-level JSON object that carries
    every ``required`` key, so a format template echoed ahead of the answer
    never wins. Prose and fences around it are ignored. The text is read as
    written, then after upstream GeoNav's two cleanups (``//`` comments and
    trailing commas, as ``extract_json_from_msg`` and
    ``LLMController.understand`` strip them). With ``array_key``, a JSON
    array of objects is an answer too, read as ``{array_key: array}``."""
    if not text:
        return None
    for cand in (text, _without_comments_and_trailing_commas(text)):
        found = [v for v in _top_level_json(cand, array_key) if all(k in v for k in required)]
        if found:
            return found[-1]
    return None


def _without_comments_and_trailing_commas(text: str) -> str:
    text = re.sub(r"(?<=[\s,\[{])//[^\n]*", "", text)
    return re.sub(r",(\s*[}\]])", r"\1", text)


def _top_level_json(text: str, array_key: str | None):
    """Each JSON object in ``text`` that is not inside another, in order
    (and each array of objects, as ``{array_key: array}``)."""
    opens = re.compile(r"[{\[]" if array_key else r"\{")
    dec = json.JSONDecoder()
    start = 0
    while (hit := opens.search(text, start)) is not None:
        k = hit.start()
        try:
            obj, end = dec.raw_decode(text, k)
        except json.JSONDecodeError:
            start = k + 1
            continue
        start = end
        if isinstance(obj, dict):
            yield obj
        elif array_key and isinstance(obj, list) and all(isinstance(o, dict) for o in obj):
            yield {array_key: obj}


# Words a landmark name shares with every other landmark of its kind. A match
# is made on what is left, so "Helmore building" reaches Helmore Building and
# never Mumford Building.
_GENERIC_NAME_TOKENS = frozenset(
    "the a an of and at on in building buildings centre center centres street streets st "
    "road roads rd lane lanes ln avenue ave drive dr way park parks house houses hall halls "
    "court courts close place places square squares hotel school college church station "
    "depot car lot parking garden gardens grove terrace small large big new old".split()
)


def _distinctive(name: str) -> tuple[list[str], bool]:
    """The name's non-generic tokens, and whether any were left. A name that
    is all generic ("Hall") falls back to its tokens and is flagged, so it is
    matched only on the whole name."""
    tokens = re.findall(r"[a-z0-9']+", str(name).lower())
    kept = [t for t in tokens if t not in _GENERIC_NAME_TOKENS]
    return (kept, True) if kept else (tokens, False)


def match_landmarks(names: list[str], landmarks: list[Landmark], *, floor: float = 0.6) -> list[Landmark]:
    """The instruction's named places, each to the OSM landmark it names.

    Both papers took their landmark strings from a curated file and matched
    on the full name; here the strings come from an extraction call, so the
    match is on the distinctive tokens (``difflib`` ratio, a shared
    distinctive token counting as 0.8) with a floor below which a place is
    honestly unmatched.
    """
    out: list[Landmark] = []
    seen: set[str] = set()
    for q in names:
        qd, _ = _distinctive(q)
        if not qd:
            continue
        # Ranked by the distinctive-token ratio, ties broken on the whole
        # name: "Grafton Street" scores 1.0 against both Grafton Centre and
        # Grafton Street on the distinctive token, and only the whole name
        # says which one was named.
        best, best_key = None, (0.0, 0.0)
        for lm in landmarks:
            ld, ld_distinct = _distinctive(lm.name)
            full = difflib.SequenceMatcher(None, str(q).lower(), lm.name.lower()).ratio()
            if not ld_distinct:
                # An all-generic landmark name is matched on the whole name only.
                r = full if full >= 0.9 else 0.0
            else:
                r = difflib.SequenceMatcher(None, " ".join(qd), " ".join(ld)).ratio()
                if {t for t in qd if len(t) >= 3} & {t for t in ld if len(t) >= 3}:
                    r = max(r, 0.8)
            if (r, full) > best_key:
                best, best_key = lm, (r, full)
        if best is not None and best_key[0] >= floor and best.name not in seen:
            out.append(best)
            seen.add(best.name)
    return out


def landmark_distance(lm: Landmark, xy: tuple[float, float]) -> float:
    """Metres from ``xy`` to the landmark's area, 0 inside it. A street's
    centroid can sit hundreds of metres from every point of the street, so
    distance to the area is the only reading that means "at the landmark"."""
    from shapely.geometry import Point, Polygon

    try:
        poly = Polygon(lm.contour).buffer(0)
        if not poly.is_empty:
            return float(poly.distance(Point(float(xy[0]), float(xy[1]))))
    except (ValueError, TypeError):
        pass
    return math.hypot(lm.centroid[0] - xy[0], lm.centroid[1] - xy[1])


def endpoint_base_url() -> str:
    """The reasoner endpoint, as discovery normalised it: the installed
    spec's ``base_url`` (the ``/v1`` root every engine call posts under).

    One source of truth. The runner discovers the serve once in its entry
    process and installs that spec in every worker it spawns (``cli._winit``),
    so the seam reads the URL discovery validated, never the raw
    ``SEARCH_REASONER_URL``. With no spec installed this raises, as every
    reader of the spec does, instead of posting to a guess.
    """
    from worlds.llm.endpoint_spec import spec

    return spec().base_url


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "__dict__"):
        return {k: v for k, v in vars(o).items() if not k.startswith("_")}
    return str(o)


def run_baseline_episode(
    *,
    cfg,
    episode,
    assets,
    graph,
    start_alt_m: float,
    ground_z_m: float,
) -> dict:
    """Fly one episode with ``cfg.policy`` and return the harness's row."""
    workdir = Path(os.environ.get("SEARCH_COMPILE_WORKDIR") or ".")
    start_xy = (float(episode.start_xy[0]), float(episode.start_xy[1]))
    # Upstream's start heading: the replay turns from it to the first stop.
    start_heading = float(episode.start_heading_deg)
    state = EpisodeState(pose_xy=start_xy, altitude_m=float(start_alt_m), graph=graph)
    state.record_visit()

    harness = BaselineHarness(
        cfg=cfg,
        episode=episode,
        assets=assets,
        start_alt_m=start_alt_m,
        ground_z_m=ground_z_m,
        workdir=workdir,
        policy=cfg.policy,
    )
    policy = importlib.import_module(f"baselines.{cfg.policy}.policy")
    t0 = time.monotonic()
    result: BaselineResult = policy.run_episode(harness)
    compile_s = time.monotonic() - t0

    stops = [((float(xy[0]), float(xy[1])), float(alt)) for xy, alt in result.stops]
    commit_xy = result.commit_xy
    if commit_xy is None:
        commit_xy = stops[-1][0] if stops else start_xy
    commit_xy = (float(commit_xy[0]), float(commit_xy[1]))

    # What the replay and the epilogue read off the belief snapshot.
    state.belief_snapshot = SimpleNamespace(
        confirmed_target_xy=commit_xy,
        committed_descent_xy=None,
        lock_step=result.lock_step,
        terminate_step=None,
        locked_detection_id=result.commit_label,
    )
    feature_tour = SimpleNamespace(
        viewpoints=[
            TourViewpoint(fid=f"{cfg.policy}_stop_{i}", xy=xy, altitude_m=alt)
            for i, (xy, alt) in enumerate(stops)
        ]
    )
    steps_taken = synthesize_compliant_trajectory(
        cfg=cfg,
        state=state,
        episode=episode,
        feature_tour=feature_tour,
        start_pose_xyh=(start_xy[0], start_xy[1], start_heading),
        start_alt=float(start_alt_m),
    )

    # The commit, in the shape record.read_commit reads: the tier rides as
    # ``fallback`` so commit_path names the mechanism.
    write_commit_decision(
        commit_decision_path(workdir),
        {
            "policy": cfg.policy,
            "decision": stamp_commit_path({
                "terminal": COMMIT_TERMINAL,
                "target_fid": result.commit_label,
                "world_xy_resolved": [commit_xy[0], commit_xy[1]],
                "fallback": result.commit_tier,
            }),
            "stops": [[xy[0], xy[1], alt] for xy, alt in stops],
            "policy_actions_priced": harness.budget.used,
            "llm_calls": harness.llm_calls,
        },
    )

    rec = finish_episode(
        cfg=cfg,
        episode=episode,
        state=state,
        steps_taken=steps_taken,
        phase_s=dict(harness.phase_s),
        compile_s=compile_s,
    )
    metrics = rec["metrics"]
    metrics[f"{cfg.policy}_actions_priced"] = harness.budget.used
    metrics[f"{cfg.policy}_llm_calls"] = harness.llm_calls
    metrics[f"{cfg.policy}_reasoning_tokens"] = harness.reasoning_tokens
    metrics[f"{cfg.policy}_extraction_calls"] = harness.extraction_calls
    metrics[f"{cfg.policy}_reasoning_truncated"] = harness.reasoning_truncated
    harness.record("calls", harness.calls)
    metrics[f"{cfg.policy}_stops"] = len(stops)
    for k, v in (result.extra_metrics or {}).items():
        metrics[f"{cfg.policy}_{k}"] = v
    return rec


__all__ = [
    "endpoint_base_url",
    "landmark_distance",
    "match_landmarks",
    "TEMPERATURE",
    "BaselineHarness",
    "BaselineResult",
    "Budget",
    "Landmark",
    "run_baseline_episode",
]
