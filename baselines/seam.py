"""The seam a baseline fills, and everything both baselines share.

``run_baseline_episode`` is what ``worlds.bench.run_citynav._run_episode``
hands the loaded episode to when the config names a policy other than
``worlds``. It builds the harness a policy computes against, calls the
policy, replays the visited stops and the commit through the same
six-action synthesis the headline arm flies, stamps the commit for the row
readers, and scores through the same epilogue.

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

from worlds.bench.action_snap import Pose, snap_to_actions
from worlds.bench.episode import EpisodeState
from worlds.bench.feature_tour import TourViewpoint
from worlds.bench.paths import CITYNAV_NATIVE_RGBD_DIR
from worlds.llm.vlm import build_vision_user_content
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.perception.geolocate import TileFrame
from worlds.perception.observation import Observation, crop_observation
from worlds.search.commit_decision import commit_decision_path, stamp_commit_path, write_commit_decision

#: The request-side thinking dial each policy sends on every call. ``None``
#: sends nothing, so the call rides the server default the headline arm flew:
#: the controlled comparison holds the model AND its reasoning rung fixed.
#: ``geonav_released`` is GeoNav as shipped, whose DashScope client disabled
#: thinking; it is the arm that says how much of the gap a reasoning backbone
#: closes for that method.
REASONING_EFFORT: dict[str, str | None] = {"geonav": None, "geonav_released": "none", "visa": None}

#: Each paper's sampling temperature. GeoNav's code sends none, so it rode its
#: server's default, 1.0 here; ViSA states 0.6.
TEMPERATURE: dict[str, float] = {"geonav": 1.0, "geonav_released": 1.0, "visa": 0.6}

#: The prompt file the manifest hashes for a policy. Two arms of one method
#: share one file, so a prompt edit moves both arms' hashes.
PROMPT_SOURCES: dict[str, str] = {
    "geonav": "baselines/geonav/prompts.py",
    "geonav_released": "baselines/geonav/prompts.py",
    "visa": "baselines/visa/prompts.py",
}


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
    from the same start with the same snap, so the two agree up to the
    replay's commit-leg reserve.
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
        ground_z_m: float | None,
        workdir: Path,
        policy: str,
    ) -> None:
        self.cfg = cfg
        self.episode = episode
        self.assets = assets
        self.start_alt_m = float(start_alt_m)
        self.ground_z_m = float(ground_z_m if ground_z_m is not None else 0.0)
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
        self.budget = Budget(
            cfg.max_steps,
            Pose(float(episode.start_xy[0]), float(episode.start_xy[1]), self.start_alt_m, 0.0),
        )
        # The same per-stop wall accounting the headline arm lands, so the
        # ``cost:`` line of run_report reads a baseline the same way.
        self.phase_s: dict[str, float] = {
            "render": 0.0, "segment": 0.0, "project": 0.0, "fold": 0.0, "examine": 0.0,
        }
        self.llm_calls = 0
        self.reasoning_tokens = 0
        self.extraction_calls = 0
        self.reasoning_truncated = 0
        self.calls: list[dict] = []
        self._concepts = ReasonerUnionConceptProvider()
        self._sam = None
        if cfg.perception == "sam":
            from worlds.perception.sam.detect_client import SamDetectClient, set_color_palette

            sam_kwargs = dict(cfg.sam)
            set_color_palette(sam_kwargs.pop("color_palette", None))
            self._sam = SamDetectClient(concept_provider=self._concepts, **sam_kwargs)
        self._landmarks: list[Landmark] | None = None

    # -- the sensor ---------------------------------------------------------

    def observe(self, pose_xy: tuple[float, float], altitude_m: float | None = None) -> Observation:
        """The headline arm's frame at this pose: upstream's view square,
        the 0.1 m/px ortho resampled to ``rgb_upscale_px``, north-up."""
        t0 = time.perf_counter()
        obs = crop_observation(
            self.assets.raster,
            (float(pose_xy[0]), float(pose_xy[1])),
            self.cfg.fov_m,
            altitude_m=float(altitude_m if altitude_m is not None else self.start_alt_m),
            yaw_deg=0.0,
            rgbd_dir=CITYNAV_NATIVE_RGBD_DIR,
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
        if self._sam is None or not concepts:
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
    ) -> dict:
        """One JSON answer at the policy's temperature and thinking dial.

        Two calls at most. The first carries no output grammar: on this serve
        a grammar applies from the first token and the reasoning span never
        opens (measured on a recorded GeoNav action call: 49 completion tokens
        and no reasoning under ``json_schema`` strict, 8,192 tokens of
        reasoning without it), so a constrained call would run every baseline
        without thinking whatever the dial says. The model reasons, then
        answers, and the answer is parsed as JSON against the schema's
        required keys. An answer that is not that JSON goes through a second,
        grammar-constrained call with the dial off that only reshapes it. A
        first call whose cap the reasoning exhausted (no answer) falls back
        to the constrained call at the policy's dial and is counted under
        ``reasoning_truncated``.
        """
        from worlds.llm.http import _chat_completions_raw
        from worlds.llm.sampling import thinking_sampling_kwargs

        effort = REASONING_EFFORT.get(self.policy)
        base_url = endpoint_base_url()
        api_key = os.environ.get("LLM_API_KEY", "EMPTY")
        model = os.environ.get("LLM_MODEL") or self.cfg.llm_model
        site = f"{self.policy}:{schema_name}"
        required = list(schema.get("required") or [])

        def call(msgs, *, dial, cap, response_format=None):
            kw = thinking_sampling_kwargs(temperature=TEMPERATURE.get(self.policy, 1.0))
            if dial:
                kw["extra_body"]["chat_template_kwargs"]["reasoning_effort"] = dial
            resp = _chat_completions_raw(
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
                        _with_answer_shape(messages, schema), dial=effort, cap=max_tokens or FREE_CALL_MAX_TOKENS,
                    )
                    parsed = _extract_json(text)
                    if isinstance(parsed, dict) and all(k in parsed for k in required):
                        self.calls.append({"site": site, "mode": "free", "finish": finish,
                                           "reasoning_tokens": usage.reasoning_tokens, "completion_tokens": usage.completion_tokens})
                        return parsed
                    if text.strip():
                        # The answer exists but is not the schema's JSON: reshape it.
                        shaped, finish2, usage2 = call(
                            [{"role": "user", "content": EXTRACTION_PROMPT.format(answer=text[:12000])}],
                            dial="none", cap=EXTRACTION_MAX_TOKENS, response_format=strict,
                        )
                        parsed = _extract_json(shaped)
                        if isinstance(parsed, dict) and all(k in parsed for k in required):
                            self.extraction_calls += 1
                            self.calls.append({"site": site, "mode": "free+extract", "finish": finish,
                                               "reasoning_tokens": usage.reasoning_tokens,
                                               "completion_tokens": usage.completion_tokens + usage2.completion_tokens})
                            return parsed
                        raise ValueError(f"{site}: the extraction call returned no schema JSON")
                    # No answer at all: the reasoning span ate the cap.
                    self.reasoning_truncated += 1
                    shaped, finish3, usage3 = call(messages, dial=effort, cap=EXTRACTION_MAX_TOKENS, response_format=strict)
                    parsed = _extract_json(shaped)
                    if isinstance(parsed, dict) and all(k in parsed for k in required):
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


#: The diagnostic start-altitude override, metres above the block's ground.
START_AGL_ENV = "BASELINE_START_AGL_M"

#: The free call's output cap: the headline arm's output reserve, so a
#: baseline's reasoning span is bounded the way WORLDS's is.
FREE_CALL_MAX_TOKENS = 40000
#: The reshaping call only restates an answer; it never reasons.
EXTRACTION_MAX_TOKENS = 4096

EXTRACTION_PROMPT = (
    "Restate the answer below as one JSON object matching the schema you are "
    "given. Keep every value the answer states; invent nothing; where the "
    "answer names no value for a key, use an empty string, an empty list, 0 "
    "or false.\n\nAnswer:\n{answer}"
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


def _extract_json(text: str) -> dict | None:
    """The first JSON object in ``text``: a fenced block, else the first
    ``{`` that decodes. Prose before or after it is ignored."""
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [m.group(1)] if m else []
    candidates.append(text)
    dec = json.JSONDecoder()
    for cand in candidates:
        start = 0
        for _ in range(64):
            k = cand.find("{", start)
            if k < 0:
                break
            try:
                obj, _end = dec.raw_decode(cand[k:])
            except json.JSONDecodeError:
                start = k + 1
                continue
            if isinstance(obj, dict):
                return obj
            start = k + 1
    return None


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
    """The reasoner endpoint, the way the engine's own workers find it.

    The bench discovers the serve once in its entry process and exports the
    wire facts (``LLM_BASE_URL``, ``LLM_MODEL``) before the worker pool
    spawns; a spawned worker carries that environment and no installed spec,
    so asking the spec there raises. Env first, the spec where one is
    installed, and the site default last.
    """
    from worlds.llm.endpoint_spec import spec, spec_installed

    url = os.environ.get("LLM_BASE_URL") or os.environ.get("SEARCH_REASONER_URL")
    if url:
        return url
    if spec_installed():
        return spec().base_url
    return "http://127.0.0.1:8001/v1"


def _centroid(pts: list[tuple[float, float]]) -> tuple[float, float]:
    try:
        from shapely.geometry import Polygon

        c = Polygon(pts).centroid
        if not c.is_empty:
            return (float(c.x), float(c.y))
    except Exception:  # noqa: BLE001 -- a degenerate ring falls back to the mean
        pass
    return (float(sum(p[0] for p in pts) / len(pts)), float(sum(p[1] for p in pts) / len(pts)))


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
    ground_z_m: float | None,
) -> dict:
    """Fly one episode with ``cfg.policy`` and return the harness's row."""
    from worlds.bench.run_citynav import (
        _finish_episode,
        _synthesize_compliant_trajectory,
    )

    workdir = Path(os.environ.get("SEARCH_COMPILE_WORKDIR") or ".")
    start_xy = (float(episode.start_xy[0]), float(episode.start_xy[1]))
    # A diagnostic knob, never a headline: BASELINE_START_AGL_M starts the
    # episode that many metres above the block's ground instead of in the
    # protocol's absolute band, the regime GeoNav's own harness flew (its
    # 50 m is above ground). The manifest stamps it as an arm flag.
    agl = os.environ.get(START_AGL_ENV)
    if agl:
        start_alt_m = min(float(cfg.altitude_cap_m), float(ground_z_m or 0.0) + float(agl))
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
            TourViewpoint(fid=f"{cfg.policy}_stop_{i}", xy=xy, prob=0.0, altitude_m=alt)
            for i, (xy, alt) in enumerate(stops)
        ]
    )
    steps_taken = _synthesize_compliant_trajectory(
        cfg=cfg,
        state=state,
        episode=episode,
        feature_tour=feature_tour,
        start_pose_xyh=(start_xy[0], start_xy[1], 0.0),
        start_alt=float(start_alt_m),
    )
    if not state.visited_xy:
        state.record_visit()

    # The commit, in the shape record.read_commit reads: the tier rides as
    # ``fallback`` so commit_path names the mechanism.
    write_commit_decision(
        commit_decision_path(workdir),
        {
            "policy": cfg.policy,
            "decision": stamp_commit_path({
                "target_fid": result.commit_label,
                "world_xy_resolved": [commit_xy[0], commit_xy[1]],
                "fallback": result.commit_tier,
            }),
            "stops": [[xy[0], xy[1], alt] for xy, alt in stops],
            "policy_actions_priced": harness.budget.used,
            "llm_calls": harness.llm_calls,
        },
    )

    rec = _finish_episode(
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
    "PROMPT_SOURCES",
    "endpoint_base_url",
    "landmark_distance",
    "match_landmarks",
    "REASONING_EFFORT",
    "TEMPERATURE",
    "BaselineHarness",
    "BaselineResult",
    "Budget",
    "Landmark",
    "run_baseline_episode",
]
