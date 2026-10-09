"""Small run roots in the shape the runner writes, for the reader tests.

A run root is ``run_manifest.json``, ``episodes.jsonl`` (one row per attempt,
``workdir`` relative to the root), and one directory per attempt holding the
artefacts the readers open: ``run/compliant_trajectory.json``,
``compile/turn_<n>/tour.json``, ``flight/judge/extension_<n>.json``. Every
helper writes exactly one of those, so a test states the statistic's inputs
and nothing else.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path


from benchmarks.citynav.run_manifest import MANIFEST_NAME, SCHEMA

CONTROL_CONFIG = {
    "max_steps": 200,
    "success_radius_m": 20.0,
    "examiner_enabled": True,
    "ensemble": {"launch_l": 5, "keep_m": 3},
}

_BASE_MANIFEST = {
    "schema": SCHEMA,
    "git_commit": "c0ffee" * 6 + "c0ff",
    "git_dirty": False,
    "config_sha256": "a" * 64,
    "split": "test_unseen",
    "selection": {
        "sample_seed": 1234,
        "sample_offset": 2656,
        "limit": 1000,
        "episodes_n": 1000,
        "selection_sha": "5e1ec7ed0000",
    },
    "endpoints": {"model_id": "inkling-small",
                  "tokenizer": "thinkingmachines/Inkling-Small-NVFP4",
                  "tokenizer_sha256": "7" * 64},
    "perception": {"tile_bake": "citynav_2m_osmv3_v1", "bake_sha256": "b" * 64},
    "inputs": {"split_sha256": "5" * 64},
    "prompts": {"prompt_sha256": "d" * 64},
    "method": {"policy": "worlds", "reasoning_effort": "0.99"},
    "search_env_flags": {"SEARCH_LAUNCH_L": "5", "SEARCH_KEEP_M": "3"},
}


def manifest(config: dict | None = None, **overrides) -> dict:
    """The control's manifest, with ``config`` inlined and top-level sections
    replaced or merged by ``overrides`` (a dict value merges into its section)."""
    m = copy.deepcopy(_BASE_MANIFEST)
    m["config_resolved"] = copy.deepcopy(config if config is not None else CONTROL_CONFIG)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(m.get(key), dict):
            m[key].update(value)
        else:
            m[key] = value
    return m


def write_manifest(root: Path, m: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST_NAME).write_text(json.dumps(m))


def finish_run(root: Path, m: dict | None = None) -> Path:
    """Write the manifest of a run whose selection is exactly the episodes its
    ledger names: ``m`` (the control's by default) with ``selection.episode_ids``
    those episodes, in ledger order, and ``episodes_n`` their count, as the
    runner's manifest records a selection. Call it once the root's attempts
    are written."""
    ids: list[str] = []
    ledger = root / "episodes.jsonl"
    if ledger.is_file():
        ids = list(dict.fromkeys(json.loads(line)["episode_id"]
                                 for line in ledger.read_text().splitlines() if line))
    m = copy.deepcopy(m if m is not None else manifest())
    m.setdefault("selection", {}).update(episodes_n=len(ids), episode_ids=ids)
    write_manifest(root, m)
    return root


#: The ``llm_usage`` the runner lands for an episode that sent no request.
NO_USAGE = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cancelled": 0, "timed_out": 0}


def workdir_of(root: Path, eid: str, stamp: str = "20260101_000000") -> Path:
    """The attempt directory ``record.mint_workdir`` would name."""
    return root / f"citynav_{stamp}_{eid.replace(':', '_').replace('#', '_')}"


def episode(
    root: Path,
    eid: str,
    *,
    sr: int,
    osr: int | None = None,
    spl: float | None = None,
    commit_path: str = "judge",
    commit_fid: str | None = "buildings_3",
    sr_pred: int | None = None,
    steps: int = 40,
    usage: dict | None = None,
    wall_s: float | None = 600.0,
    status: str = "ok",
    stamp: str = "20260101_000000",
    target_xy: tuple[float, float] = (0.0, 100.0),
    final_xy: tuple[float, float] | None = None,
    map_name: str = "birmingham_block_0",
    row: dict | None = None,
    metrics: dict | None = None,
) -> Path:
    """Append one attempt's ledger row and return its workdir (created).

    ``usage`` is the row's ``llm_usage`` (the runner's zero record when
    omitted); ``row`` overrides any top-level key, so ``row={"llm_usage":
    None}`` writes a row this runner never lands."""
    workdir = workdir_of(root, eid, stamp)
    workdir.mkdir(parents=True, exist_ok=True)
    m = {
        "SR": sr,
        "OSR": sr if osr is None else osr,
        "NE": 5.0 if sr else 80.0,
        "spl_pos": (0.8 if sr else 0.0) if spl is None else spl,
        "sr_pred": sr if sr_pred is None else sr_pred,
        "steps_taken": steps,
    }
    if wall_s is not None:
        m["wall_s"] = wall_s
    m.update(metrics or {})
    final = final_xy if final_xy is not None else (
        (target_xy[0], target_xy[1] - 5.0) if sr else (target_xy[0], target_xy[1] - 80.0)
    )
    r = {
        "episode_id": eid,
        "map_name": map_name,
        "target_xy": list(target_xy),
        "final_pos_xy": list(final),
        "visited_xy": [[0.0, 0.0], list(final)] if steps else [[0.0, 0.0]],
        "metrics": m,
        "status": status,
        "workdir": workdir.name,
        "commit_fid": commit_fid,
        "commit_path": commit_path,
    }
    r["llm_usage"] = {**NO_USAGE, **(usage or {})}
    r.update(row or {})
    with (root / "episodes.jsonl").open("a") as fh:
        fh.write(json.dumps(r) + "\n")
    return workdir


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def flown_episode(
    root: Path,
    eid: str,
    cfg,
    *,
    stops: list[tuple[float, float]],
    commit: tuple[float, float] | None,
    target: tuple[float, float],
    stop_alts: list[float] | None = None,
    start: tuple[float, float] = (0.0, 0.0),
    alt: float = 50.0,
    pred: tuple[float, float] | None = None,
    **row_kw,
) -> Path:
    """An episode flown by the shipped replay from a recorded tour and commit.

    The replay itself writes ``run/compliant_trajectory.json`` into the
    attempt directory, as it does in a run; the row's SR, OSR, steps and final
    pose are the replay's. ``pred`` is the committed target the row records
    (defaults to ``commit``); a commit made after motion ended has
    ``commit=None`` and a ``pred``."""
    import math
    import os
    from types import SimpleNamespace

    from benchmarks.citynav.run.episode_setup import EpisodeState
    from benchmarks.citynav.run.replay import synthesize_compliant_trajectory

    workdir = workdir_of(root, eid, row_kw.get("stamp", "20260101_000000"))
    alts = stop_alts or [alt] * len(stops)
    state = EpisodeState(pose_xy=(0.0, 0.0), altitude_m=0.0, graph=None)
    state.belief_snapshot = SimpleNamespace(confirmed_target_xy=commit)
    prior = os.environ.get("SEARCH_COMPILE_WORKDIR")
    os.environ["SEARCH_COMPILE_WORKDIR"] = str(workdir)
    try:
        steps = synthesize_compliant_trajectory(
            cfg=cfg,
            state=state,
            episode=SimpleNamespace(episode_id=eid),
            feature_tour=SimpleNamespace(viewpoints=[
                SimpleNamespace(xy=xy, altitude_m=a, fid=f"buildings_{i}")
                for i, (xy, a) in enumerate(zip(stops, alts))
            ]),
            start_pose_xyh=(start[0], start[1], 0.0),
            start_alt=alt,
        )
    finally:
        if prior is None:
            os.environ.pop("SEARCH_COMPILE_WORKDIR", None)
        else:
            os.environ["SEARCH_COMPILE_WORKDIR"] = prior
    pose = (float(state.pose_xy[0]), float(state.pose_xy[1]))
    track = [start, *state.visited_xy]
    sr = int(math.dist(pose, target) <= 20.0)
    osr = int(min(math.dist(p, target) for p in track) <= 20.0)
    committed = pred if pred is not None else commit
    sr_pred = int(committed is not None and math.dist(committed, target) <= 20.0)
    episode(root, eid, sr=sr, osr=osr, sr_pred=sr_pred, steps=steps, target_xy=target,
            final_xy=pose, **row_kw)
    write_json(workdir / "compile" / "turn_0000" / "tour.json",
               {"start_xy": list(start), "altitude_m": alt})
    return workdir


def llm_call(workdir: Path, kind: str, *, schema: str | None = None, tools: tuple[str, ...] = (),
             usage: dict | None = None, start: float = 0.0, seconds: float = 1.0) -> None:
    """One model call into ``flight/llm/transcript.jsonl`` through the
    transport's own writers (``worlds.llm.http``): the request at ``start``,
    and, unless ``usage`` is ``None`` (a call that never answered), the
    answer ``seconds`` later carrying ``usage``."""
    import uuid
    from unittest import mock

    from worlds.llm import http

    body: dict = {"model": "m", "messages": [{"role": "user", "content": kind}]}
    if schema:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": schema, "schema": {}, "strict": True}}
    if tools:
        body["tools"] = [{"type": "function", "function": {"name": t}} for t in tools]
    directory = workdir / "flight" / "llm"
    rid = uuid.uuid4().hex
    with mock.patch.object(http.time, "time", return_value=start):
        http._flight_request_record(directory, rid, body,
                                    {"transport_kind": kind, "transport_subagent_id": 0})
    if usage is not None:
        with mock.patch.object(http.time, "time", return_value=start + seconds):
            http._flight_response_record(directory, rid, {"choices": [], "usage": usage})


def finalized(workdir: Path, rid: int, ranking: list[str], *, dropped: bool = False,
              turn: int = 0) -> Path:
    """One Reasoner's ``compile/turn_<n>/finalized/r<rid>.json``: its target
    binding ranks ``ranking``, best first; ``dropped`` is a Reasoner the
    keep-first-M race culled."""
    rec: dict = {
        "reasoner_id": rid,
        "error": None,
        "receipt": {"target_noun": "the target"},
        "tour_plan_observations": [{"target_fid": f} for f in ranking[:1]],
        "tour_plan_receipt": {"bindings": [{
            "name": "the target", "status": "resolved",
            "candidates": [{"feature_id": f, "reason": "named"} for f in ranking],
        }]},
    }
    if dropped:
        rec.update(dropped=True, error="dropped: first_m")
    return write_json(workdir / "compile" / f"turn_{turn:04d}" / "finalized" / f"r{rid}.json", rec)


def judge_pass(workdir: Path, n: int, ranked: dict[int, list[str]],
               world_xy: dict[str, tuple[float, float] | None], decision: dict | None = None,
               *, commit: bool = False) -> Path:
    """Pass ``n`` through the Judge, ``flight/judge/extension_<n>.json``: each
    alive Reasoner's ranking, where each ranked candidate grounds, and the
    decision; ``commit`` also lands it as ``flight/commit_decision.json``."""
    payload = {
        "extension_idx": n,
        "alive_reasoner_candidates": {
            str(rid): [{"target_fid": f, "rank": i} for i, f in enumerate(fids)]
            for rid, fids in ranked.items()
        },
        "candidate_world_xy": {f: (list(xy) if xy is not None else None) for f, xy in world_xy.items()},
        "decision": decision or {},
    }
    if commit:
        write_json(workdir / "flight" / "commit_decision.json", payload)
    return write_json(workdir / "flight" / "judge" / f"extension_{n:02d}.json", payload)
