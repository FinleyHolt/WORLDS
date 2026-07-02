"""HTTP client for the persistent world-state ingest server.

When ``INGEST_SERVER_URL`` is set, the three worlds.search ingest call
sites (pre-flight union at ``parse_compile.compiler``, per-stop tracked
at ``agentic.SearchLoop``, and the no-union resolver fallback) route the
cupy mask-intersection through the resident server instead of running it
in-process. N concurrent benchmark workers then queue on the server's
one ``_state_lock`` instead of each spawning an unsynchronized ~2.8 GiB
GPU spike; VRAM stays flat at any worker count (the ingest analogue of
how ``SAM_SERVER_URL`` serializes SAM across forked workers).

Why a plain ``INGEST_SERVER_URL`` truthiness gate and NOT
``perception.service_locator.resolve_transport``: ``resolve_transport``
returns ``inproc`` for a loopback URL, so on the laptop (where the
server is ``127.0.0.1``) every worker would still run ingest in-process
— exactly the failure this removes. The SAM image path has the same
constraint and solves it the same way (``compiler``/``tools`` import
``segment_via_server`` directly, gated only on ``SAM_SERVER_URL``
presence). Loopback HTTP is what serializes across the runner's separate
worker PROCESSES.

``INGEST_SERVER_URL`` accepts a comma-separated replica list. A session
is pinned to one replica for its whole life (the server owns the
resident per-episode graph; a session cannot migrate). The pick at
session-open is health-aware: a replica that fails the open with an
infra fault (transport / 5xx / 404 / OOM) is marked down for
``INGEST_SERVER_COOLDOWN_S`` (default 30 s) and the open fails over to
another replica, so a lost node does not pin every new episode's
session onto a dead replica. There is
deliberately NO mid-session failover: a replica lost under a live
session raises ``IngestServerError`` to the existing infra-abort path,
which infra-excludes the episode for the resumable bench to re-run
later — correct and lossless, not a silent miss. One URL with no comma
resolves to that URL unchanged.

Session model: the server owns the resident per-episode graph + mask
cache. Each runner process holds exactly one episode, so the client
opens one session per ``tile_name`` lazily on first ingest and closes it
at process exit. Every ingest returns the mutated graph as a full
snapshot over the certified ``save_graph`` -> bytes -> ``load_graph``
path that ``scripts/diff_world_state_graph.py`` gates byte-identical;
the caller rebinds its local graph to the loaded snapshot, so all
downstream graph reads are faithful by construction.
"""

from __future__ import annotations

import atexit
import base64
import glob
import logging
import os
import random
import tempfile
import threading
import time
from typing import Any, Callable

log = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_S = float(os.environ.get("INGEST_SERVER_TIMEOUT_S", "1200"))
_COOLDOWN_S = float(os.environ.get("INGEST_SERVER_COOLDOWN_S", "30"))

# Per-process replica health: url -> monotonic time the cooldown ends.
# Per-process scope (the runner forks one process per episode); random
# pick still spreads sessions across replicas.
_DOWN: dict[str, float] = {}
_DOWN_LOCK = threading.Lock()


class IngestServerError(RuntimeError):
    """The ingest HTTP server is unreachable or erroring.

    An infrastructure fault (connection refused, timeout, route not
    mounted, 5xx), NOT a data/grounding outcome. Raised so the runner
    aborts loud (pre-flight) or the episode is infra-excluded + retried
    (per-stop) instead of silently degrading to an empty/partial ingest
    that reads like a model miss.
    """


class IngestSessionLost(IngestServerError):
    """Server returned ``400`` for an unknown ``session_id``.

    The server LRU-evicted this session or restarted under us. Unlike
    the base class this is locally recoverable: drop the cached session
    and reopen once (see ``_ingest_call``).
    """


class IngestServerOOM(IngestServerError):
    """Server-side CUDA/CuPy OOM (HTTP ``503`` with ``oom: true``).

    The message carries a verbatim CUDA-OOM marker so the runner's
    existing OOM classifier (``run_citynav._exc_is_cuda_oom``) matches
    it and routes the episode through the proven retry-and-exclude OOM
    path with no new wiring.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(f"ingest server CUDA out of memory: {detail}")


# Per-process session registry: tile_name -> (base_url, session_id).
# One runner process == one episode, so this stays tiny. Guarded by a
# lock because the compile fan-out can touch the client from threads.
_SESSIONS: dict[str, tuple[str, str]] = {}
_SESSIONS_LOCK = threading.Lock()


def _server_urls() -> list[str]:
    """Parse ``INGEST_SERVER_URL`` into a list of base URLs (may be empty)."""
    raw = os.environ.get("INGEST_SERVER_URL") or ""
    return [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]


def ingest_server_enabled() -> bool:
    """True iff ``INGEST_SERVER_URL`` is set — the call-site gate.

    Truthiness only, never ``resolve_transport`` (see module docstring):
    a loopback URL must still route over HTTP so the lock serializes
    across worker processes.
    """
    return bool(_server_urls())


def _mark_down(url: str) -> None:
    with _DOWN_LOCK:
        _DOWN[url] = time.monotonic() + _COOLDOWN_S


def _mark_up(url: str) -> None:
    if not _DOWN:
        return
    with _DOWN_LOCK:
        _DOWN.pop(url, None)


def _candidate_order() -> list[str]:
    """Replicas to try at session-open: healthy first (shuffled), then
    cooled-down ones (shuffled) so a transient all-down still attempts."""
    urls = _server_urls()
    if not urls:
        raise RuntimeError(
            "world_state_ingest_client requires INGEST_SERVER_URL to be set"
        )
    if len(urls) == 1:
        return urls
    now = time.monotonic()
    with _DOWN_LOCK:
        healthy = [u for u in urls if _DOWN.get(u, 0.0) <= now]
        cooled = [u for u in urls if _DOWN.get(u, 0.0) > now]
    random.shuffle(healthy)
    random.shuffle(cooled)
    return healthy + cooled


def _pick_server_url() -> str:
    """One healthy replica (diagnostic / single-shot callers like
    ``server_health``). Session-open uses ``_candidate_order`` so it can
    fail over across replicas."""
    return _candidate_order()[0]


def _post(url: str, path: str, payload: dict, timeout_s: float) -> dict:
    import requests

    try:
        resp = requests.post(f"{url}{path}", json=payload, timeout=timeout_s)
    except requests.RequestException as e:
        # Connection refused / DNS / read timeout: the server is gone or
        # the tunnel dropped. Infra, not data.
        raise IngestServerError(f"POST {path} transport error: {e}") from e

    code = resp.status_code
    if code == 200:
        return resp.json()

    try:
        body = resp.text[:600]
    except Exception:  # noqa: BLE001 - diagnostics only
        body = "<unreadable body>"

    if code == 503:
        # Server signals a recoverable GPU OOM with {"oom": true}; any
        # other 503 is still an infra outage.
        oom = False
        try:
            oom = bool(resp.json().get("oom"))
        except Exception:  # noqa: BLE001
            oom = "out of memory" in body.lower()
        if oom:
            raise IngestServerOOM(f"{path}: {body}")
        raise IngestServerError(f"POST {path} -> 503: {body}")
    if code == 400 and "session" in body.lower():
        raise IngestSessionLost(f"POST {path} -> 400 unknown session: {body}")
    if code == 404:
        # Route not mounted: the server bound the port but FastAPI had
        # not finished registering routes (the readiness gap the bring-up
        # /sessions probe now closes), or a version mismatch.
        raise IngestServerError(
            f"POST {path} -> 404 (route not mounted / server not ready): {body}"
        )
    if 500 <= code < 600:
        raise IngestServerError(f"POST {path} -> {code}: {body}")
    # Any other 4xx (e.g. 422 schema) is a real client/server contract
    # bug, not an outage — surface it raw and loud, do not mask it.
    resp.raise_for_status()
    return resp.json()


def _ingest_call(
    tile_name: str,
    path: str,
    build_body: Callable[[str], dict],
    *,
    open_kwargs: dict | None = None,
    timeout_s: float,
) -> tuple[str, dict]:
    """Open (or reuse) the session, POST ``path`` with a session-bound
    body, and on a lost session reopen + retry exactly once.

    ``build_body(session_id)`` is recomputed on the retry so the second
    attempt carries the fresh ``session_id``. One bounded retry: a
    second loss is a genuine outage and propagates as
    ``IngestSessionLost`` (an ``IngestServerError``) to the infra-abort
    path rather than spinning.
    """
    open_kwargs = open_kwargs or {}
    url, session_id = open_session(tile_name, timeout_s=timeout_s, **open_kwargs)
    try:
        return url, _post(url, path, build_body(session_id), timeout_s)
    except IngestSessionLost as e:
        log.warning(
            "ingest session for %s lost (%s); reopening + retrying once",
            tile_name,
            e,
        )
        with _SESSIONS_LOCK:
            _SESSIONS.pop(tile_name, None)
        url, session_id = open_session(tile_name, timeout_s=timeout_s, **open_kwargs)
        return url, _post(url, path, build_body(session_id), timeout_s)


def _b64_pickle(obj: Any) -> str:
    import pickle

    return base64.b64encode(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)).decode(
        "ascii"
    )


def _unb64_pickle(s: str) -> Any:
    import pickle

    return pickle.loads(base64.b64decode(s.encode("ascii")))


def open_session(
    tile_name: str,
    *,
    tile_scope: str | None = None,
    cell_size_m: float | None = None,
    perception_resume_mask_cache: bool | None = None,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> tuple[str, str]:
    """Return ``(base_url, session_id)`` for ``tile_name``, opening one
    lazily on first use. One session per episode per process.

    ``tile_scope`` / ``perception_resume_mask_cache`` default to the
    canonical ``configs/citynav.yaml`` values (overridable via env so
    a non-canonical run still matches its own config); ``cell_size_m``
    defaults to the canonical 2.0 m and the server's meta is
    authoritative regardless.
    """
    with _SESSIONS_LOCK:
        cached = _SESSIONS.get(tile_name)
        if cached is not None:
            return cached
        if tile_scope is None:
            tile_scope = os.environ.get("INGEST_TILE_SCOPE", "per_block")
        if perception_resume_mask_cache is None:
            perception_resume_mask_cache = (
                os.environ.get("INGEST_PERCEPTION_RESUME_MASK_CACHE", "1") != "0"
            )
        body = {
            "map": tile_name,
            "tile_scope": tile_scope,
            "cell_size_m": float(cell_size_m) if cell_size_m is not None else 2.0,
            "perception_resume_mask_cache": bool(perception_resume_mask_cache),
        }
        # Fail over across replicas at open: an infra fault
        # (transport / 5xx / 404 / OOM, all IngestServerError) cools
        # that replica and tries the next, so a dead node never pins a
        # new session. The last error propagates if every replica
        # fails (preserving IngestServerOOM so the runner's OOM path
        # still classifies it). 422/contract bugs are not
        # IngestServerError and surface raw, no failover.
        last_exc: IngestServerError | None = None
        for url in _candidate_order():
            try:
                data = _post(url, "/sessions", body, timeout_s)
            except IngestServerError as exc:
                _mark_down(url)
                last_exc = exc
                continue
            _mark_up(url)
            session_id = str(data["session_id"])
            _SESSIONS[tile_name] = (url, session_id)
            return url, session_id
        assert last_exc is not None
        raise last_exc


def close_session(tile_name: str, *, timeout_s: float = 30.0) -> None:
    with _SESSIONS_LOCK:
        entry = _SESSIONS.pop(tile_name, None)
    if entry is None:
        return
    url, session_id = entry
    try:
        import requests

        requests.delete(f"{url}/sessions/{session_id}", timeout=timeout_s)
    except Exception as e:  # noqa: BLE001 - best-effort, but observable
        # Best-effort by design (the server LRU/idle-reclaims an orphan
        # anyway), but a silent swallow rid leaked sessions across a long
        # grind — log so a leak is visible.
        log.warning("close_session(%s) delete failed (best-effort): %s", tile_name, e)


def close_all_sessions(*, timeout_s: float = 30.0) -> None:
    """Close every open session. Called per-episode by the warm-runner
    loop so episode N+1 opens a pristine server graph (the server's
    per-session graph is mutated by N's ingest; reusing it across
    episodes corrupts dedup/provenance), and at process teardown.
    """
    for tile_name in list(_SESSIONS):
        close_session(tile_name, timeout_s=timeout_s)


@atexit.register
def _close_all_sessions() -> None:  # pragma: no cover - process teardown
    close_all_sessions()


def server_health(*, timeout_s: float = 10.0) -> dict:
    import requests

    url = _pick_server_url()
    resp = requests.get(f"{url}/health", timeout=timeout_s)
    resp.raise_for_status()
    return resp.json()


def _load_snapshot(snapshot: dict) -> Any:
    """Write the server's snapshot bundle to a tmp stem and ``load_graph``.

    Rides the exact ``save_graph`` -> bytes -> ``load_graph`` path
    ``scripts/diff_world_state_graph.py`` certifies byte-identical, so
    the rebound graph equals the in-process result by construction. The
    client needs no GPU mask cache (ingest is server-side); downstream
    reads only touch nodes/edges.
    """
    from worlds.sws.graph import load_graph

    tmpdir = tempfile.mkdtemp(prefix="wsingest_recv_", dir=os.environ.get("TMPDIR"))
    stem = os.path.join(tmpdir, "snap")
    try:
        for suffix, b64 in snapshot.items():
            if b64 is None:
                continue
            with open(f"{stem}{suffix}", "wb") as fh:
                fh.write(base64.b64decode(b64))
        return load_graph(stem)
    finally:
        for p in glob.glob(f"{stem}*"):
            try:
                os.remove(p)
            except OSError:
                pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass


def ingest_union_via_server(
    graph: Any,
    *,
    pre_segmented: dict,
    scene: Any,
    grid_shape: tuple[int, int],
    inp_features: dict,
    tile_name: str,
    robot_pose: Any,
    tile_origin_xy: tuple[float, float],
    cell_size_m: float,
    satellite_view: Any,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> tuple[dict, dict, dict, Any]:
    """Server-side equivalent of ``compiler._ingest_union_into_shared_graph``.

    Signature mirrors that function so the call site is a drop-in import
    swap. ``scene`` / ``inp_features`` / ``satellite_view`` /
    ``tile_origin_xy`` / ``grid_shape`` are NOT shipped — the server
    reconstructs them once per session via the exact loaders
    ``run_citynav`` uses (faithful by construction), so only
    ``pre_segmented`` + ``robot_pose`` cross the wire.

    Returns ``(shared_sam_turn_cache, dedup_stats, per_concept_ms,
    new_graph)``. The caller rebinds its graph to ``new_graph`` (a
    byte-identical snapshot of the server's post-ingest graph) and reads
    ``new_graph.__dict__['_per_concept_dedup']`` exactly as before.
    """
    del scene, grid_shape, inp_features, tile_origin_xy, satellite_view, graph
    _, data = _ingest_call(
        tile_name,
        "/ingest_union",
        lambda sid: {
            "session_id": sid,
            "pre_segmented_b64": _b64_pickle(pre_segmented),
            "robot_pose_b64": (
                _b64_pickle(robot_pose) if robot_pose is not None else None
            ),
        },
        open_kwargs={"cell_size_m": cell_size_m},
        timeout_s=timeout_s,
    )
    new_graph = _load_snapshot(data["snapshot"])
    per_concept_dedup = _unb64_pickle(data["per_concept_dedup_b64"])
    if per_concept_dedup is not None:
        new_graph.__dict__["_per_concept_dedup"] = per_concept_dedup
    shared_cache = _unb64_pickle(data["shared_sam_turn_cache_b64"])
    return (
        shared_cache,
        data["dedup_stats"],
        data["per_concept_ms"],
        new_graph,
    )


def ingest_tracked_via_server(
    graph: Any,
    replaces: list[dict],
    *,
    tile_name: str,
    grid_shape: tuple[int, int] | None = None,
    shrink_on_miss: bool = False,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> tuple[list[str], Any]:
    """Server-side equivalent of ``upsert_tracked_detected_batch``.

    Returns ``(fids_out, new_graph)``. ``new_graph`` is a byte-identical
    snapshot of the server's post-ingest graph; the server reset
    ``_dedup_by_track_id`` before the batch (mirroring agentic.py:4166 /
    replay_ingest.py:103) and the sidecar is restored onto ``new_graph``
    so agentic.py:4172-4211 reads unchanged. Per-node ``tags['dedup']``
    already round-trips through nodes.json, so no extra restore is
    needed for it.
    """
    del graph
    _, data = _ingest_call(
        tile_name,
        "/ingest_tracked",
        lambda sid: {
            "session_id": sid,
            "replaces_b64": _b64_pickle(replaces),
            "grid_shape": list(grid_shape) if grid_shape is not None else None,
            "shrink_on_miss": bool(shrink_on_miss),
        },
        timeout_s=timeout_s,
    )
    new_graph = _load_snapshot(data["snapshot"])
    dedup_sidecar = _unb64_pickle(data["dedup_sidecar_b64"])
    new_graph.__dict__["_dedup_by_track_id"] = dedup_sidecar or {}
    return list(data["fids_out"]), new_graph


def ingest_concept_via_server(
    graph: Any,
    projected: Any,
    *,
    tile_name: str,
    skip_index_augment: bool = False,
    cell_size_m: float | None = None,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> tuple[dict, Any]:
    """Server-side ``_apply_projected_concept`` for the no-union
    resolver fallback. Returns ``(result, new_graph)``."""
    del graph
    _, data = _ingest_call(
        tile_name,
        "/ingest_concept",
        lambda sid: {
            "session_id": sid,
            "projected_b64": _b64_pickle(projected),
            "skip_index_augment": bool(skip_index_augment),
        },
        open_kwargs={"cell_size_m": cell_size_m},
        timeout_s=timeout_s,
    )
    new_graph = _load_snapshot(data["snapshot"])
    return data["result"], new_graph


def upsert_detected_via_server(
    graph: Any,
    node: Any,
    *,
    tile_name: str,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    **kwargs: Any,
) -> tuple[str, Any]:
    """Server-side single-node ``upsert_detected`` — insurance for the
    agentic.py:4228 ``else`` branch. Returns ``(fid, new_graph)``."""
    del graph
    _, data = _ingest_call(
        tile_name,
        "/upsert_detected",
        lambda sid: {
            "session_id": sid,
            "node_b64": _b64_pickle(node),
            "kwargs_b64": _b64_pickle(kwargs) if kwargs else None,
        },
        timeout_s=timeout_s,
    )
    new_graph = _load_snapshot(data["snapshot"])
    return data["fid"], new_graph
