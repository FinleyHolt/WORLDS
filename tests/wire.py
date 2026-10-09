"""The two endpoints a run talks to, served on loopback, scripted.

``ScriptedServe`` speaks the OpenAI chat-completions API the way the paper's
SGLang serve does (``GET /v1/models`` with ``max_model_len``, ``POST
/v1/chat/completions`` answering ``message.content`` / ``message.tool_calls``
and ``usage``). It answers by ROLE, read off the request itself (the
response-format schema's name, the tool surface offered, the system prompt),
never by call order, and within a role by the state of the conversation the
request carries (which tools have answered since the last user turn), so a
harmless reordering of the pipeline's calls changes nothing it answers.

``SegmentServe`` speaks the SAM 3.1 ``/segment`` + ``/health`` contract
(README, "Endpoints"): it segments the posted tile for real, by colour,
returning one mask over the red pixels it finds, encoded with
``worlds.util.mask_codec``.

Beside the two servers, what a test needs to put a ``SearchLoop`` where the
runner leaves it without running the runner: the Reasoners a compile
arms (:func:`arm_compiled`), a stop's
frame segmented and projected through the segmenter's own ortho geometry
(:func:`segment_stop`, :func:`perceive_stop`), a stop graded through the
loop's own prep, rounds and finalize (:func:`grade_stop`), and what the
Examiner was shown, read back off its request (:func:`examined`).

A support module of the suite, not a test module: the fixtures in the
conftests serve these.

With ``WIRE_DUMP_DIR`` set, both servers also write every request they
receive to that directory, one JSON file per request under the running
test's id, each image replaced by its sha256: the record a refactor's
before-and-after diff reads to show the served bytes did not move.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import threading
import uuid
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import zlib

import numpy as np

from worlds.util.mask_region import mask_extent

def encode_mask_record(mask) -> dict | None:
    """A full-frame boolean mask as the SAM server's wire record
    (:mod:`worlds.util.mask_codec`); ``None`` for an empty mask."""
    arr = np.asarray(mask, dtype=bool)
    extent = mask_extent(arr)
    if extent is None:
        return None
    r0, c0, r1, c1 = extent
    crop = arr[r0 : r1 + 1, c0 : c1 + 1]
    packed = np.packbits(crop.ravel()).tobytes()
    return {
        "pixel_bbox_rcrc": [r0, c0, r1, c1],
        "mask_shape": [int(crop.shape[0]), int(crop.shape[1])],
        "mask_zpacked_b64": base64.b64encode(zlib.compress(packed, 6)).decode("ascii"),
    }


#: The served model and window discovery reads.
MODEL_ID = "inkling-small"
MAX_MODEL_LEN = 262_144
#: How often a loopback server's loop checks for ``shutdown()``.
POLL_INTERVAL_S = 0.02


_DUMP_LOCK = threading.Lock()
_DUMP_SEQ = [0]


def _unimaged(value):
    """``value`` with every base64 image (a data URI, a posted tile) replaced
    by its sha256, so a dump stays readable and still pins the pixels."""
    if isinstance(value, dict):
        return {k: (f"sha256:{hashlib.sha256(v.encode()).hexdigest()}"
                    if k == "image_b64" and isinstance(v, str) else _unimaged(v))
                for k, v in value.items()}
    if isinstance(value, list):
        return [_unimaged(v) for v in value]
    if isinstance(value, str) and value.startswith("data:image/"):
        return f"sha256:{hashlib.sha256(value.encode()).hexdigest()}"
    return value


def dump_request(kind: str, body: dict) -> None:
    """Write one received request under ``$WIRE_DUMP_DIR/<test id>/`` when
    that variable is set; nothing otherwise."""
    root = os.environ.get("WIRE_DUMP_DIR")
    if not root:
        return
    test = os.environ.get("PYTEST_CURRENT_TEST", "no_test").split(" ")[0]
    directory = Path(root) / re.sub(r"[^A-Za-z0-9_.\[\]-]+", "_", test)
    with _DUMP_LOCK:
        _DUMP_SEQ[0] += 1
        seq = _DUMP_SEQ[0]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{seq:05d}_{kind}.json").write_text(
        json.dumps(_unimaged(body), indent=1, sort_keys=True))


class _QuietServer(ThreadingHTTPServer):
    """A client that hangs up mid-answer (a call the run cancelled) is the
    run's business, not a server error worth a traceback."""

    def handle_error(self, request, client_address) -> None:
        import sys

        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            super().handle_error(request, client_address)


class _Server:
    """A ThreadingHTTPServer on an ephemeral loopback port, in a thread."""

    def __init__(self) -> None:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a) -> None:  # quiet
                return

            def _send(self, status: int, payload) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                status, payload = owner.get(self.path)
                self._send(status, payload)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                status, payload = owner.post(self.path, body)
                self._send(status, payload)

        self.httpd = _QuietServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        # ``shutdown()`` waits out one poll of the serve loop: poll briskly so
        # closing a server costs milliseconds, not half a second per test.
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": POLL_INTERVAL_S}, daemon=True
        )
        self.thread.start()

    @property
    def url(self) -> str:
        """The OpenAI root a client posts under."""
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path: str):  # pragma: no cover - overridden
        return 404, {}

    def post(self, path: str, body: dict):  # pragma: no cover - overridden
        return 404, {}


# ---------------------------------------------------------------------------
# The chat serve
# ---------------------------------------------------------------------------


def _tool_names(body: dict) -> set[str]:
    return {(t.get("function") or {}).get("name", "") for t in body.get("tools") or []}


def _schema_name(body: dict) -> str:
    rf = body.get("response_format") or {}
    return str((rf.get("json_schema") or {}).get("name") or "")


def _since_last_user(messages: list[dict]) -> list[dict]:
    """The turns after the last user message: this round's tool traffic."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            return messages[i + 1:]
    return list(messages)


def _last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                return " ".join(str(p.get("text") or "") for p in c if isinstance(p, dict))
            return str(c or "")
    return ""


def classify(body: dict) -> str:
    """The pipeline role a chat request plays, read off the request alone.

    ``probe`` (discovery's reasoning probe), ``interpret`` (Interpret, the
    plan schema), ``ground`` (Ground, the graph
    tools and ``done_querying``), ``ask`` (Ask, the tour plan schema), ``examine``
    (the Examiner's tool turn, ``done_grading``), ``verdict`` (the Examiner's
    structured verdict), ``stop_round`` (a Reasoner's round at a stop,
    ``record_evidence``), ``judge`` (the Judge's decision schema), ``compact``
    (the summarizer, which thinks at ``none``), ``baseline`` (a baseline
    policy's call), or ``unknown``.
    """
    name = _schema_name(body)
    tools = _tool_names(body)
    if name == "reasoning_probe":
        return "probe"
    if name == "stage1_plan":
        return "interpret"
    if name == "stage2_tour_plan":
        return "ask"
    if name == "examiner_verdict":
        return "verdict"
    if name == "judge_decision":
        return "judge"
    if "done_querying" in tools:
        return "ground"
    if "record_evidence" in tools:
        return "stop_round"
    if "done_grading" in tools:
        return "examine"
    if (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False:
        return "compact"
    return "baseline" if body.get("max_tokens") else "unknown"


def answer(content) -> dict:
    """An assistant message a script returns: ``content`` as is, or a
    structured answer (a dict) as its JSON."""
    text = content if isinstance(content, str) else json.dumps(content)
    return {"role": "assistant", "content": text, "reasoning_content": "thought"}


def response_schema(body: dict) -> dict:
    """The JSON schema a structured request's answer is held to."""
    return ((body.get("response_format") or {}).get("json_schema") or {}).get("schema") or {}


def _tool_call(name: str, args: dict) -> dict:
    return {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def _feature_ids(text: str) -> list[str]:
    """Every feature id a tool result names (``id`` / ``feature_id``), in order."""
    return list(dict.fromkeys(re.findall(r'"(?:feature_)?id":\s*"([^"]+)"', text)))


class ScriptedServe(_Server):
    """The chat serve, answering each role from ``script``.

    ``script`` maps a role (``classify``) to a callable ``(body) -> message``
    returning the assistant message dict, or an int HTTP status to answer
    with instead. Every request lands in ``requests`` as ``(role, body)``.
    The default script answers discovery's probe as Inkling-Small does
    (reasoning first, none at all at ``reasoning_effort`` "none"), grounds
    ``target_query`` with ``search_features`` then ``get_feature_context``,
    asks one question about the object it found, has the Examiner pass it,
    every Reasoner record it as leader, and the Judge commit it.
    """

    def __init__(self, *, target_query: str = "", question: str = "", concepts: list[str] = ()) -> None:
        self.target_query = target_query
        self.question = question
        self.concepts = list(concepts)
        self.requests: list[tuple[str, dict]] = []
        self.lock = threading.Lock()
        self.script: dict = {
            "probe": self.probe,
            "interpret": self.interpret,
            "ground": self.ground,
            "ask": self.ask,
            "examine": self.examine,
            "verdict": self.verdict,
            "stop_round": self.stop_round,
            "judge": self.judge,
            "compact": lambda body: {"role": "assistant", "content": "a summary"},
        }
        #: The fid the Judge commits; the first one Ground found unless set.
        self.commit_fid: str | None = None
        super().__init__()

    # -- the routes -------------------------------------------------------

    def get(self, path: str):
        if path.rstrip("/").endswith("/v1/models"):
            return 200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "max_model_len": MAX_MODEL_LEN}]}
        return 404, {"error": path}

    def post(self, path: str, body: dict):
        if not path.rstrip("/").endswith("/chat/completions"):
            return 404, {"error": path}
        role = classify(body)
        dump_request(role, body)
        with self.lock:
            self.requests.append((role, body))
        answer = self.script.get(role)
        if answer is None:
            return 400, {"error": f"no script for role {role!r}"}
        message = answer(body)
        if isinstance(message, int):
            return message, {"error": f"scripted {message}"}
        return 200, {
            "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "model": body.get("model"),
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }

    def roles(self) -> list[str]:
        with self.lock:
            return [role for role, _ in self.requests]

    def bodies(self, role: str) -> list[dict]:
        with self.lock:
            return [body for r, body in self.requests if r == role]

    def user_texts(self, role: str) -> list[str]:
        """The last user turn of every request of ``role``, as text, in
        arrival order: what each call was served."""
        return [_last_user_text(body.get("messages") or []) for body in self.bodies(role)]

    # -- the default script -----------------------------------------------

    def probe(self, body: dict) -> dict:
        if body.get("reasoning_effort") == "none":
            return {"role": "assistant", "content": json.dumps({"answer": 30})}
        return answer({"answer": 30})

    def interpret(self, body: dict) -> dict:
        plan = {
            "target_noun": self.target_query,
            "target_habitat": f"the building named {self.target_query}",
            "rough_plan": f"Find the feature named {self.target_query} and look at it.",
            "anchors": [{"name_or_concept": self.target_query}],
            "sam_concepts": [{"class": c, "role": "target" if i == 0 else "anchor"}
                             for i, c in enumerate(self.concepts)],
            "discriminators": [{"phrase": self.target_query, "kind": "named"}],
        }
        return {"role": "assistant", "content": json.dumps(plan), "reasoning_content": "plan"}

    def _found(self, messages: list[dict]) -> list[str]:
        found: list[str] = []
        for m in messages:
            if m.get("role") == "tool" and m.get("name") == "search_features":
                found += _feature_ids(str(m.get("content") or ""))
        return found

    def ground(self, body: dict) -> dict:
        """Wave 1 searches for the target by name, wave 2 inspects what it
        returned, then ``done_querying``."""
        messages = body.get("messages") or []
        names = [m.get("name") for m in _since_last_user(messages) if m.get("role") == "tool"]
        if "search_features" not in names:
            calls = [_tool_call("search_features", {"query": self.target_query})]
        elif "get_feature_context" not in names:
            found = self._found(messages)
            calls = [_tool_call("get_feature_context", {"feature_id": found[0]})] if found else []
            if not calls:
                calls = [_tool_call("done_querying", {})]
        else:
            calls = [_tool_call("done_querying", {})]
        return {"role": "assistant", "content": "", "tool_calls": calls, "reasoning_content": "go"}

    def ask(self, body: dict) -> dict:
        found = self._found(body.get("messages") or [])
        fid = found[0] if found else "none"
        plan = {
            "resolved_bindings": [{
                "name": self.target_query,
                "candidates": [{"feature_id": fid, "reason": "the name matches",
                                "co_equal_with_prev": False}],
                "reason": "named in the instruction",
            }],
            "unresolved_bindings": [],
            "questions": [{
                "id": "q1", "parent_id": "", "kind": "leaf", "text": self.question,
                "referent_fid": fid, "attribute_axis": "other",
                "expected_sam_classes": self.concepts[:1], "composition_rule": "none",
                "children_weights": {},
            }],
            "observations": [{"target_fid": fid, "question_ids": ["q1"],
                              "priority": 0.9, "intel_target": self.target_query}],
        }
        return {"role": "assistant", "content": json.dumps(plan), "reasoning_content": "plan"}

    def examine(self, body: dict) -> dict:
        return {"role": "assistant", "content": "",
                "tool_calls": [_tool_call("done_grading", {})], "reasoning_content": "seen"}

    def verdict(self, body: dict) -> dict:
        v = {"reasoning": "the marked view shows it", "predicates_passed": [self.question],
             "predicates_failed": [], "predicates_unknown": [], "confidence": 0.85,
             "satisfying_fid": None}
        return {"role": "assistant", "content": json.dumps(v), "reasoning_content": "judged"}

    def leader(self, messages: list[dict]) -> str:
        found = self._found(messages)
        return self.commit_fid or (found[0] if found else "none")

    def stop_round(self, body: dict) -> dict:
        messages = body.get("messages") or []
        packet = _last_user_text(messages)
        qids = list(dict.fromkeys(re.findall(r"\br\d+::q1\b", packet)))
        verdicts = [{"question_id": qids[0], "verdict": "strongly_supports",
                     "evidence": "the Examiner passed it at this stop"}] if qids else []
        args = {"leader": {"target_fid": self.leader(messages),
                           "prose_belief": "named as the operator said and examined",
                           "question_verdicts": verdicts},
                "alternatives": [], "rationale": "the only grounded candidate, and it passed"}
        return {"role": "assistant", "content": "",
                "tool_calls": [_tool_call("record_evidence", args)], "reasoning_content": "rank"}

    def judge(self, body: dict) -> dict:
        user = _last_user_text(body.get("messages") or [])
        fid = self.commit_fid or (re.findall(r"\b(buildings_\d+|roads_\d+|parking_\d+|detected_\d+)\b",
                                             user) or ["none"])[0]
        decision = {"terminal": "submit_final_target", "target_fid": fid,
                    "rationale": "every reasoner ranks it first and the Examiner passed it"}
        return {"role": "assistant", "content": json.dumps(decision), "reasoning_content": "decide"}


# ---------------------------------------------------------------------------
# The segmenter
# ---------------------------------------------------------------------------


class SegmentServe(_Server):
    """A SAM 3.1 replica that segments red: each posted tile's pixels that
    read red become one mask, labelled with the first concept the client
    sent. Every request lands in ``requests``."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.lock = threading.Lock()
        #: The model ``/health`` names.
        self.model_id = "facebook/sam3.1"
        super().__init__()

    def get(self, path: str):
        if path.rstrip("/").endswith("/health"):
            return 200, {"status": "ok", "service": "sam3.1", "model_id": self.model_id}
        return 404, {"error": path}

    def post(self, path: str, body: dict):
        if not path.rstrip("/").endswith("/segment"):
            return 404, {"error": path}
        from PIL import Image

        dump_request("segment", body)
        with self.lock:
            self.requests.append({k: v for k, v in body.items() if k != "image_b64"})
        rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["image_b64"]))).convert("RGB"))
        red = (rgb[..., 0] > 150) & (rgb[..., 1] < 90) & (rgb[..., 2] < 90)
        detections = []
        concepts = list(body.get("concepts") or [])
        if red.sum() >= int(body.get("min_area_px") or 32) and concepts:
            record = encode_mask_record(red)
            detections.append({"label": concepts[0], "score": 0.9, "object_id": 0, **record})
        return 200, {"image_shape_hw": [int(rgb.shape[0]), int(rgb.shape[1])],
                     "detections": detections}


def write_tiny_tokenizer(directory) -> None:
    """A word-level tokenizer with a chat template, loadable by
    ``transformers.AutoTokenizer.from_pretrained(directory)``: discovery's
    tokenizer load and the compactor's prompt sizing run on it as they run on
    Inkling's, with no download."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"[UNK]": 0, "[PAD]": 1, "<s>": 2, "</s>": 3}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    directory.mkdir(parents=True, exist_ok=True)
    tok.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "unk_token": "[UNK]", "pad_token": "[PAD]", "bos_token": "<s>", "eos_token": "</s>",
        "model_max_length": MAX_MODEL_LEN,
        "chat_template": (
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
            "{% if add_generation_prompt %}assistant:{% endif %}"
        ),
    }))


# ---------------------------------------------------------------------------
# A block's graph objects
# ---------------------------------------------------------------------------


def map_object(fid: str, rc: tuple[int, int], *, cls: str = "buildings", half=2,
               provenance: str = "prebaked", **fields):
    """A graph object centred on grid cell ``rc``, its footprint the box
    ``half`` cells to each side (``(rows, cols)`` for an oblong one;
    ``MapObject``'s other fields as given). A detection carries its tier
    tag, as the fold stamps it."""
    from worlds.sws.graph.model import MapObject

    r, c = int(rc[0]), int(rc[1])
    hr, hc = (half, half) if isinstance(half, int) else (int(half[0]), int(half[1]))
    fields.setdefault("tags", {"source_tier": "sam3_1_image"} if provenance == "detected" else {})
    fields.setdefault("name", None)
    return MapObject(id=fid, class_name=cls, centroid=(r, c),
                     bbox=(r - hr, c - hc, r + hr, c + hc),
                     cell_count=(2 * hr + 1) * (2 * hc + 1), orientation=None,
                     provenance=provenance, **fields)


# ---------------------------------------------------------------------------
# A compile on disk, as the compiler leaves it
# ---------------------------------------------------------------------------


def reasoner_record(
    rid: int,
    *,
    target_noun: str,
    bindings: list[dict] = (),
    observations: list[dict] = (),
    questions: list[dict] = (),
    concepts: list[str] = ("building",),
    target_habitat: str = "",
) -> dict:
    """One Reasoner's ``finalized/r<rid>.json`` as the compiler writes it
    (``compiler.run_ground_and_ask`` over ``_finalize_reasoner``): the
    receipt's target noun, the tour plan's receipt bindings
    (``{"name", "status", "reason", "candidates": [{"feature_id", "reason"}]}``),
    observations (``{"target_fid", "question_ids"}``) and question forest
    (``{"id", "kind", "text", "referent_fid", ...}``), each leaf with the
    axis and class list ``question_tree._check_leaf`` always gives it; and,
    under ``parse_tree``, the SAM concepts its Interpret row holds, which
    :func:`arm_compiled` unions."""
    return {
        "reasoner_id": int(rid),
        "parse_tree": {
            "target_noun": target_noun,
            "target_habitat": target_habitat,
            "sam_concepts": [{"class": c, "role": "target" if i == 0 else "anchor"}
                             for i, c in enumerate(concepts)],
        },
        "receipt": {"target_noun": target_noun, "target_habitat": target_habitat},
        "error": None,
        "tour_plan_receipt": {"bindings": list(bindings)},
        "tour_plan_observations": list(observations),
        "questions": [
            {"attribute_axis": "other", "expected_sam_classes": [], **q}
            if q.get("kind") == "leaf" else q
            for q in questions
        ],
    }


def arm_compiled(loop, instruction: str, records: list[dict]) -> None:
    """Arm ``loop`` as a compile of ``instruction`` that kept ``records``
    leaves it: the records' concept union on the state and the segmenter,
    one Reasoner per record a compile keeps (``compiler._is_alive_finalized``)
    seeded with the instruction and the union in place of its planning
    round's transcript, the target noun, and the instruction compiled."""
    from worlds.search.compile_turn import arm, record_target
    from worlds.search.reasoning.compiler import _is_alive_finalized
    from worlds.search.reasoning.concept_union import concept_union
    from worlds.search.reasoning.reasoner_agent import Reasoner

    union = concept_union([rec["parse_tree"] for rec in records])
    kept = {int(rec["reasoner_id"]): json.loads(json.dumps(rec)) for rec in records if _is_alive_finalized(rec)}
    endpoint, s = loop._compiler, loop.state
    lineup = {}
    for rid, rec in kept.items():
        reasoner = Reasoner(vllm_url=endpoint.vllm_url, model=endpoint.model, api_key=endpoint.api_key,
                            reasoner_index=rid,
                            sensor_description=endpoint.sensor_description,
                            examiner_enabled=loop._cfg.examiner_enabled)
        reasoner.append_user(
            "RESUMED MISSION CONTEXT -- you already completed the "
            "pre-takeoff planning round of this search. Continue from "
            "here: the drone is now flying the tour you planned, and each "
            "following packet is one stop.\n\n"
            "--- Operator instruction ---\n"
            f"{instruction.strip()}\n\n"
            "--- The concept union the segmenter is prompted with ---\n"
            f"sam_concepts: {', '.join(union)}"
        )
        lineup[rid] = (reasoner, rec)
    with loop._lock:
        s.last_intel_text, s.sam_concepts, s.compile_seq = instruction, list(union), max(int(s.compile_seq), 1)
        arm(s, lineup, alive_rids=set(kept))
        if kept:
            record_target(s, kept[min(kept)].get("receipt"))
    if loop._sam_concept_setter is not None:
        loop._sam_concept_setter(list(union))


# ---------------------------------------------------------------------------
# A stop's perception, as the segmenter and the sweep hand it to the loop
# ---------------------------------------------------------------------------


def view_square(center_xy: tuple[float, float], half_m: float) -> tuple:
    """A north-up view square's ground corners ``[FL, FR, BR, BL]`` (image
    ``[TL, TR, BR, BL]``): the frame's top row is its north edge."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    return ((cx - half_m, cy + half_m), (cx + half_m, cy + half_m),
            (cx + half_m, cy - half_m), (cx - half_m, cy - half_m))


def segment_stop(masks, *, corners, tile, frame_px: int = 100, altitude_m: float = 120.0,
                 height_m: float = 1.5, rgb=None):
    """The detections one ortho frame yields, as the segmenter client packs
    them, and the grid masks the sweep projects them onto.

    ``masks`` is a list of ``(label, mask, confidence)``, each ``mask`` a
    frame-sized bool array over the ``frame_px`` square frame that
    ``corners`` (:func:`view_square`) places. Every mask is projected through
    the segmenter's own ortho geometry onto ``tile`` (a ``TileFrame``) at
    ``height_m`` above the ground, voxelised, and packed the way
    ``SamDetectClient`` packs it (``tile_cells``, ``voxel_set``); then projected and stamped as
    ``perceive.fold_stops`` does. Returns ``(detections, projected, rgb)``
    for ``SearchLoop.update_perception``."""
    from worlds.perception.class_hint import resolve_class_hint
    from worlds.perception.detection import DetectedObject
    from worlds.perception.geolocate import project_mask_to_world_ortho, voxelize_world_cloud
    from worlds.perception.ortho.detection_stamping import project_and_stamp_ortho_detections
    from worlds.util.mask_region import MaskRegion

    if rgb is None:
        rgb = np.full((frame_px, frame_px, 3), 120, np.uint8)
    depth = np.full((frame_px, frame_px), altitude_m, np.float32)
    for _label, mask, _conf in masks:
        depth[np.asarray(mask, bool)] = altitude_m - height_m
    detections = []
    for i, (label, mask, conf) in enumerate(masks):
        region = MaskRegion.from_full(np.asarray(mask, bool))
        pm = project_mask_to_world_ortho(region, depth=depth, altitude_m=altitude_m,
                                         view_corners_xy=corners, tile=tile)
        metadata = {"tile_cells": pm.tile_cells}
        metadata["voxel_set"] = voxelize_world_cloud(pm.world_xyz_cloud, tile)
        detections.append(DetectedObject(
            world_xy=pm.world_xy, label=label, confidence=float(conf),
            class_hint=resolve_class_hint(label), metadata=metadata, mask=region, source_tier="sam3_1_image"))
    projected = project_and_stamp_ortho_detections(detections, rgb=rgb)
    return detections, projected, rgb


def perceive_stop(loop, step_idx: int, masks, *, center_xy, half_m, tile, frame_px: int = 100,
                  rgb=None, **kw) -> None:
    """Fold one stop's frame into ``loop`` as the sweep's fold does
    (``perceive.fold_stops``): the frame over the view square around
    ``center_xy``, its detections (:func:`segment_stop`), their grid masks, and
    the frame with its corners kept for the stop's grading."""
    corners = view_square(center_xy, half_m)
    detections, projected, rgb = segment_stop(masks, corners=corners, tile=tile,
                                              frame_px=frame_px, rgb=rgb, **kw)
    loop.update_perception(
        step_idx=step_idx, pose_xy=tuple(center_xy),
        detections=detections, projected_masks=projected,
        frame_rgb=np.asarray(rgb), view_corners=corners,
    )


def grade_stop(loop, viewpoint, *, step_idx: int, workdir, operator_intel: str = ""):
    """One stop's round as the sweep's ``StopRound`` runs it, in sequence:
    the prep (the Examiner and the graph's checks) at ``viewpoint`` (a
    ``TourViewpoint``) on the frame perceived at ``step_idx``, every alive
    Reasoner's round on it, then the finalize. Returns ``(prep, replies)``."""
    prep = loop.advance_at_stop_prep(
        stop_id=viewpoint.fid, pose_xy=tuple(viewpoint.xy), alt_m=120.0, heading_deg=0.0,
        observations=list(viewpoint.observations), step_idx=step_idx, frame_idx=step_idx,
        operator_intel=operator_intel,
    )
    alive = loop.alive_reasoner_ids()
    replies = {}
    for rid in alive:
        reply, _packet = loop.advance_at_stop_reasoner_for_rid(rid=rid, prep_record=prep)
        if reply is not None:
            replies[rid] = reply
    loop.advance_at_stop_finalize(prep_record=prep, replies_by_rid=replies, workdir=workdir)
    return prep, replies


def examined(body: dict) -> tuple[str, list]:
    """What one Examiner call was shown: the text of its user turn and every
    image it carried, decoded to an RGB array, in order."""
    from PIL import Image

    user = next(m for m in body["messages"] if m.get("role") == "user")
    parts = user["content"] if isinstance(user["content"], list) else [{"type": "text", "text": user["content"]}]
    text = "\n".join(str(p.get("text") or "") for p in parts if p.get("type") == "text")
    images = [
        np.asarray(Image.open(io.BytesIO(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]))).convert("RGB"))
        for p in parts if p.get("type") == "image_url"
    ]
    return text, images
