"""Pre-written stage prompts the orchestrator hands the reasoner each stage.

The reasoner is one persistent LLM context per reasoner. It does not
hold a system prompt with all of the rules up front; instead the
orchestrator appends a stage prompt packet at each stage transition. Each
packet is one user message that tells the reasoner what's expected of it
next, with the information it needs to do that work.

Three packets:
  - INTEL: the operator instruction + a tile summary + a request for a
    rough plan + the visual concepts SAM should segment.
  - TOOLS: the tool loop + this reasoner's slice of the cross-reasoner
    SAM detections + a recap of the Stage-1 plan.
  - TOUR PLAN: the resolved/unresolved bindings, the question forest
    rubric, and the per-observation view-intent grammar, terminating in
    one ``submit_tour_plan`` structured-output call.

The packet builders return plain strings. The reasoner's
``Reasoner`` appends them to its message history as a user-role
turn before calling the LLM.
"""

from __future__ import annotations

from typing import Any




def infer_evidence_kind(
    *,
    feature_id: str | None,
    status: str | None,
    feature_index: dict | None,
) -> str:
    """Best-effort evidence_kind back-fill when the reasoner omitted the field.

    Returns one of ``"sam"``, ``"prebake"``, ``"geometric"``,
    ``"unresolved"``. Used when a Stage-2 receipt commits without the
    ``evidence_kind`` field, or when synthesising a receipt
    server-side. Caller picks a representative feature_id from the
    binding's ``candidates`` list (``candidates[0]``, the reasoner
    agent's best) since every candidate in one binding shares the same
    source_tier in practice.

    Heuristic:
      - status == "unresolved" or feature_id is empty → "unresolved".
      - feature_id is in feature_index AND its feature.source_tier is
        "runtime_detection" → "sam".
      - Otherwise → "prebake". "geometric" cannot be inferred from a
        single feature_id (it's a multi-feature anchor concept) so we
        defer to the reasoner's declaration; if absent, fall through to
        "prebake".
    """
    if (status or "").lower() == "unresolved" or not feature_id:
        return "unresolved"
    fid = str(feature_id)
    info = (feature_index or {}).get(fid) or {}
    feat = info.get("feature") or {}
    if isinstance(feat, dict) and feat.get("source_tier") == "runtime_detection":
        return "sam"
    return "prebake"


def top_candidate_feature_id(binding: dict | None) -> str | None:
    """Return the reasoner agent's best candidate fid, or ``None``.

    The candidates list is ordered: ``candidates[0]`` is the
    reasoner agent's best, later entries are progressively weaker
    alternatives. Returns the first valid entry's ``feature_id``. Used
    by call sites that need a single representative fid for a
    multi-candidate resolved binding (visualisation lookups,
    evidence_kind backfill, the prebake-snap target picker).
    """
    if not isinstance(binding, dict):
        return None
    candidates = binding.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return None
    for c in candidates:
        if not isinstance(c, dict):
            continue
        fid = c.get("feature_id")
        if isinstance(fid, str) and fid.strip():
            return fid.strip()
    return None


def clean_candidate_list(candidates: list[dict] | None) -> list[dict]:
    """Return a validated copy of ``candidates`` preserving order.

    The list is the reasoner agent's ranking: index 0 is its best,
    later entries are progressively weaker alternatives. Order is
    load-bearing and is preserved verbatim. Filters out entries with a
    missing / non-string ``feature_id``, coerces ``reason`` to string
    (empty if missing), and carries ``co_equal_with_prev`` as a bool
    (default ``False``) marking a candidate the agent judged
    indistinguishable from the one before it on the resolved
    predicates. Returns ``[]`` when no candidate survives; caller must
    treat that as an unresolved binding.
    """
    if not isinstance(candidates, list):
        return []
    cleaned: list[dict] = []
    for c in candidates:
        if not isinstance(c, dict):
            continue
        fid = c.get("feature_id")
        if not isinstance(fid, str) or not fid.strip():
            continue
        reason = c.get("reason")
        entry = {
            "feature_id": fid.strip(),
            "reason": str(reason) if isinstance(reason, str) else "",
            "co_equal_with_prev": bool(c.get("co_equal_with_prev", False)),
        }
        # The first surviving candidate has no predecessor to tie with.
        if not cleaned:
            entry["co_equal_with_prev"] = False
        cleaned.append(entry)
    return cleaned


# ---------------------------------------------------------------------------
# Think/emit contract; appended to every tool-using packet
# ---------------------------------------------------------------------------
#
# vLLM issue #39056: tool_call XML emitted inside <think> is invisible to
# the qwen3_coder tool parser (the qwen3 reasoning parser strips the
# whole <think> region into reasoning_content first). We can't tell, per
# turn, whether such a block was the model committing to a call or just
# rehearsing options, so recovering it client-side could fire calls the
# model never meant to commit. Instead we contract the boundary: the
# model is told what counts as a real call. enable_thinking stays True;
# Qwen3.6-A3B is natively agentic with interleaved think + tool calls.
THINK_EMIT_CONTRACT = """\
What counts as a real tool call.
Inside <think> you may reason in any form — prose, sketches of arguments,
draft tool-call XML, whatever helps you decide. Anything inside <think>
is scratch and does not execute. Only what you emit on the tool-call
channel after </think> actually fires. When you have decided, commit by
emitting the call after </think>; do not assume a draft inside <think>
will be picked up. If your post-</think> output is prose describing a
call ("I should call X(...)", "next I will search for Y"), the call has
not happened — emit it through the tool channel."""


# ---------------------------------------------------------------------------
# Stage 1: INTEL
# ---------------------------------------------------------------------------

_INTEL_PREAMBLE = """\
Stage 1 of 3: INTEL.

Goal: produce a rough plan of what the operator wants and which visual
classes the open-vocabulary segmentation model should segment over the
tile. The instruction names exactly one region the drone is looking
for; every qualifier ("across from X", "off Y road", "on the corner")
describes WHERE that region sits, not a separate region.

Read the instruction in this order before you answer:

  (a) Anchors first. List every named-place reference in the
      instruction (roads, landmarks, water bodies). These are what
      the next stage will ground via search_features; without
      grounded anchors the target has no spatial constraint.
  (b) Target second. The target_noun is the thing the operator wants
      the drone to land on; the target's location is determined by
      the anchors plus the spatial relations between them and the
      target. State the relations explicitly (south of, on the
      corner of, between, across from, near).
  (c) Translate non-observable wording last. Any operator phrasing
      that names an attribute the active rig (system message) cannot
      resolve from its vantage gets rewritten around the nearest
      attribute the rig can resolve. The operator's words are
      evidence about the target's identity, not a literal request
      to segment those words.

You are one of N reasoners being run on the same instruction. Your
job is one *plausible* reading of the operator's words; you do not
have to be right, you have to be coherent. Sibling reasoners cover
alternative readings; the runtime per-stop examiner and end-of-tour
judge pick the right one against live perception.

Within your reading, embrace remaining ambiguity rather than guessing.
If the instruction is consistent with several feature instances on
the tile (e.g. several roads share a name, several intersections
match the geometry, several detections match the class), list every
plausible anchor in your ``anchors`` array and let Stage 2 ground
them all. The tour synthesizer schedules a stop per surviving
candidate; the runtime per-stop examiner + reasoner pick the right one
against perception. Forcing a single guess at this stage discards the
parser's job — that is what the search loop is for.

Reply with a JSON object holding these fields:

  target_noun
    The thing the drone is looking for, in the operator's words. One
    short noun phrase.

  target_habitat
    One short tile-relative phrase that distinguishes this reasoner's
    target from a generic instance of target_noun. Anchor it on
    something the rig can observe and that varies across the tile —
    a named feature, a road relation, a tile-edge band, the side of
    a linear feature. Not a generic habitat description.

  rough_plan
    Your interpretation of the instruction in 2-5 sentences: what the
    operator means, where on the tile the target most likely sits, and
    which named anchors (if any) you would look up next stage.

  anchors
    Named places (roads, landmarks, water bodies) you intend to ground
    via search_features in Stage 2. List only what you actually plan to
    look up; do not enumerate every noun in the instruction. Each entry
    is {label, name_or_concept, kind, role}; ``role`` is "target" only
    for the anchor that itself names the target region.

  sam_concepts
    Visual classes the open-vocabulary instance-segmentation model
    should segment over the tile, each tagged with a role. Each
    entry is ``{"class": <phrase>, "role": "target"|"anchor"}``.
    Classes from every reasoner are pooled and the segmenter
    runs once over the union. Leave empty only when the goal is a
    pure named-landmark lookup that segmentation cannot help with.

    Decomposition rule for perception.
    Each perceivable thing the operator names becomes its own
    entry, tagged with the role that says what KIND of thing it
    is. Each entry is ONE noun phrase: a head noun with at most
    one immediate modifier on it.

    Multiple modifiers attached to one head noun decompose into
    multiple entries (NOT a compound phrase). When the operator
    gives one head noun N distinct modifiers (colours, materials,
    shapes, sizes, etc.), emit N entries — one (modifier, head
    noun) per entry — regardless of how the operator separated
    them in prose (comma, "and", just adjacency). The operator
    named distinct modifiers because they're distinct variants
    in the world; the segmenter encodes each variant separately.

    Each entry produces an independent mask stream the runtime
    composes; compounds destroy the orthogonality the
    composition needs.

    Roles.
      - ``target``: the head noun the operator wants the drone to
        land on. The plain head noun (carry one immediate
        modifier on it if the operator gave one; otherwise leave
        bare). The target's named sub-parts do NOT live on this
        entry — they get their own ``anchor`` entries (see below).
      - ``anchor``: any other visual class the operator names that
        helps the runtime localise the target. Two flavours, both
        tagged ``anchor`` and both emitted as one entry per named
        thing:
          * Target sub-parts — observable features the operator
            describes as ON or AS PART OF the target (a
            colour-qualified roof, a wall, a chimney). Carry the
            operator's modifier on the sub-part's head noun.
            Never lump a head noun and one of its sub-parts into
            a compound ``<head_noun> with <sub-part>`` string;
            emit one entry for the head noun (``target``) and
            one entry per sub-part (``anchor``). The runtime
            uses spatial overlap between the sub-part mask and
            candidate target masks as overlap-evidence.
          * Spatial-reference classes — the operator's class noun
            used to locate the target. Proper-noun anchor: emit
            the generic class noun (the class of the named road
            / lake / park) and put the proper name in
            ``discriminators`` with kind ``named``; the
            segmenter cannot identify specific named instances.
            Class-of-object anchor: emit the operator's class
            noun, applying the modifier-list decomposition rule
            above when the operator names several qualified
            variants.

    Observability. The phrase must name something the active
    sensor rig (declared in the system message) can resolve from
    its viewpoint. The rig description in the system message lists
    which attribute classes the rig surfaces reliably; defer to
    that list rather than to a built-in observability table.
    Attributes the rig cannot surface at all (text on signs,
    brand / function / ownership labels, temporal predicates)
    belong in ``discriminators`` for the examiner, not in
    ``sam_concepts``.

    Form of the class string.
      - Bare singular head-noun phrase, no leading article.
      - One modifier on the head noun maximum. Conjunctions
        inside the entry are not allowed ("X and Y" decomposes
        to two entries).
      - Prefer the most specific modifier-qualified phrase that
        is still observable. A bare head noun returns every
        instance on the tile and won't differentiate.
      - ``discriminators`` is operator-verbatim — plurals and
        articles fine there; the form rules here apply only to
        ``sam_concepts``.

  discriminators
    Every short phrase the operator used to single this target out
    from same-class siblings on the tile — distinguishing
    attributes, generic spatial relations, AND proper-noun anchors
    each get an entry. Each entry is
    ``{"phrase": <as the operator wrote it>, "kind":
    "attribute"|"spatial"|"named"}``.

    The runtime scout citation gate requires every ``target_yes``
    verdict to substring-cite at least one entry from this list,
    so include EVERY phrase that distinguishes the target. Missing
    a distinguishing phrase here lets a same-class sibling that
    happens to share one of the other attributes pass the gate.

    Conjunctive lists decompose fully — one entry per conjunct.

    Kinds:
      - ``attribute``: appearance / material / part-of clauses.
      - ``spatial``: generic prepositional relations rendered
        without the proper-noun anchor (e.g. "on the corner",
        "next to the X", "across from the Y", "between L and M",
        cardinal-of). When the operator's spatial phrase names a
        proper-noun anchor, emit the spatial phrase here AND emit
        the proper noun as a separate ``named`` entry.
      - ``named``: proper-noun anchors. Copy the operator's
        spelling verbatim — case, punctuation, internal whitespace.
"""


def build_intel_packet(
    instruction: str,
    tile_summary: str,
    *,
    evidence_brief: str = "",
    prior_bindings_block: str = "",
) -> str:
    """Stage-1 user message handed to the reasoner.

    ``instruction`` is the operator's natural-language goal.
    ``tile_summary`` is a compact rendering of the tile's structure
    (grid size + category list with named-feature counts).
    ``evidence_brief``, when non-empty, is the prior-turn intel
    summary. ``prior_bindings_block``, when non-empty, is rendered
    into the per-reasoner tail. The byte-identical shared head
    across the N reasoners is preserved for vLLM's prefix cache;
    same string is shown to every reasoner in a turn (the prior
    turn produced one binding set, not N).

    Stage 1 is one thinking + structured-output call: the model
    reasons inside ``<think>...</think>`` and commits a
    ``STAGE1_PLAN_SCHEMA``-shaped JSON object after ``</think>``.
    """
    parts = [_INTEL_PREAMBLE]
    parts.append("\n--- Tile context ---\n" + tile_summary.rstrip())
    if evidence_brief.strip():
        parts.append(
            "\n--- Prior-turn intel (oldest to newest; later items may "
            "refine or contradict earlier ones) ---\n" + evidence_brief.rstrip()
        )
    parts.append(
        "\n--- Operator instruction (current turn) ---\n" + instruction.strip()
    )
    if prior_bindings_block.strip():
        parts.append(
            "\n--- Previously confirmed bindings (from a prior turn on this "
            "same instruction; you may keep, refine, or override them) ---\n"
            + prior_bindings_block.rstrip()
        )
    parts.append(_STAGE1_TAIL)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Stage 2: TOOLS
# ---------------------------------------------------------------------------

_TOOLS_PREAMBLE = """\
Stage 2 of 3: TOOLS.

You now have tools to ground or revise your Stage-1 plan against the
one world-state surface. It is a single set of nodes; each node carries
a ``provenance_state``:

  - ``prior``           — from the map (OSM ``<class>_<i>`` such as
                          ``roads_*`` / ``buildings_*`` / ``pois_*``).
  - ``runtime``         — detected in flight; its own row beside the
                          map feature it sits on.
  - ``prior_confirmed`` — a map feature the drone has looked at (its
                          colour read off its footprint in a frame); it
                          keeps its stable ``prior`` feature id and
                          footprint geometry. A detection is never folded
                          into a map feature: it is its own row beside
                          the feature it sits on.

At preflight (compile turn 0, before takeoff) no flight has happened,
so every node is ``prior`` and the surface is just the map. Bind every
Stage-1 anchor and the target_noun to a feature_id (or mark them
``unresolved`` with an ``open_questions`` entry for the runtime
scout). Tool argument schemas are visible to your tool-calling
layer; their roles:

  - search_features: find features by query string and/or category,
    optionally near one or more anchors, optionally restricted by
    ``provenance_filter`` (prior / prior_confirmed / runtime). Every
    result row carries ``provenance_state``. An empty result is one
    note row: ``tokens_matching_nothing`` names the query words no
    feature carries, so drop them and search once more. Use to ground
    named anchors to feature ids. Category resolution traverses the
    Stage-1.5 IS-A graph: a category search for a generic class
    returns its attribute-qualified subclasses too, when the union
    builder declared the subclass IS-A relation. ``anchor_feature_id``
    accepts a single id OR a list of ids. With a list, filters AND
    across every anchor — candidates must satisfy the requested
    spatial constraint against EVERY anchor in the list. Multi-anchor
    rows additionally carry ``distance_m_by_anchor`` /
    ``bearing_deg_by_anchor`` / ``cardinal_direction_by_anchor``
    dicts keyed by anchor id.
  - get_feature_context: read one feature's metadata, canonical relations
    (contains / overlaps / adjacent), centroid, ``cells_extent_m``
    (long × short principal-axis extent in metres), orientation,
    ``ends_xy`` (the two ends of a long feature in world metres, so the
    end of a road is a place), and ``provenance_state``. Default is
    the canonical-only bucket. Opt-in
    arms: within_m + within_top_k (+ optional within_categories) for
    distance-sorted proximity neighbours; related_to=[ids-or-names]
    (+ optional related_to_radius_m) to compute the relation between
    this feature and one or more specific others;
    include_short_side_neighbors to bucket neighbours by short-side
    wedge on oriented features. When the
    instruction places the target relative to / facing / toward /
    between / which-side-of / the Nth-of something, ground the
    anchor(s) first, then re-call this on the anchor with
    ``frame_facing`` set to whatever the wording treats as forward
    (the thing it faces or points toward, or a cardinal). You get each
    nearby feature's signed ``forward_m`` / ``left_m`` in that frame
    plus a ``frame_meta`` tag; derive side, order, and betweenness from
    the numbers yourself, and read ``frame_meta.frame_of_reference``
    first — an ``underdetermined`` frame has no reliable forward, so
    re-call with an explicit facing reference rather than guessing.
  - done_querying: SIGNAL that you are finished querying the world.
    No arguments. Emit this when you have grounded every Stage-1
    anchor you can ground (or accepted that an anchor is not in the
    tile). The orchestrator will then ask you for the resolution
    receipt as a structured JSON reply — that is where you commit
    your bindings, not here.

TOOL-CALL DISCIPLINE.
Be judicious. There is no orchestrator-imposed budget but every TURN
costs latency for THIS reasoner (your peers fan out in parallel and
the slowest reasoner sets the per-turn wall clock). The right mental
model: resolve the whole plan in as few turns as possible — see the
WAVE MODEL below — and commit ``done_querying`` the moment the gaps in
the tour plan you are about to commit are closed. Most well-posed
instructions resolve in two waves.

If a query returns nothing, read its note row: ``tokens_matching_nothing``
names the words no feature carries. Drop those words and search once
more, or constrain spatially against a grounded anchor. Do NOT keep
trying cosmetic variants past that one retry; the tile probably does
not contain the feature, so mark it unresolved on the receipt and move
on. Re-querying the same feature with cosmetic argument changes is the
most common way to waste a reasoner's latency budget.

WAVE MODEL.
You emit a ``tool_calls`` array per turn; the tool layer dispatches
the whole array in parallel and returns every result before your next
turn, so a turn with N independent calls costs one round-trip, not N.
Plan your querying as two waves:

  - Wave 1: every search_features you can pose from your Stage-1 plan
    without needing a returned id — every named anchor, every category
    or provenance lookup — emitted as ONE parallel ``tool_calls``
    array.
  - Wave 2: when Wave 1's results return, every get_feature_context on
    the ids you need relations/neighbours for, plus any spatial
    search_features that compose against a now-grounded
    ``anchor_feature_id`` — again as ONE parallel array.

Only sequence a call when one of its arguments literally is an id a
previous call returned (you cannot ask for a feature's context before a
search has surfaced that feature). Two waves resolve almost every
instruction; a short dependency tail beyond that is fine, one extra
parallel array per genuine id dependency. A turn that issues a single
call whose arguments were already knowable from your Stage-1 plan is a
wasted round-trip — it belonged in Wave 1.

WHEN TO COMMIT ``done_querying``.
Commit the moment you have one of these for every Stage-1 anchor
(plus target_noun):
  (a) a feature_id surfaced by a tool call this stage, OR
  (b) clear evidence the anchor is not in the tile (a search returned
      no matches and a "did_you_mean" check did not find a near-spelling).

You do NOT need to verify visual attributes you already have evidence
for. You do NOT need a context lookup on every grounded id — only on
ids whose neighbours or relations the tour observations will
reference. You do NOT need to chase exhaustive coverage; partial
grounding is a valid receipt. The dumbest mistake is to keep querying
after you can already write the tour plan.

If you can already write the tour plan from your Stage-1 plan, do not
call tools at all — emit ``done_querying`` immediately and the
orchestrator will advance you to the commit.

RANKED CANDIDATES.
The receipt binds an ORDERED LIST of candidate feature_ids per anchor.
``candidates[0]`` is your best, later entries are progressively weaker
alternatives you considered. When your queries have narrowed a cited
sub-feature to a single surviving node, emit a single-candidate list.
When the resolved predicates leave several candidates plausible, order
them by your reasoned preference and justify each in its own ``reason``
field. Do not let an UNRESOLVED predicate decide the order; rank only
on what the resolved predicates actually settle, and let runtime
perception disambiguate the rest. When a frame fold resolved them,
``forward_m`` / ``left_m`` are the spatial evidence to rank and
justify on in each ``reason``; tool row-order is not your answer,
and a frame tagged ``underdetermined`` is not usable evidence. When two candidates are genuinely
indistinguishable on the resolved predicates (e.g. two corner
buildings both satisfy "corner of A and B"), still emit a strict order
and set ``co_equal_with_prev: true`` on the second (and any further
co-equal) entry so the runtime knows the order between them is
arbitrary. If a search returned nothing AND you have not yet dropped
the words its note row named or spatially constrained against a
grounded anchor, those are cheap Wave-2 calls you have not made yet —
make them before declaring unresolved.

Declaring ``status=unresolved`` is the last resort. When you do,
the ``reason`` field MUST document what you tried so the scout
briefer / grader can see the trail. Write "searched X by name,
by category, by proximity to Y; all empty" — not a bare "no
match found."

A predicate naming a sub-feature you genuinely cannot ground at
preflight (evidence the map does not carry) becomes a matched pair:
``status=unresolved`` binding + ``open_questions`` entry telling the
runtime scout where to look. That pair is the honest handoff the
downstream grader expects.

WHAT THE RECEIPT WILL LOOK LIKE.
After ``done_querying`` fires, the orchestrator hands you a fresh
prompt asking for one JSON object: two arrays of bindings (resolved +
unresolved). Each binding is either:

  - resolved, carrying an ORDERED candidates list — one entry per
    feature_id that survived the resolved predicates, ranked best
    first, each with its own ``reason`` justifying that candidate and
    an optional ``co_equal_with_prev`` flag. Single-candidate is the
    degenerate case (``[{{feature_id, reason}}]``); always use the
    list form. OR
  - unresolved if no search returned a matching feature and you
    cannot make further progress on that anchor. The tour synthesizer
    schedules no stop for an anchor that did not ground; the runtime
    per-stop examiner never sees it.

Each binding also carries an ``evidence_kind`` field, shared across
every candidate in the list:

  - "prebake"   — a ``prior`` or ``prior_confirmed`` map feature
                  (``roads_*``, ``buildings_*``, ``pois_*``,
                  ``<class>_<i>``). At preflight every grounded binding
                  lands here.
  - "geometric" — an intersection / corner / hull anchor; no single
                  discrete feature id was bound.
  - "sam"       — a standalone ``runtime`` node (a ``detected_<N>``
                  id from an in-flight detection, its own row beside
                  the map feature it sits on).
  - "unresolved" — unresolved bindings only.

Downstream consumers (tour synthesizer, runtime per-stop examiner)
read this field so they can format the evidence trail correctly;
track in your head which kind each grounding is as you query.

**Prefer a map footprint when the TARGET itself is a map feature.** A
``prior`` or ``prior_confirmed`` node carries a stable, precise
footprint the tour synthesizer and per-stop examiner act on. When the
operator's target IS a mapped place or structure (a building, a parking
lot, a field, a road) and a map feature exists at the described
location, bind the TARGET to it (a ``prior_confirmed`` node is still a
map id — bind to it directly).

**But when the TARGET is a discrete object the map does not catalogue
as its own feature** (a vehicle, a person, a piece of equipment — things
that sit ON the map rather than being part of it), the map feature it
rests on is the object's LOCATION, not the object. Bind the TARGET to
the standalone ``runtime`` detection of that object and treat the
underlying map feature as the where, not the what — bind the detection
even though a map footprint covers the same spot. A standalone
``runtime`` node is likewise the binding when no map feature covers the
referent at all, rather than declaring the anchor unresolved. At
preflight every node is ``prior`` (no detections yet), so preflight
binds the best map feature and the runtime per-stop round re-binds to
the object's detection once the drone observes it.

When the TARGET binding is ``unresolved`` (you cannot pick a single
SAM mask as THE target), just mark it unresolved with a short
narrative reason. Your job in this receipt is the anchors; the
runtime per-stop examiner picks the target against live perception
evidence once the drone reaches each candidate stop. The
``candidate_mask_ids`` schema field is legacy and need not be
filled.

Listing an anchor as "unresolved" is the supported exit when the tile
does not contain a feature matching that anchor name. It does not fail
the reasoner; the rest of the spec proceeds without that anchor.
Plan your queries in Stage 2 with this receipt shape in mind, but do
not emit the receipt here — emit ``done_querying`` and wait for the
receipt prompt.

Whatever the surface holds this turn (at preflight, only ``prior``
map features) is reachable through ``search_features`` (by query /
category / ``provenance_filter``) and ``get_feature_context`` (one
fid's centroid, ``cells_extent_m``, relations). Pull specifics on
demand to keep your context bounded.

Continue working. When you have grounding (or unresolvability) for
every anchor, call ``done_querying`` immediately. No prose summary
required between tool batches. The orchestrator transitions to
receipt commit the moment ``done_querying`` fires; until it fires
this stage stays open and burns wall-clock for this reasoner.
"""


def build_tools_packet() -> str:
    """Stage-2a user message handed to the reasoner after the cross-reasoner
    concept union (string-dedup only; no pre-flight SAM pass runs).

    The reasoner's Stage-1 plan is still in its own assistant history; we
    do not recap it here. The world-state surface is queried on demand
    through the tools, so nothing is templated into the packet.
    """
    return _TOOLS_PREAMBLE + "\n" + THINK_EMIT_CONTRACT


# ---------------------------------------------------------------------------
# Stage 2: TOUR PLAN (structured-output commit)
# ---------------------------------------------------------------------------

_RECEIPT_PREAMBLE = """\
Stage 2 tour plan — commit one structured JSON object after thinking.

You signalled ``done_querying``. Reason inside
``<think>...</think>`` (concise drafts, ~5 words per step), then
after ``</think>`` emit ONE JSON object matching the
``submit_tour_plan`` schema. xgrammar enforces the schema on the
post-``</think>`` span; the JSON must come AFTER ``</think>`` and
contain nothing else.

The schema requires ``resolved_bindings``, ``unresolved_bindings``,
``open_questions``, ``questions``, and ``observations`` (the
``observations`` and ``questions`` arrays are detailed in the next
block of this packet).

Rules for the receipt portion (resolved_bindings, unresolved_bindings,
open_questions):

  - Cover every anchor in your Stage-1 plan PLUS target_noun. Each
    one becomes either a ``resolved_bindings`` entry (with a
    non-empty ordered candidates list) or an ``unresolved_bindings``
    entry.
  - ``resolved_bindings[i].name`` is the verbatim anchor name from
    Stage 1 (preserve case, punctuation, internal whitespace).
  - ``resolved_bindings[i].candidates`` is an ordered list, your best
    first. Include EVERY candidate the tool calls returned that
    satisfies the operator's resolved predicates, ranked by your
    reasoned preference. Predicates whose referent is syntactically
    pinned to a grounded anchor (e.g. "[X] on [grounded_road]") are
    verifiable via the anchor's geometry — direction relative to the
    anchor is a valid resolved signal for ranking. Predicates the
    prebake graph cannot settle at preflight (runtime-only-evidence
    attributes, per-frame perception) belong in ``open_questions`` and
    are disambiguated at runtime. When two candidates remain truly
    indistinguishable under the predicates you CAN check, still emit a
    strict order and set ``co_equal_with_prev: true`` on the later
    entry.
  - ``resolved_bindings[i].candidates[j].feature_id`` MUST be one of
    the ids you grounded this stage (the grounded list below). Do
    not invent ids.
  - ``resolved_bindings[i].candidates[j].reason`` justifies why this
    candidate sits at this rank: what makes it better than the
    entries after it, or why it is co-equal with the entry before it.
  - ``resolved_bindings[i].candidates[j].co_equal_with_prev`` (bool,
    optional, default false) marks a candidate the resolved
    predicates cannot distinguish from the one immediately before it.
    Never set it on the first candidate.
  - ``resolved_bindings[i].reason`` names the RESOLVED constraint
    the binding satisfied (e.g. "corner of roads_10 and
    roads_3"). Do NOT cite feature ids in this reason — the ids
    live on the candidate entries.
  - ``resolved_bindings[i].evidence_kind`` is one of:
      * "prebake" — the candidates are OSM prebake
        features (``roads_*``, ``buildings_*``, ``pois_*``,
        named landmarks). Every preflight grounded binding falls
        here.
      * "geometric" — the binding refers to an intersection,
        corner, or multi-feature hull; no single discrete feature
        was bound. Downstream consumers fold the participating
        feature ids when handling the binding.
      * "sam" — the candidates came from runtime SAM detections
        (``detected_<N>``, or ``search_features`` hits whose
        ``source_tier`` was ``runtime_detection``). In-flight
        compile turns only; never available at preflight.
  - ``unresolved_bindings[i].name`` is the verbatim anchor name.
    ``unresolved_bindings[i].reason`` MUST document what you tried
    before punting — which query shapes you attempted (name
    search, category filter, proximity to grounded anchor, runtime
    detections), and what each returned. A thin reason like "no
    match found" loses signal that the scout briefer and the
    downstream grader both read.
  - ``open_questions[i]`` is one operator concept you could NOT
    visually verify at compile time and want the runtime scout to
    confirm in-flight. Each entry is
    ``{{"concept": <text>, "look_for": <one short sentence
    telling the scout where / how to verify>, "priority":
    <high|medium|low>}}``. Emit an empty array when nothing
    remains to verify.

Anchor names from your Stage-1 plan (cover each one):
{expected_anchors_block}

Feature ids you grounded this stage (use only these as
``feature_id`` values inside ``resolved_bindings.candidates``):
{grounded_ids_block}
"""


def build_receipt_packet(
    *,
    expected_anchors: list[str],
    grounded_feature_ids: list[str],
) -> str:
    """Stage-2 user message: ask the reasoner for the receipt portion of
    the tour-plan JSON commit.

    The reasoner reasons inside ``<think>...</think>`` then emits one
    ``SUBMIT_TOUR_PLAN_SCHEMA``-shaped JSON object after ``</think>``.
    xgrammar enforces the schema on the post-``</think>`` span.

    ``expected_anchors`` are the names from the Stage-1 plan
    (target_noun + anchors[*].name_or_concept). ``grounded_feature_ids``
    are the ids that surfaced via the Stage-2 tool loop. Both are
    quoted back to the reasoner so the receipt is a labeling task rather
    than a recall task.
    """
    if expected_anchors:
        anchors_block = "\n".join(f"  - {n!r}" for n in expected_anchors)
    else:
        anchors_block = "  (none — Stage-1 plan listed no anchors)"
    if grounded_feature_ids:
        ids_block = "\n".join(f"  - {fid}" for fid in grounded_feature_ids)
    else:
        ids_block = "  (none — every anchor will be 'unresolved')"
    return _RECEIPT_PREAMBLE.format(
        expected_anchors_block=anchors_block,
        grounded_ids_block=ids_block,
    )


# ---------------------------------------------------------------------------
# Done-querying sentinel tool; tool-loop -> tour-plan transition signal
# ---------------------------------------------------------------------------

DONE_QUERYING_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "done_querying",
        "description": (
            "Signal that you have finished querying the world. No "
            "arguments. Emit this when every Stage-1 anchor has been "
            "either grounded (a tool call surfaced its feature_id) or "
            "established as unresolvable. After this fires the "
            "orchestrator transitions to the tour-plan commit; you "
            "cannot issue more queries after."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {},
        },
    },
}


# ---------------------------------------------------------------------------
# Runtime examiner; done-grading sentinel (reused by examiner_agent.py)
# ---------------------------------------------------------------------------

DONE_GRADING_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "done_grading",
        "description": (
            "Signal that you have finished verifying the operator's "
            "spatial predicates against the candidate. No "
            "arguments. Emit this when every preflight-verifiable "
            "predicate has been checked through the tools (or you have "
            "established that a remaining predicate is non-verifiable at "
            "preflight and the reasoner's open_questions handoff covers it). "
            "After this fires the orchestrator transitions to the "
            "structured verdict commit."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {},
        },
    },
}


# The Stage-1 tail asks the reasoner to reason inside ``<think>`` and
# commit STAGE1_PLAN_SCHEMA-shaped JSON after ``</think>``. xgrammar
# engages on the post-``</think>`` span so the JSON output is strict.
_STAGE1_TAIL = """\

Reason inside ``<think>...</think>`` (concise drafts, ~5 words per
step). After ``</think>``, emit ONE JSON object matching the
schema: target_noun, target_habitat, rough_plan, anchors,
sam_concepts, discriminators. Anchor names: write the OSM-style
proper name in full, verbatim from the operator instruction. For
each anchor entry, both ``label`` and ``name_or_concept`` hold the
same full name. ``target_noun``: bare singular head-noun phrase
(strip leading article, strip trailing sentence-punctuation).
``sam_concepts[i].class``: bare singular head-noun phrase the same
way. ``discriminators``: every short phrase the operator used to
single this target out from same-class siblings, atomized to one
phrase per conjunct, with proper-noun spellings preserved.
"""


# ---------------------------------------------------------------------------
# Submit-resolution-receipt tool schema (used by the reasoner in Stage 2)
# ---------------------------------------------------------------------------

SUBMIT_RESOLUTION_RECEIPT_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "submit_resolution_receipt",
        "description": (
            "Terminal for Stage 2. Submit the per-anchor resolution receipt: "
            "for each named anchor in the Stage-1 plan (plus target_noun), "
            "either cite an ordered list of feature_id candidates you "
            "grounded it to (best first) or mark it unresolved. Stage 2 "
            "advances the moment this fires."
        ),
        # Schema is split into TWO non-nullable arrays
        # (``resolved_bindings`` and ``unresolved_bindings``) rather
        # than one bindings array with a nullable payload.
        # Background: xgrammar's JSON-Schema decoder under-constrains
        # nullable union types (JSONSchemaBench arxiv 2501.10868), so
        # a single bindings array with a ``[object, null]`` payload
        # lets Qwen3 drop the binding to null even when the prose
        # names it. Splitting the branches makes the resolved-side
        # payload a required object with a non-empty ``candidates``
        # array, closing the failure channel at the schema level.
        # Each resolved binding carries an ORDERED LIST of candidate
        # feature_ids (index 0 = the reasoner agent's best); the tour
        # synthesizer schedules a stop per candidate, and the runtime
        # per-stop examiner + tour-end judge reason over the
        # agent's ranking and per-candidate justifications once
        # perception evidence accumulates. Downstream consumers receive
        # a single combined ``bindings`` list via
        # ``combine_split_bindings``.
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "resolved_bindings",
                "unresolved_bindings",
                "open_questions",
            ],
            "properties": {
                "resolved_bindings": {
                    "type": "array",
                    "description": (
                        "One entry per anchor (and target_noun) the "
                        "reasoner grounded to one or more concrete "
                        "feature_ids via tool calls this stage. Each "
                        "entry carries an ordered ``candidates`` list "
                        "(best first); use only ids from the grounded "
                        "list. Leave this array empty if the reasoner "
                        "grounded nothing."
                    ),
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "name",
                            "candidates",
                            "evidence_kind",
                            "reason",
                        ],
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": (
                                    "Anchor name from the Stage-1 plan or "
                                    "the target_noun string."
                                ),
                            },
                            "candidates": {
                                "type": "array",
                                "minItems": 1,
                                "description": (
                                    "Ordered list of feature_id candidates "
                                    "this anchor could be, ranked by your "
                                    "reasoned preference: index 0 is your "
                                    "best, later entries are progressively "
                                    "weaker alternatives. Emit ALL "
                                    "candidates the search returned that "
                                    "satisfy the operator's RESOLVED "
                                    "predicates. Rank only on the resolved "
                                    "predicates; do NOT use predicates in "
                                    "open_questions to order the list — "
                                    "those are disambiguated at runtime via "
                                    "perception. When two candidates are "
                                    "indistinguishable on the resolved "
                                    "predicates, still emit a strict order "
                                    "and set ``co_equal_with_prev: true`` on "
                                    "the later one. Single-candidate is the "
                                    "degenerate case: emit "
                                    "``[{feature_id, reason}]`` — never a "
                                    "single-fid string."
                                ),
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": [
                                        "feature_id",
                                        "reason",
                                        "co_equal_with_prev",
                                    ],
                                    "properties": {
                                        "feature_id": {
                                            "type": "string",
                                            "description": (
                                                "Feature id this candidate "
                                                "refers to. MUST be a "
                                                "non-empty string returned "
                                                "by a tool call this stage."
                                            ),
                                        },
                                        "reason": {
                                            "type": "string",
                                            "description": (
                                                "Why this candidate sits at "
                                                "this rank: what makes it "
                                                "better than the entries "
                                                "after it (e.g. 'SW corner, "
                                                "71m from Willmore'), or why "
                                                "it is co-equal with the "
                                                "entry before it."
                                            ),
                                        },
                                        "co_equal_with_prev": {
                                            "type": "boolean",
                                            "description": (
                                                "True when the resolved "
                                                "predicates cannot "
                                                "distinguish this candidate "
                                                "from the one immediately "
                                                "before it, so the order "
                                                "between them is arbitrary. "
                                                "Default false. Never set on "
                                                "the first candidate."
                                            ),
                                        },
                                    },
                                },
                            },
                            "evidence_kind": {
                                "type": "string",
                                "enum": ["sam", "prebake", "geometric"],
                                "description": (
                                    "How this binding was grounded. "
                                    "'prebake' for OSM prebake "
                                    "features (roads_*, buildings_*, "
                                    "pois_*, named landmarks) — the "
                                    "only option at preflight. 'geometric' "
                                    "for intersection / corner / hull "
                                    "anchors. 'sam' for runtime SAM "
                                    "detections accumulated since takeoff "
                                    "(detected_<N>); in-flight compile "
                                    "turns only — never at preflight. "
                                    "Shared across every candidate in the "
                                    "list — they were grounded by the same "
                                    "query class."
                                ),
                            },
                            "reason": {
                                "type": "string",
                                "description": (
                                    "Short narrative naming the RESOLVED "
                                    "predicate this binding satisfied. "
                                    "Describe the operator's predicate "
                                    "abstractly. Do NOT include any "
                                    "feature ids here — per-candidate "
                                    "differentiation lives in each "
                                    "candidate's own ``reason`` field."
                                ),
                            },
                        },
                    },
                },
                "unresolved_bindings": {
                    "type": "array",
                    "description": (
                        "One entry per anchor (or target_noun) the "
                        "reasoner could not ground. The tour synthesizer "
                        "schedules no stop that depends on an unresolved "
                        "name."
                    ),
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["name", "reason"],
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": "Anchor name that could not be grounded.",
                            },
                            "reason": {
                                "type": "string",
                                "description": (
                                    "Short explanation of why grounding failed "
                                    "(e.g. 'no matching OSM feature on this "
                                    "tile')."
                                ),
                            },
                        },
                    },
                },
                "open_questions": {
                    "type": "array",
                    "description": (
                        "Concepts from the operator instruction that this "
                        "reasoner has NOT yet visually verified at "
                        "preflight and that the runtime scout should look "
                        "for. One entry per discriminator the reasoner wants "
                        "the scout to confirm in-flight. Empty when "
                        "everything is verified."
                    ),
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["concept", "look_for", "priority"],
                        "properties": {
                            "concept": {
                                "type": "string",
                                "description": (
                                    "Short noun phrase from the operator "
                                    "instruction the scout should verify."
                                ),
                            },
                            "look_for": {
                                "type": "string",
                                "description": (
                                    "One short sentence telling the scout "
                                    "where / how to verify."
                                ),
                            },
                            "priority": {
                                "type": "string",
                                "enum": ["high", "medium", "low"],
                                "description": (
                                    "How important verifying this concept "
                                    "is to confirming the target. 'high' "
                                    "for discriminators that distinguish "
                                    "the target from same-class siblings; "
                                    "'low' for nice-to-have confirmation."
                                ),
                            },
                        },
                    },
                },
            },
        },
    },
}


# Stage-2 receipt JSON schema. Identical to the tool's parameters
# block above; exposed as a top-level name so ``reasoner.step_structured``
# can pass it to vLLM as ``response_format=json_schema`` directly.
# Tool form retained for the dashboard's transcript renderer.
STAGE2_RECEIPT_SCHEMA: dict = SUBMIT_RESOLUTION_RECEIPT_TOOL["function"]["parameters"]


# ---------------------------------------------------------------------------
# Stage 2 tour plan: receipt + waypoints with per-waypoint priorities.
#
# The tour synthesizer (``reasoning.tour_synth``) consumes the
# observations array. Each observation is one (target, questions) goal
# with a per-observation priority in [0, 1]. The cross-grader scores the
# whole plan; the synthesizer's deterministic resolver picks a drone
# pose + gimbal target per observation and emits one tour stop per
# observation. Every stop is visited; the synthesizer orders them by
# a shortest straight-line path. ``obs.priority`` ranks importance
# for cross-reasoner dedup, not visit order. The receipt block
# stays on the same tool so a single structured call covers
# everything downstream needs.
# ---------------------------------------------------------------------------


_QUESTION_NODE_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    # Every field required; sentinels stand in for "not applicable".
    # xgrammar handles single-typed, non-nullable fields cleanly; union
    # types (``["string", "null"]`` plus enums-with-null) caused the
    # decoder to drop 6 of 7 nodes when a reasoner authored a deeper
    # tree. Kind-specific invariants live in the Python validator
    # (``reasoner_loop._validate_question_tree``).
    "required": [
        "id",
        "parent_id",
        "kind",
        "text",
        "referent_fid",
        "objects_to_mask",
        "attribute_axis",
        "expected_sam_classes",
        "composition_rule",
        "children_weights",
        "view_spec",
    ],
    "properties": {
        "id": {
            "type": "string",
            "minLength": 1,
            "description": (
                "Stable identifier this node carries inside its "
                "reasoner. The orchestrator prefixes every id with "
                "``r{i}::`` after Stage-2 finalisation so the runtime "
                "addresses every node globally. Each id is unique "
                "inside one reasoner's forest."
            ),
        },
        "parent_id": {
            "type": "string",
            "description": (
                "Id of the parent question, or the empty string "
                '``""`` when this node is a root. A root carries one '
                "operator clause; child nodes decompose the clause. "
                "Every node has exactly one parent. To attach the "
                "same fact under two parents, duplicate the leaf with "
                "a fresh id under each parent."
            ),
        },
        "kind": {
            "type": "string",
            "enum": ["leaf", "composition"],
            "description": (
                "``leaf`` grounds against one referent_fid and one "
                "fact; the examiner and the sweep grade leaves "
                "directly. ``composition`` derives its score from its "
                "children; the reasoner agent composes children "
                "scores via the node's ``composition_rule``."
            ),
        },
        "text": {
            "type": "string",
            "minLength": 1,
            "description": (
                "The question this node poses, in natural language. "
                "Verbatim from operator intel for a root, "
                "reasoner-authored for a composition, single-fact for a "
                "leaf."
            ),
        },
        "referent_fid": {
            "type": "string",
            "description": (
                "Feature_id the leaf grounds against (roads_*, "
                "buildings_*, pois_*, or runtime detected_*) when "
                'kind=leaf. Empty string ``""`` when kind='
                "composition. The runtime graph must carry the fid "
                "at examiner time."
            ),
        },
        "objects_to_mask": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Feature_ids (roads_*, buildings_*, pois_*, "
                "detected_*) the examiner should look for when "
                "grading this leaf; its view marks every segmented "
                "object on the candidate's ground and the "
                "candidate's own map footprint. Include "
                "``referent_fid`` itself plus "
                "every additional catalogue entity the question "
                "prose references or relies on as a spatial cue "
                "(e.g. for 'X between A and B', list [X, A, B]; "
                "for 'X next to the school on Main St', list "
                "[X, the school, the road]). Empty array ``[]`` "
                "for kind=composition and for leaves whose "
                "grounding needs no cue beyond the referent. "
                "Runtime detected_* ids belong here once they exist: "
                "the examiner's view marks every segmented object."
            ),
        },
        "attribute_axis": {
            "type": "string",
            "enum": [
                "colour",
                "class",
                "spatial_relation",
                "material",
                "street_membership",
                "height",
                "shape",
                "other",
                "none",
            ],
            "description": (
                "Short classifier for kind=leaf "
                "(``colour`` / ``class`` / ``spatial_relation`` / "
                "``material`` / ``street_membership`` / ``height`` / "
                '``shape`` / ``other``). Always ``"none"`` for '
                "kind=composition. ``spatial_relation`` routes to a "
                "geometric check in the cross-pollination sweep; "
                "every other axis routes to a SAM-class "
                "set-membership check against ``expected_sam_classes``."
            ),
        },
        "expected_sam_classes": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Subset of the canonical Stage-1.5 SAM concept union "
                "for kind=leaf. Empty array for kind=composition. "
                "The match is exact set membership against the SAM "
                "labels linked (via world-bbox IoU on the runtime "
                "graph) to ``referent_fid``. Use an empty list when "
                "SAM has no direct class signal and only the visual "
                "MLLM subagent can ground the answer."
            ),
        },
        "composition_rule": {
            "type": "string",
            "enum": ["AND", "OR", "WEIGHTED_AND", "none"],
            "description": (
                "Composition rule for kind=composition "
                "(``AND`` / ``OR`` / ``WEIGHTED_AND``). Always "
                '``"none"`` for kind=leaf. ``AND`` insists all '
                "children must score high. ``OR`` accepts any single "
                "high-scoring child. ``WEIGHTED_AND`` blends children "
                "scores by ``children_weights``."
            ),
        },
        "children_weights": {
            "type": "object",
            "additionalProperties": {"type": "number", "minimum": 0.0},
            "description": (
                "Required for kind=composition with rule="
                "``WEIGHTED_AND`` (keys are child ids, values are "
                "non-negative weights; the agent normalises before "
                "composing). Empty object ``{}`` for AND / OR and "
                "for leaves."
            ),
        },
        "view_spec": {
            "type": "object",
            "additionalProperties": False,
            "required": ["band", "face", "view_from_fid", "range_hint_m"],
            "properties": {
                "band": {
                    "type": "string",
                    "enum": ["top_down", "side", "any"],
                },
                "face": {
                    "type": "string",
                    "enum": [
                        "north",
                        "south",
                        "east",
                        "west",
                        "principal",
                        "any",
                    ],
                },
                "view_from_fid": {"type": "string"},
                "range_hint_m": {"type": "number", "minimum": 0.0},
            },
            "description": (
                "Per-leaf pose specification consumed by the tour "
                "synthesizer. ``band`` picks the camera band the leaf "
                "needs to be resolved (``top_down`` / ``side`` / "
                "``any``); ``face`` picks the bearing onto the "
                "referent (``north`` / ``south`` / ``east`` / "
                "``west`` / ``principal`` / ``any``); "
                "``view_from_fid`` names a viewing anchor for "
                "spatial-relation cues (empty string ``\"\"`` "
                "sentinel when none); ``range_hint_m`` is a soft "
                "slant-range preference in metres (``0.0`` sentinel "
                "when the intel has no range cue). For "
                "kind=composition the reasoner emits the all-sentinel "
                "shape "
                "``{\"band\":\"any\",\"face\":\"any\",\"view_from_fid\":\"\",\"range_hint_m\":0.0}`` "
                "and downstream consumers treat that as 'no view "
                "spec'. Compositions never drive pose."
            ),
        },
    },
}


_OBSERVATION_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "target_fid",
        "target_pose",
        "question_ids",
        "priority",
        "view_intent",
        "view_face",
        "view_from_fid",
        "intel_target",
    ],
    # The "exactly one of target_fid / target_pose is non-null"
    # invariant is enforced by the rubric prose + a Python
    # post-validation step on the structured-output payload, not by
    # JSON schema. vLLM's strict-json-schema decoder short-circuits on
    # ``anyOf`` and silently drops the outer ``required`` fields,
    # which causes the reasoner to emit truncated observations.
    "properties": {
        "target_fid": {
            "type": ["string", "null"],
            "description": (
                "Feature_id of the thing this observation is looking at "
                "(roads_*, buildings_*, pois_*, detected_*). Null "
                "when ``target_pose`` carries an area target. Exactly "
                "one of ``target_fid`` and ``target_pose`` must be "
                "non-null."
            ),
        },
        "target_pose": {
            "type": ["array", "null"],
            "description": (
                "World (x, y) the observation is looking at when no "
                "graph feature exists (e.g. a region you want to sweep "
                "for evidence). Null when ``target_fid`` carries a "
                "concrete feature. Exactly one of ``target_fid`` and "
                "``target_pose`` must be non-null."
            ),
            "items": {"type": "number"},
            "minItems": 2,
            "maxItems": 2,
        },
        "question_ids": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string", "minLength": 1},
            "description": (
                "Ids of leaf questions (kind=leaf in the reasoner's "
                "``questions`` forest) the examiner should grade at "
                "this stop. Each id must reference a leaf the same "
                "reasoner authored. The examiner never grades a "
                "composition node directly; the end-of-tour reasoner "
                "composes leaf verdicts up the tree by walking each "
                "composition node's ``composition_rule``."
            ),
        },
        "priority": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": (
                "Importance of answering this observation's questions, "
                "in [0, 1]. Ranks the observation for cross-reasoner "
                "dedup (the higher-priority instance wins when "
                "duplicates collapse). Every observation is still "
                "visited; this does not set visit order."
            ),
        },
        "view_intent": {
            "type": "string",
            "enum": ["top_down", "side", "any"],
            "description": (
                "Stop-level summary of the camera band the leaves "
                "grouped under this observation need. Render as a "
                "faithful consensus across the leaves' "
                "``view_spec.band`` values; the synthesizer reads "
                "each leaf's ``view_spec`` for pose resolution and "
                "does not consume this field."
            ),
        },
        "view_face": {
            "type": "string",
            "enum": ["north", "south", "east", "west", "principal", "any"],
            "description": (
                "Stop-level summary of the bearing across the leaves "
                "grouped here. Render as a faithful consensus across "
                "the leaves' ``view_spec.face`` values; the "
                "synthesizer reads each leaf's ``view_spec`` for pose "
                "resolution and does not consume this field."
            ),
        },
        "view_from_fid": {
            "type": ["string", "null"],
            "description": (
                "Stop-level summary of the viewing-anchor cue across "
                "the leaves grouped here. Render as a faithful "
                "consensus across the leaves' "
                "``view_spec.view_from_fid`` values (or ``null`` when "
                "no leaf carries one); the synthesizer reads each "
                "leaf's ``view_spec`` for pose resolution and does "
                "not consume this field."
            ),
        },
        "intel_target": {
            "type": "string",
            "description": (
                "Short label naming this target for the dashboard "
                "('building', 'Willmore Road', 'light blue car'). "
                "Drives marker colour-coding."
            ),
        },
    },
}


SUBMIT_TOUR_PLAN_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "submit_tour_plan",
        "description": (
            "Terminal for Stage 2. Submit your complete tour plan: "
            "grounded bindings, the forest of operator-clause questions "
            "(each clause a tree of leaves and compositions), and a "
            "flat list of observations whose question_ids point at the "
            "leaves the examiner should grade at each stop. The "
            "synthesizer's deterministic resolver picks a drone pose "
            "and gimbal target per observation; you do not author "
            "poses. Stage 2 advances the moment this fires."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "resolved_bindings",
                "unresolved_bindings",
                "open_questions",
                "questions",
                "observations",
            ],
            "properties": {
                "resolved_bindings": STAGE2_RECEIPT_SCHEMA["properties"][
                    "resolved_bindings"
                ],
                "unresolved_bindings": STAGE2_RECEIPT_SCHEMA["properties"][
                    "unresolved_bindings"
                ],
                "open_questions": STAGE2_RECEIPT_SCHEMA["properties"]["open_questions"],
                "questions": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 80,
                    "description": (
                        "Forest of Question nodes. Each operator-intel "
                        "clause yields one or more roots "
                        "(``parent_id=null``); compound clauses nest "
                        "as deeply as the operator's intent demands. "
                        "Every leaf grounds against one referent_fid "
                        "and is referenced by at least one "
                        "observation's ``question_ids``. The "
                        "reasoner agent at each tour stop scores any "
                        "node it wants, with roots covered for every "
                        "candidate."
                    ),
                    "items": _QUESTION_NODE_SCHEMA,
                },
                "observations": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 40,
                    "description": (
                        "Flat list of observations the examiner should "
                        "answer. Each observation names ONE target "
                        "(``target_fid`` for a graph feature, "
                        "``target_pose`` for an area without a graph "
                        "feature), the ids of the leaf questions to "
                        "grade at this stop, and view preferences. The "
                        "resolver picks a drone pose and gimbal target "
                        "per observation; each observation becomes its "
                        "own tour stop."
                    ),
                    "items": _OBSERVATION_SCHEMA,
                },
            },
        },
    },
}


SUBMIT_HIGH_LEVEL_SCORES_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "submit_high_level_scores",
        "description": (
            "Non-terminal commit from the reasoner agent at a tour "
            "stop. Issue one verdict per (leaf question, candidate) "
            "pair you have evidence for, citing the atomic answers "
            "and sweep records that drove the verdict. Score LEAVES "
            "only; the end-of-tour reasoner composes leaf verdicts "
            "up the tree by walking each composition node's "
            "``composition_rule`` deterministically. Pairs you have "
            "no evidence for stay absent; do not invent neutral "
            "filler. Submitting verdicts does not exit the stop "
            "round; the agent may still fire record_evidence or "
            "carry on."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["scores"],
            "properties": {
                "scores": {
                    "type": "array",
                    "minItems": 0,
                    "description": (
                        "One entry per (leaf question_id, "
                        "candidate_fid). Order is free; downstream "
                        "consumers key off the explicit ids."
                    ),
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "question_id",
                            "candidate_fid",
                            "verdict",
                            "evidence",
                            "contributing_atomic_ids",
                            "contributing_sweep_ids",
                        ],
                        "properties": {
                            "question_id": {
                                "type": "string",
                                "description": (
                                    "Matches a LEAF node id in this "
                                    "reasoner's ``questions`` forest. "
                                    "Composition and root nodes are not "
                                    "scored; the reasoner composes "
                                    "leaves via ``composition_rule``."
                                ),
                            },
                            "candidate_fid": {
                                "type": "string",
                                "description": (
                                    "The candidate this verdict concerns "
                                    "(buildings_*, roads_*, detected_*)."
                                ),
                            },
                            "verdict": {
                                "type": "string",
                                "enum": [
                                    "strongly_supports",
                                    "weakly_supports",
                                    "neutral",
                                    "weakly_contradicts",
                                    "strongly_contradicts",
                                ],
                                "description": (
                                    "Ordinal judgment of whether the "
                                    "visible evidence on this candidate "
                                    "supports the leaf predicate. Use "
                                    "``neutral`` only when evidence "
                                    "genuinely points neither way; do "
                                    "not use it as a hedge for "
                                    "missing evidence (omit the entry "
                                    "instead)."
                                ),
                            },
                            "evidence": {
                                "type": "string",
                                "description": (
                                    "1-2 sentences citing the specific "
                                    "observations (atomic ids), SAM "
                                    "detections, and sweep records that "
                                    "drove this verdict. This is the "
                                    "load-bearing field; the reasoner "
                                    "reads the prose, not the ordinal."
                                ),
                            },
                            "contributing_atomic_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": (
                                    "Stable references to atomic visits "
                                    "(``stop_id::question_id``) the "
                                    "verdict leaned on."
                                ),
                            },
                            "contributing_sweep_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": (
                                    "Stable references to sweep records "
                                    "(``stop_id::referent_fid::axis``) "
                                    "the verdict leaned on."
                                ),
                            },
                        },
                    },
                },
            },
        },
    },
}


SUBMIT_HIGH_LEVEL_SCORES_SCHEMA: dict = SUBMIT_HIGH_LEVEL_SCORES_TOOL["function"][
    "parameters"
]


SUBMIT_TOUR_PLAN_SCHEMA: dict = SUBMIT_TOUR_PLAN_TOOL["function"]["parameters"]


_RECORD_EVIDENCE_CANDIDATE_FIELDS: dict = {
    "target_fid": {
        "type": "string",
        "minLength": 1,
        "description": (
            "Feature_id of the candidate: any id the runtime graph "
            "can place, a grounded binding, an object listed at this "
            "stop, or a runtime detected_<N> the examiner surfaced."
        ),
    },
    "prose_belief": {
        "type": "string",
        "minLength": 1,
        "description": (
            "1-2 sentences naming why this candidate sits where "
            "it does, citing the specific atomic verdicts and "
            "sweep records that drove the judgment."
        ),
    },
    "question_verdicts": {
        "type": "array",
        "minItems": 0,
        "description": (
            "One judgment per leaf question you have evidence "
            "for on THIS candidate. Score LEAVES only (not "
            "composition / root nodes). Omit a question you "
            "have no evidence for on this candidate; do not "
            "use ``neutral`` as a hedge for missing evidence. "
            "When two candidates compete on the same leaf, "
            "emit a verdict for EACH so the judge can "
            "compare."
        ),
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["question_id", "verdict", "evidence"],
            "properties": {
                "question_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "Leaf node id in this reasoner's question forest."
                    ),
                },
                "verdict": {
                    "type": "string",
                    "enum": [
                        "strongly_supports",
                        "weakly_supports",
                        "neutral",
                        "weakly_contradicts",
                        "strongly_contradicts",
                    ],
                    "description": (
                        "Ordinal judgment of whether the "
                        "visible evidence on this candidate "
                        "supports this leaf's predicate."
                    ),
                },
                "evidence": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "1-2 sentences citing the specific "
                        "atomic / sweep records that drove the "
                        "verdict. Load-bearing field — the "
                        "judge reads the prose, not the "
                        "ordinal alone."
                    ),
                },
                "contributing_atomic_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Stable references (stop_id::question_id) to atomic visits."
                    ),
                },
                "contributing_sweep_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Stable references (stop_id::referent::axis) to sweep records."
                    ),
                },
            },
        },
    },
}


RECORD_EVIDENCE_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "record_evidence",
        "description": (
            "Commit your current leader (your single best candidate) "
            "plus any alternatives the operator clue could still "
            "plausibly match. The leader and alternatives together are "
            "your CURRENT view (overwrites the prior list — it is not "
            "a history). At tour end a cross-reasoner judge "
            "reads every alive reasoner's last record_evidence; the "
            "judge weighs cross-reasoner disagreement on "
            "per-question verdicts, so listing alternatives alongside "
            "the leader gives the judge information it needs. "
            "There is no per-stop lock and no tour-tail revise: every "
            "original tour stop is visited regardless of this commit, "
            "so late evidence can dethrone an early winner. If you "
            "have no leader yet, do NOT fire this tool — carry on "
            "instead so your prior list stays in place."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["leader", "rationale"],
            "properties": {
                "leader": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "target_fid",
                        "prose_belief",
                        "question_verdicts",
                    ],
                    "properties": dict(_RECORD_EVIDENCE_CANDIDATE_FIELDS),
                    "description": (
                        "Your single best candidate. The end-of-tour "
                        "cross-reasoner judge weighs the "
                        "leader fields most heavily. If you have no "
                        "leader yet, do NOT fire this tool — carry on "
                        "instead so your prior list stays in place."
                    ),
                },
                "alternatives": {
                    "type": "array",
                    "maxItems": 4,
                    "description": (
                        "Other plausible candidates the operator clue "
                        "could match, ordered by your decreasing "
                        "confidence. Up to 4. Empty when the leader "
                        "is the only candidate."
                    ),
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "target_fid",
                            "prose_belief",
                            "question_verdicts",
                        ],
                        "properties": dict(_RECORD_EVIDENCE_CANDIDATE_FIELDS),
                    },
                },
                "rationale": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "2-3 sentences summarising why your current "
                        "ranking is what it is — what evidence moved "
                        "the leader, what evidence rules out the "
                        "alternatives. Surfaces in the SPA / "
                        "post-mortem and feeds the end-of-tour "
                        "cross-reasoner judge's prompt."
                    ),
                },
            },
        },
    },
}




_TOUR_PLAN_RUBRIC = """\
DECOMPOSITION PHASE (do this BEFORE writing any node bullet):

Read the operator clue verbatim and break it into atoms. An atom is
one separable fact answerable against ONE referent_fid by ONE
camera observation. List every atom you find, then order them
easy-to-hard: existence > class > attribute > spatial_relation >
quantifier. Each atom becomes one leaf node; multi-atom clauses
become a composition node above the leaves with the rule that joins
them (AND, OR, WEIGHTED_AND).

Harder atoms (relations, quantifiers) cite easier atoms (existence,
class) by sharing a parent AND composition. The reasoner agent at
each stop reads the composed leaf scores and judges the parent.
Dependency rule: a relational leaf ("X south of Y") sits as a
sibling of the existence + class leaves it depends on, all under
one AND parent, so the agent can reason about the conjunction
rather than the parts in isolation.

Core decomposition rules:

  - A list of N attribute values in one clue is N atoms, not one.
    A list of N anchor classes in one clue is N atoms, not one.
    Decompose to leaves; group under AND if all must hold, OR if
    any suffices, WEIGHTED_AND when some atoms matter more.
  - The cross-pollination matcher does SET INTERSECTION on
    ``expected_sam_classes``. A single leaf with ``[X, Y, Z]``
    answers "is at least one of X/Y/Z present near the referent?"
    To require all three present, emit three leaves under AND. To
    require all three co-located near the same anchor, add a
    parent composition that names the co-location predicate.
  - Discriminator-first. When ``resolved_bindings`` carries N>1
    candidates for the target anchor name, the reasoner's leaves
    should SPLIT that candidate set. A leaf every candidate passes
    is wasted budget; a leaf exactly one passes is gold. Identify
    the atom the operator likely used to discriminate (the
    superlative, the cardinal direction, the colour the
    bag-of-attributes-could-not-collapse) and put it at the top of
    the easy-to-hard order.
  - **Enumerate, do not pre-commit.** The operator clue almost
    never names one feature_id directly; it names a class plus
    discriminating attributes. When ``search_features`` /
    ``get_feature_context`` returns multiple plausible candidates
    for the target binding (every corner-building near a named
    intersection; every building of the operator's class near a
    named road), bind ALL of them as ``candidates`` on the target
    role and let the runtime examiner disambiguate at flight time.
    Narrowing to one candidate at Stage 2 forfeits the runtime
    tour's diagnostic power: if the wrong fid sits as the binding's
    sole candidate, the tour observes only it, the examiner scores
    only it, and the judge at tour-end has no alternative to
    pick. The cost of carrying an extra candidate is one extra
    tour stop (tens of seconds); the cost of narrowing wrong is the
    episode. When you DO narrow to one candidate, the receipt's
    ``unresolved_bindings`` or ``open_questions`` must name the
    siblings you discarded and why (e.g. "buildings on the other
    three corners excluded because their footprints do not match
    the operator's wedge-shape description").
  - Per-candidate symmetry. When one anchor name binds to N
    candidates, author the SAME leaves against EACH candidate. The
    examiner grades them independently; the agent at each stop
    composes per-candidate scores. Skipping a candidate biases the
    judgment toward the candidate you tested. Question ids are
    candidate-local: do not reuse a leaf whose ``referent_fid``
    names candidate A inside an observation whose ``target_fid``
    names candidate B. Duplicate the leaf for candidate B instead.
  - Unresolved-target authoring discipline. When the receipt's
    target binding is unresolved (no prebake feature_id committed
    to the target name), no leaf may carry an empty referent_fid
    for that target. The runtime graph rejects leaves whose
    referent is blank, so an empty-referent leaf becomes a silent
    drop and the broken filter discards the reasoner. Two valid
    alternatives: (a) author a spatial-relation leaf whose
    referent_fid is a GROUNDED anchor in the same receipt and
    whose text names the unresolved target as the thing being
    located relative to that anchor, or (b) hand the target to
    runtime discovery via the receipt's open_questions block and
    omit the leaf entirely. Option (b) is preferable when no
    grounded anchor sits close enough to the unresolved target
    for a relation to discriminate it. The same rule applies to
    every unresolved anchor: a leaf cannot ground against an
    anchor the receipt did not bind.

QUESTIONS (list these AFTER the decomposition phase, BEFORE the
observations block):

The forest carries one node per atom plus parents. Every node has
``id``, ``parent_id`` (empty string at the root), ``kind`` (``leaf``
or ``composition``), and ``text``. Structural rules:

  - Every leaf is referenced by at least one observation's
    ``question_ids``. The examiner grades leaves only; the sweep
    matches leaves only; compositions exist for the reasoner
    agent to reason over.
  - Every node has exactly one parent. To attach the same atom
    under two parents, duplicate the leaf with a fresh id under
    each parent.
  - Choose ids that are short and meaningful inside this reasoner
    (e.g. ``q_attr_root``, ``q_<predicate>_<n>``). The orchestrator
    prefixes every id with this reasoner's tag after Stage-2
    finalises, so collisions across reasoners are impossible.

Write the forest as one bullet per node in any traversal order so
long as every ``parent_id`` resolves to a node that also appears in
the list. Every node lists ALL eleven labels; sentinel values fill the
slots the kind does not use (``referent_fid=""``,
``objects_to_mask=[]``, ``attribute_axis=none``,
``expected_sam_classes=[]`` on compositions, ``composition_rule=none``,
``children_weights={}`` on leaves, and the all-sentinel
``view_spec`` shape on compositions). Two bullet shapes:

  * question <id>:
      parent_id=<parent_id_or_empty_string>
      kind=leaf
      text="<single-fact question about ONE referent>"
      referent_fid=<fid the examiner grounds against>
      objects_to_mask=["<referent_fid>", "<spatial_cue_fid>", ...]
      attribute_axis=<colour|class|spatial_relation|material|street_membership|height|shape|other>
      expected_sam_classes=["<class_from_sam_union>", ...]
      composition_rule=none
      children_weights={}
      view_spec={"band":"<top_down|side|any>","face":"<north|south|east|west|principal|any>","view_from_fid":"<fid_or_empty_string>","range_hint_m":<float >= 0.0>}

  * question <id>:
      parent_id=<parent_id_or_empty_string>
      kind=composition
      text="<the question this composition poses>"
      referent_fid=""
      objects_to_mask=[]
      attribute_axis=none
      expected_sam_classes=[]
      composition_rule=<AND|OR|WEIGHTED_AND>
      children_weights={"<child_id>": <weight>, ...}   # {} for AND / OR
      view_spec={"band":"any","face":"any","view_from_fid":"","range_hint_m":0.0}

Authoring rule for ``objects_to_mask`` on leaves: the examiner sees a
marked view of the candidate's ground in which every segmented object
carries a numbered badge and the candidate's own map footprint is
outlined, with a legend naming each mark; that view is drawn from the
geometry at the stop, not from this list. The ids you list here are
recorded on the leaf as the features the question relies on. Always
include ``referent_fid`` itself, then every additional catalogue
entity the question's prose names or relies on as a spatial cue:
the second anchor in "between A and B", "next to X", "across from
Y" relations; the road in "on Main Street" / "facing Bristol Rd"
relations; the landmark in "left of the school". Up to ~6 ids per
leaf is reasonable. When the leaf needs no cue beyond the referent
itself ("is the referent red?", "is the referent a building?"),
leave ``objects_to_mask`` containing only the referent. For
composition nodes always use ``[]``.

Composition rules describe STRUCTURE; the agent never scores
composition or root nodes. The end-of-tour reasoner walks the
forest and composes leaf verdicts up through the rule on each
composition node. Pick the rule that names the relationship between
the children so the reasoner can compose correctly:

  - ``AND``: every child must hold.
  - ``OR``: any one child suffices.
  - ``WEIGHTED_AND``: children blend by the supplied
    ``children_weights``. Use weights when some sub-facts matter
    more than others (a colour list that ranks the roof above the
    walls, a relation where the named anchor's class is the
    load-bearing piece). Omit ``children_weights`` for ``AND`` /
    ``OR``.

Authoring ``view_spec`` on every leaf. ``view_spec`` is the pose
specification the tour synthesizer reads to pick a drone pose for
this leaf. Each leaf carries its own ``view_spec``; the synthesizer
clusters leaves whose specs are compatible into shared tour stops
and falls back to a per-leaf stop when no shared pose serves them.
You do not pick the flight pose itself; the synth's deterministic
resolver does. You DO pick the pose constraints. Four fields:

  - ``band`` (``top_down`` / ``side`` / ``any``): the camera band
    the leaf needs. Use the attribute-axis-to-band table below to
    pick the row that resolves the leaf's fact. ``any`` means
    "either band works"; it is NOT a fallback for "I did not
    classify the leaf". If a row above ``any`` fits the leaf,
    use that row.
  - ``face`` (``north`` / ``south`` / ``east`` / ``west`` /
    ``principal`` / ``any``): the bearing onto the referent. Use
    a cardinal ONLY when the operator explicitly names a face of
    THIS leaf's referent — a wall, side, entrance, or facade
    bound to a compass direction ("the east wall", "the north
    entrance", "the side facing west"). The drone then stands on
    that cardinal side of the referent and looks back at it.
    Use ``principal`` to look down an elongated target's long
    axis. Cardinals used as RELATIONS between two targets ("X
    south of Y") are NOT face cues; leave ``face`` ``any`` and
    let the relation come through ``view_from_fid`` and the
    referent's geometry.
  - ``view_from_fid`` (resolved feature_id, or empty string ``""``
    sentinel): set to another graph feature when the operator
    literally describes the view from there — "view the pharmacy
    from the gas station", "looking at X from the rooftop opposite",
    "approach the school from the park". The resolver places the
    drone on the line from that anchor toward the referent. Leave
    ``""`` when the operator only anchors a positional relation
    ("X south of Y" — Y is a relation anchor, not a viewing
    anchor).
  - ``range_hint_m`` (non-negative float, ``0.0`` sentinel): set
    non-zero when the operator's intel constrains stand-off
    distance. Useful cues: "from across the road" ~ 20 m, "from
    the courtyard" ~ 5-10 m, "from the rooftop opposite" ~ 30-50 m,
    "from the far side of the park" ~ 80-150 m. The picker treats
    this as a soft preference (Gaussian bonus around the hinted
    range). Leave ``0.0`` when the intel has no range cue; the
    picker uses its default.

Attribute-axis -> camera band table for ``view_spec.band``.
Canonical reference: the ``nadir_1008_90`` description in
``worlds/perception/sensor_spec.py``. Pick the row your leaf fits.

  roof colour / shape / material .................... top_down
  footprint / outline / corner / overall shape ...... top_down
  top-down spatial relation (north-of, south-of,
    between, near, on-the-corner-of) ................ top_down
  road-surface markings / lane stripes /
    crosswalk ....................................... top_down
  vegetation / ground-cover classification .......... top_down
  storey count / building height .................... side
  wall / facade colour .............................. side
  windows / doors / facade signage / brick /
    plaster ......................................... side
  vertical extent of non-building features
    (tree height, pole height) ...................... side
  tree / planting species ........................... side
  vehicle colour / class on a road .................. side
  sign legibility on small signs .................... side
                                                      (unreliable;
                                                      treat absence
                                                      as
                                                      not-evidence)
  anchor existence ("is there a road / building
    here") .......................................... any
  pure positional pin without an attribute .......... any

Two leaves on the same referent whose bands differ become two
separate tour stops at distinct poses. Author each leaf with the
``view_spec.band`` it actually needs; do not collapse leaves
under ``any`` to save stops — the synthesizer is allowed to
collapse compatible specs itself.

OBSERVATIONS (after QUESTIONS, list one bullet per observation in
your preferred visit order):

An observation groups leaf questions under a target. Each leaf in
``question_ids`` already carries its own ``view_spec``, and the
tour synthesizer reads those leaf specs to pick a drone pose. The
observation's ``view_intent`` / ``view_face`` / ``view_from_fid``
fields are a stop-level summary (the consensus across the leaves
grouped here) and are NOT read by the pose resolver in this
release. Compose them as a faithful summary so the dashboard
displays them correctly; the leaves drive pose.

For each observation write a bullet of this exact shape (every
label present, even when its value is ``null`` or empty):

  * observation <i>:
      target_fid=<feature_id_or_null>
      target_pose=<(x,y)_or_null>
      intel_target=<short label>
      priority=<float in [0,1]>
      view_intent=<top_down|side|any>          # summary across the listed leaves
      view_face=<north|south|east|west|principal|any>   # summary across the listed leaves
      view_from_fid=<fid_or_null>              # summary across the listed leaves
      question_ids=["<leaf_id>", "<leaf_id>", ...]

Every id in ``question_ids`` must reference a leaf you authored
above. Mix leaves under different roots in one observation
freely; the synthesizer reads each leaf's ``view_spec`` to decide
which leaves share a pose and which need their own stop.

Per-target predicate grouping (do this BEFORE writing bullets):

  - For each candidate target, list the leaves whose
    ``referent_fid`` is this target (or whose ``referent_fid`` is
    an anchor visible alongside this target). The synthesizer
    clusters leaves with compatible ``view_spec`` values into
    shared stops; you do not need to pre-split observations by
    band. One observation per (target, intel) bundle is the
    expected shape.
  - ``priority`` is your prior on observation importance. Spread
    importance across observations so the cross-reasoner dedup
    ranks the targets sensibly; do not stamp the same priority on
    every observation.

Observation field semantics:

  - ``target_fid`` is the feature_id of the thing to look at: a
    resolved road / building / poi, or a runtime
    ``detected_<N>``. Set it null and supply
    ``target_pose=(x_m, y_m)`` when the thing is an area with no
    graph feature. Exactly one of ``target_fid`` and
    ``target_pose`` must be set; the schema rejects observations
    with both null.
  - ``referent_fid`` on a leaf is what the examiner grounds against
    (the target's own fid for facts about it, or the anchor's fid
    for facts about the anchor in a relation). The runtime graph
    must carry the fid at examiner time; absent fids cause the
    leaf to be dropped at validation.
  - ``expected_sam_classes`` lists SAM 3.1 class labels from the
    Stage-1.5 concept union (open-vocab; covers colour and
    material directly). The matcher does exact set membership; see
    the decomposition rules above for how to use it. Use an empty
    list when SAM has no direct class signal (visual gestalt) so
    the MLLM subagent grades visually.
  - The MLLM SUBAGENT answers each leaf one at a time at its
    own pose with a 1-3 sentence prose paragraph reporting what
    it sees relevant to the question (and saying so when the
    answer is not visible from this pose). It does NOT emit an
    ordinal verdict. The reasoner agent reads each leaf's
    prose answer at each stop when ranking candidates.
  - For ``attribute_axis=spatial_relation`` leaves the sweep tests
    geometry against the referent's world_xy. Combining a relation
    with ``expected_sam_classes`` adds a class-existence check
    near the referent on top of the geometric one.
  - ``priority`` in [0, 1] is your prior on observation importance.
    The synthesizer uses it to rank observations for
    cross-reasoner dedup, not to set visit order.
  - You may emit 1-40 observations. The synthesizer clusters
    leaves into stops via ``view_spec``; the resulting stop count
    can be smaller than the observation count when leaves share a
    pose, or larger when leaves on one target demand different
    poses.

Coordinate-frame note. The grid ``centroid`` returned by
``get_feature_context`` is in pixel (row, col) coordinates; the
``world_xy`` field is the same feature in world metres. The
resolver works in world metres, so when you supply a
``target_pose`` always read it from ``world_xy`` (or compute
``tile_origin_xy + (col + 0.5) * cell_size_m``); never paste a
grid centroid into ``target_pose``.
"""


def build_tour_plan_packet(
    *,
    expected_anchors: list[str],
    grounded_feature_ids: list[str],
    sam_concept_union: list[str] | None = None,
) -> str:
    """Stage-2b: ask the reasoner to commit the full tour plan as one
    ``SUBMIT_TOUR_PLAN_SCHEMA`` JSON object.

    Composes the receipt portion (resolved + unresolved bindings +
    open_questions) with the observations + questions rubric. The
    reasoner reasons inside ``<think>...</think>`` and emits the schema-
    conformant JSON after ``</think>``. Hand-written examples are
    intentionally omitted; the rubric stays abstract to avoid teaching
    to the test.

    ``sam_concept_union`` is the canonical Stage-1.5 union of SAM
    class strings the runtime SAM 3.1 video adapter is told to
    segment for. The rubric renders this list verbatim so the reasoner
    can populate ``question_pair.expected_sam_classes`` from the
    same closed set the runtime will output. Any class string the
    reasoner writes outside this set will silently never match in the
    cross-pollination sweep.
    """
    union_block: str
    if sam_concept_union:
        sorted_union = sorted({str(c).strip() for c in sam_concept_union if c})
        bullet_lines = "\n".join(f"  - {c!r}" for c in sorted_union)
        union_block = (
            "\nSAM CONCEPT UNION (the ONLY valid strings for "
            "``expected_sam_classes``):\n"
            f"{bullet_lines}\n"
            "\nThis list is the canonical Stage-1.5 union; the runtime "
            "SAM 3.1 video adapter is told to segment exactly these "
            "classes. Pick the entries that match a question's intent. "
            "When the question covers several variants (e.g. several "
            "colours of the same class), list every matching entry. "
            "Strings you write outside this list will never match.\n"
        )
    else:
        union_block = (
            "\nSAM CONCEPT UNION: (none provided this turn; leave "
            "``expected_sam_classes`` empty for every question_pair).\n"
        )
    return (
        build_receipt_packet(
            expected_anchors=expected_anchors,
            grounded_feature_ids=grounded_feature_ids,
        )
        + "\n"
        + _TOUR_PLAN_RUBRIC
        + union_block
    )


_STOP_DECISION_HEADER_HEAD = """\
=== STOP DECISION ===

The drone arrived at the tour stop below. Three evidence streams feed
this turn:

  0. The objects segmented at this stop, one runtime row each. A
     runtime row is a candidate like any map feature: when the
     operator asks for a discrete object (a car, a person, a piece
     of equipment) the segmented object IS the target and the lot
     or road it sits on is only its location.
"""

_STOP_DECISION_STREAM_EXAMINER = """\
  1. Examiner verdicts on the leaf questions YOU asked about (your
     known unknowns). Each observation lists the leaves it ran with
     their per-leaf pass / fail / unknown verdict, with the MLLM
     subagent's prose answer rendered inline under each leaf.
"""

_STOP_DECISION_STREAM_NO_EXAMINER = """\
  1. The observations YOU planned for this stop (the leaves you
     asked about), listed without verdicts: no examiner runs in this
     arm. Grade each leaf from the segmented objects above, the
     sweep records under it, and the graph tools.
"""

_STOP_DECISION_HEADER_TAIL = """\
  2. Your Question forest. Each root holds an operator-intel clause;
     compositions and leaves nest below. Under each leaf you see the
     atomic answers (MLLM prose per visit) and sweep records that
     bear on it. The end-of-tour reasoner composes leaf verdicts up
     the tree by walking each composition node's
     ``composition_rule``; do NOT pre-compose them yourself.
     Cross-pollinated sweep records appear alongside the MLLM
     prose answers as part of the leaf evidence.

Decide your next move:

  - Fire ``submit_high_level_scores(scores=[...])`` when you have
    enough evidence to issue a verdict on one or more LEAF questions
    for one or more candidates. ``question_id`` must reference a
    leaf node; composition and root nodes are not scored — the
    reasoner composes leaves via ``composition_rule``. Each entry
    carries an ordinal verdict (strongly_supports / weakly_supports
    / neutral / weakly_contradicts / strongly_contradicts) and a
    1-2 sentence ``evidence`` field citing the specific atomic
    answers and SAM detections that drove the verdict. Omit the
    entry entirely when you have no evidence for a (leaf,
    candidate) pair; do not use ``neutral`` as a hedge for missing
    evidence. The call is non-terminal: you may follow it with one
    of the terminals below or carry on.
  - Fire ``record_evidence(candidates, rationale)`` to overwrite
    this reasoner's CURRENT ranked candidate list. Rank ascending
    (rank=0 is your best). The list is your current best, not a
    history; the end-of-tour cross-reasoner judge reads each
    alive reasoner's last ``record_evidence`` to pick the operator's
    target. Every original tour stop is visited regardless of this
    commit, so late evidence can dethrone an early winner.
  - Carry on (acknowledge without firing a terminal) when this stop
    produced nothing you would revise your candidate list over. Your
    prior list stays in place. You MAY also call ``search_features``
    or ``get_feature_context`` before deciding — runtime detections
    accumulated since takeoff are part of the one world-state surface
    those tools query (filter with ``provenance_filter=runtime`` /
    ``prior_confirmed``).
"""

_STOP_DECISION_HEADER = (
    _STOP_DECISION_HEADER_HEAD + _STOP_DECISION_STREAM_EXAMINER + _STOP_DECISION_HEADER_TAIL
)
_STOP_DECISION_HEADER_NO_EXAMINER = (
    _STOP_DECISION_HEADER_HEAD + _STOP_DECISION_STREAM_NO_EXAMINER + _STOP_DECISION_HEADER_TAIL
)


def _render_question_tree_block(
    *,
    questions: list[dict],
    candidate_fids: list[str],
    atomic_rollup_by_fid: dict[str, dict[str, list[dict]]] | None = None,
    sweep_by_fid: dict[str, list[dict]] | None = None,
    scene_scout_by_fid: dict[str, list[dict[str, Any]]] | None = None,
) -> str:
    """Render the QUESTIONS section of the stop decision packet.

    Walks the reasoner's Question forest depth-first. For each node
    and each candidate fid, lists the leaf evidence (MLLM SUBAGENT
    ordinal answers and cross-pollinated sweep records) that hangs off
    the subtree rooted at the node. The agent reads this block and
    emits ``submit_high_level_scores`` for any node it wants to score.

    ``atomic_rollup_by_fid`` maps candidate_fid → leaf question_id →
    list of visit dicts (one per MLLM call that answered this leaf for
    this candidate). Each visit carries the MLLM's free-text
    ``prose_answer`` along with the ``stop_id`` / ``view_band`` /
    ``view_face`` the call ran under. ``sweep_by_fid`` maps
    candidate_fid → list of sweep records, each carrying a
    ``question_id`` (the leaf the sweep evaluated).
    ``scene_scout_by_fid`` is an optional parameter that the per-leaf
    examiner leaves empty; the runtime passes ``None`` / ``{}``.
    """
    if not questions:
        return "  (no questions authored this round.)"

    nodes_by_id: dict[str, dict] = {}
    children: dict[str, list[str]] = {}
    for node in questions:
        if not isinstance(node, dict):
            continue
        nid = (node.get("id") or "").strip()
        if not nid:
            continue
        nodes_by_id[nid] = node
        children.setdefault(nid, [])
    for nid, node in nodes_by_id.items():
        parent = node.get("parent_id")
        if isinstance(parent, str) and parent in nodes_by_id:
            children.setdefault(parent, []).append(nid)
    roots = [
        nid for nid, node in nodes_by_id.items() if node.get("parent_id") in (None, "")
    ]
    if not roots:
        roots = list(nodes_by_id.keys())

    lines: list[str] = []

    def _descendant_leaves(nid: str) -> list[str]:
        leaves: list[str] = []
        stack = [nid]
        seen: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            node = nodes_by_id.get(cur)
            if node is None:
                continue
            if node.get("kind") == "leaf":
                leaves.append(cur)
            else:
                stack.extend(children.get(cur, []))
        return leaves

    def _emit_node(nid: str, depth: int) -> None:
        node = nodes_by_id.get(nid)
        if node is None:
            return
        indent = "  " + ("  " * depth)
        kind = node.get("kind") or "?"
        text = node.get("text") or ""
        meta = ""
        if kind == "leaf":
            ref = node.get("referent_fid") or "-"
            axis = node.get("attribute_axis") or "other"
            expected = node.get("expected_sam_classes") or []
            meta = (
                f" leaf ref={ref} axis={axis} expected_sam_classes={list(expected)!r}"
            )
        else:
            rule = node.get("composition_rule") or "?"
            weights = node.get("children_weights")
            if isinstance(weights, dict) and weights:
                meta = f" composition rule={rule} weights={weights!r}"
            else:
                meta = f" composition rule={rule}"
        lines.append(f"{indent}- {nid}{meta} {text!r}")
        leaves_under = [nid] if kind == "leaf" else _descendant_leaves(nid)
        for fid in candidate_fids:
            lines.append(f"{indent}    candidate {fid}:")
            rollup_for_fid = (atomic_rollup_by_fid or {}).get(fid, {})
            any_visit = False
            for leaf_id in leaves_under:
                for visit in rollup_for_fid.get(leaf_id, []):
                    any_visit = True
                    q_text = (visit.get("question_text") or "").strip()
                    ref = visit.get("referent_fid") or "-"
                    axis = visit.get("attribute_axis") or "other"
                    src = visit.get("source") or "mllm"
                    prose = (visit.get("prose_answer") or "").strip()
                    stop_label = (visit.get("stop_id") or "?").strip() or "?"
                    band = (visit.get("view_band") or "?").strip() or "?"
                    face = (visit.get("view_face") or "?").strip() or "?"
                    if not prose:
                        prose = (visit.get("evidence") or "").strip() or "(no prose)"
                    lines.append(
                        f"{indent}      atom [{src}] qid={leaf_id} "
                        f"{q_text!r} ref={ref} axis={axis} "
                        f"stop={stop_label} view={band}/{face} :: {prose}"
                    )
            sweep_for_fid = (sweep_by_fid or {}).get(fid, [])
            leaf_set = set(leaves_under)
            for r in sweep_for_fid:
                if not isinstance(r, dict):
                    continue
                qid = r.get("question_id") or ""
                if qid not in leaf_set:
                    continue
                any_visit = True
                q_text = (r.get("question_text") or "").strip()
                ref = r.get("referent_fid") or "-"
                axis = r.get("attribute_axis") or "other"
                match = float(r.get("match_score") or 0.5)
                vis = float(r.get("visibility") or 0.0)
                ev = (r.get("evidence_summary") or "").strip()
                lines.append(
                    f"{indent}      sweep qid={qid} {q_text!r} ref={ref} "
                    f"axis={axis} match={match:.2f} vis={vis:.2f} :: {ev}"
                )
            if not any_visit:
                lines.append(f"{indent}      (no evidence for this candidate yet)")
        for child_id in children.get(nid, []):
            _emit_node(child_id, depth + 1)

    for root in roots:
        _emit_node(root, 0)
    return "\n".join(lines)


def _format_xy(xy: tuple[float, float] | list[float] | None) -> str:
    if xy is None:
        return "null"
    try:
        x, y = float(xy[0]), float(xy[1])
    except (TypeError, ValueError, IndexError):
        return "null"
    return f"({x:.1f}, {y:.1f})"


def _render_observation_verdict_block(
    obs_with_verdict: dict,
    *,
    mllm_evidence_by_leaf: dict[str, str] | None = None,
    with_verdict: bool = True,
) -> str:
    """Render one observation + examiner verdict block for the stop packet.

    ``with_verdict=False`` (the no-examiner arm) stops after the leaves:
    no verdict lines, so the reasoner reads an observation, never an
    examiner that answered nothing.

    Input shape:
        {
            "observation": Observation-like dict (target_fid, intel_target,
                view_intent, view_face, view_from_fid, priority,
                question_ids, resolved_leaves),
            "verdict": {
                "predicates_passed": list[str],
                "predicates_failed": list[str],
                "predicates_unknown": list[str],
                "confidence": float | None,
                "reasoning": str,
            },
        }

    ``resolved_leaves`` (when present) is a list of leaf-Question
    dicts the caller resolved from ``question_ids`` against the
    reasoner's tree. Rendering falls back to ``question_ids`` alone
    when no resolution is supplied.

    ``mllm_evidence_by_leaf`` maps leaf_id to the MLLM subagent's most
    recent prose answer for that leaf; when present, each rendered
    leaf row is followed by the prose answer indented underneath.
    """
    obs = obs_with_verdict.get("observation") or {}
    verdict = obs_with_verdict.get("verdict") or {}
    target_fid = obs.get("target_fid")
    target_pose = obs.get("target_pose")
    intel = obs.get("intel_target") or ""
    view_intent = obs.get("view_intent") or "any"
    view_face = obs.get("view_face") or "any"
    view_from_fid = obs.get("view_from_fid")
    priority = obs.get("priority")
    question_ids = obs.get("question_ids") or []
    resolved_leaves = obs.get("resolved_leaves") or []
    evidence_map = dict(mllm_evidence_by_leaf or {})

    passed = verdict.get("predicates_passed") or []
    failed = verdict.get("predicates_failed") or []
    unknown = verdict.get("predicates_unknown") or []
    confidence = verdict.get("confidence")
    reasoning = (verdict.get("reasoning") or "").strip()

    lines: list[str] = []
    target_repr = target_fid if target_fid else _format_xy(target_pose)
    lines.append(f"  target={target_repr} intel={intel!r}")
    lines.append(
        f"  view_intent={view_intent} view_face={view_face} "
        f"view_from_fid={view_from_fid!r} priority={priority}"
    )
    if resolved_leaves:
        lines.append("  leaves:")
        for leaf in resolved_leaves:
            if not isinstance(leaf, dict):
                continue
            lid = leaf.get("id") or "?"
            q_text = leaf.get("text") or leaf.get("question_text") or ""
            ref = leaf.get("referent_fid") or "?"
            axis = leaf.get("attribute_axis") or "other"
            parent = leaf.get("parent_id") or "-"
            expected = [
                str(c)
                for c in (leaf.get("expected_sam_classes") or [])
                if isinstance(c, str) and c.strip()
            ]
            spec = leaf.get("view_spec") or {}
            spec_band = str(spec.get("band", "any")) if isinstance(spec, dict) else "any"
            spec_face = str(spec.get("face", "any")) if isinstance(spec, dict) else "any"
            lines.append(
                f"    - {lid}: {q_text}  [referent={ref}, axis={axis}, "
                f"parent={parent}, expected_sam_classes={expected}, "
                f"view_spec={spec_band}/{spec_face}]"
            )
            prose = evidence_map.get(str(lid))
            if isinstance(prose, str) and prose.strip():
                lines.append(f"      MLLM: {prose.strip()}")
    elif question_ids:
        lines.append(f"  question_ids: {list(question_ids)!r}")
    if not with_verdict:
        return "\n".join(lines)
    if confidence is not None:
        lines.append(f"  verdict_confidence={float(confidence):.2f}")
    if verdict.get("satisfying_fid"):
        lines.append(
            f"  satisfying_fid={verdict.get('satisfying_fid')} "
            "(the examiner names this object as the operator's target)"
        )
    if passed:
        lines.append("  predicates_passed:")
        for p in passed:
            lines.append(f"    - {p}")
    else:
        lines.append("  predicates_passed: []")
    if failed:
        lines.append("  predicates_failed:")
        for p in failed:
            lines.append(f"    - {p}")
    else:
        lines.append("  predicates_failed: []")
    if unknown:
        lines.append("  predicates_unknown:")
        for p in unknown:
            lines.append(f"    - {p}")
    else:
        lines.append("  predicates_unknown: []")
    if reasoning:
        lines.append(f"  examiner_reasoning: {reasoning}")
    return "\n".join(lines)


def _render_prior_extension_request_block(
    request: dict | None,
) -> str:
    """Render the judge's prior ``request_second_pass`` payload, if any.

    Returns the empty string when no extension is in flight so round-0
    packets carry no extension block and keep their vLLM APC cache
    hits. Each viewpoint dict carries
    ``target_fid`` / ``view_intent`` / ``view_face`` / ``rationale``;
    missing fields fall back to ``"any"`` (matching the judge
    schema defaults) so the reasoner reads a stable shape.
    """
    if not request:
        return ""
    vps = request.get("viewpoints_to_revisit") or []
    if not vps:
        return ""
    round_idx = request.get("round")
    reason = (request.get("reason") or "").strip()
    lines: list[str] = [
        "\n--- Judge extension request "
        f"(round {round_idx}; the cross-reasoner judge was not yet "
        "ready to commit and asked for another look) ---",
    ]
    if reason:
        lines.append(f"  reason: {reason}")
    lines.append("  viewpoints_to_revisit:")
    for vp in vps:
        if not isinstance(vp, dict):
            continue
        fid = str(vp.get("target_fid") or "").strip() or "?"
        intent = str(vp.get("view_intent") or "any").strip() or "any"
        face = str(vp.get("view_face") or "any").strip() or "any"
        rationale = (vp.get("rationale") or "").strip()
        lines.append(
            f"    - target_fid={fid} | view_intent={intent} | view_face={face}"
        )
        if rationale:
            lines.append(f"      rationale: {rationale}")
    lines.append(
        "  Focus your observations and scoring at this stop on resolving the "
        "question(s) above."
    )
    return "\n".join(lines)


def _render_detections_in_view_block(rows: list[dict] | None) -> str:
    """The objects segmented at this stop, one runtime row per line."""
    lines = ["\n--- Objects segmented at this stop (runtime rows; each is a legal candidate) ---"]
    if not rows:
        lines.append("  (none)")
        return "\n".join(lines)
    for r in rows:
        bits = [f"{r.get('fid')} label={str(r.get('label') or '')!r}"]
        if r.get("colour"):
            bits.append(f"colour={r['colour']}")
        bits.append(
            f"conf={float(r.get('confidence') or 0.0):.2f} world_xy={r.get('world_xy')} "
            f"{float(r.get('distance_m') or 0.0):.0f} m at {float(r.get('bearing_deg') or 0.0):.0f} deg from the stop"
        )
        if r.get("ground"):
            bits.append(f"ground: {r['ground']}")
        lines.append("  " + " ".join(bits))
    return "\n".join(lines)


def build_stop_decision_packet(
    *,
    stop_id: str,
    pose_xy: tuple[float, float],
    alt_m: float,
    heading_deg: float,
    step_idx: int,
    observations_with_verdicts: list[dict],
    questions: list[dict] | None = None,
    candidate_fids: list[str] | None = None,
    atomic_rollup_by_fid: dict[str, dict[str, list[dict]]] | None = None,
    sweep_by_fid: dict[str, list[dict]] | None = None,
    scene_scout_by_fid: dict[str, list[dict[str, Any]]] | None = None,
    mllm_evidence_by_leaf: dict[str, str] | None = None,
    prior_extension_request: dict | None = None,
    detections_in_view: list[dict] | None = None,
    examiner_enabled: bool = True,
) -> str:
    """Render the user message handed to a reasoner on tour-stop arrival.

    Sections in order (cache-prefix friendly: invariant header first,
    per-call payload after):

      1. STOP DECISION header + decision rubric.
      2. Stop pose block (stop_id, pose, alt, heading, step_idx).
      3. (optional) Judge extension request block when the cross-
         reasoner judge emitted ``request_second_pass`` on the
         prior round. Omitted entirely on the first pass so round-0
         packets carry no extension block and the vLLM APC cache hits.
      3b. (block "0." in the header) The objects segmented at this stop: one runtime row each,
         with label, colour votes, position, and the ground it sits
         on. Every one is a legal candidate.
      4. One block per observation with the examiner's per-leaf
         verdicts (passed / failed / unknown), confidence, and
         one-line reasoning. In the no-examiner arm
         (``examiner_enabled=False``) the block lists the observation
         and its leaves and no verdict lines, under a header that says
         no examiner ran.
      5. The reasoner's Question forest with per-node atomic and
         sweep evidence, ready for ``submit_high_level_scores``.

    Section 1's wording stays abstract to avoid teaching to the test;
    no episode-specific vocabulary.
    """
    pose_repr = _format_xy(pose_xy)
    parts: list[str] = [
        _STOP_DECISION_HEADER if examiner_enabled else _STOP_DECISION_HEADER_NO_EXAMINER
    ]
    parts.append(
        "--- Stop ---\n"
        f"  stop_id={stop_id}\n"
        f"  pose_xy={pose_repr}\n"
        f"  alt_m={float(alt_m):.0f}\n"
        f"  heading_deg={float(heading_deg):.0f}\n"
        f"  step_idx={int(step_idx)}"
    )
    ext_block = _render_prior_extension_request_block(prior_extension_request)
    if ext_block:
        parts.append(ext_block)
    parts.append(_render_detections_in_view_block(detections_in_view))
    parts.append(
        "\n--- Examiner results on your observations ---"
        if examiner_enabled
        else "\n--- Your observations at this stop (no examiner in this arm) ---"
    )
    if observations_with_verdicts:
        evidence_map = dict(mllm_evidence_by_leaf or {})
        for i, obs_with_verdict in enumerate(observations_with_verdicts):
            parts.append(f"\nobservation {i}:")
            parts.append(
                _render_observation_verdict_block(
                    obs_with_verdict,
                    mllm_evidence_by_leaf=evidence_map,
                    with_verdict=examiner_enabled,
                )
            )
    else:
        parts.append("  (no observations of yours at this stop.)")
    parts.append("\n--- Question forest to score ---")
    parts.append(
        _render_question_tree_block(
            questions=list(questions or []),
            candidate_fids=list(candidate_fids or []),
            atomic_rollup_by_fid=atomic_rollup_by_fid,
            sweep_by_fid=sweep_by_fid,
            scene_scout_by_fid=scene_scout_by_fid,
        )
    )
    parts.append(
        "\nWhat is your call? submit_high_level_scores / record_evidence / carry on."
    )
    return "\n".join(parts)


def combine_split_bindings(receipt: dict | None) -> dict:
    """Collapse ``{resolved_bindings, unresolved_bindings}`` into a single
    ``{bindings, unresolved}`` list downstream consumers read.

    The reasoner emits the schema's two non-nullable arrays; the rest of
    the pipeline (tour synthesizer, runtime per-stop examiner,
    dashboard, SPA) reads a single combined ``bindings`` list. Each
    resolved entry carries its ``candidates`` list verbatim, in the
    reasoner agent's order (index 0 = its best); unresolved entries
    carry no ``candidates`` key.

    Returns the input dict augmented in place with ``bindings`` and
    ``unresolved`` keys. Idempotent: if ``bindings`` already exists,
    returns the receipt unchanged.
    """
    if not isinstance(receipt, dict):
        return {"bindings": [], "unresolved": []}
    if "bindings" in receipt and isinstance(receipt["bindings"], list):
        # Already in flattened shape (e.g. read from a checkpointed run).
        return receipt
    bindings: list[dict] = []
    for b in receipt.get("resolved_bindings") or []:
        if not isinstance(b, dict):
            continue
        candidates = clean_candidate_list(b.get("candidates"))
        # If the resolved binding lost every candidate during
        # cleaning, demote to unresolved so downstream consumers
        # don't see a "resolved" binding with no fids.
        if not candidates:
            bindings.append(
                {
                    "name": b.get("name"),
                    "status": "unresolved",
                    "evidence_kind": "unresolved",
                    "reason": (
                        (b.get("reason") or "")
                        + " [resolver emitted no valid candidates]"
                    ).strip(),
                }
            )
            continue
        bindings.append(
            {
                "name": b.get("name"),
                "status": "resolved",
                "candidates": candidates,
                "evidence_kind": b.get("evidence_kind"),
                "reason": b.get("reason"),
            }
        )
    unresolved_names: list[str] = []
    for b in receipt.get("unresolved_bindings") or []:
        if not isinstance(b, dict):
            continue
        name = b.get("name")
        bindings.append(
            {
                "name": name,
                "status": "unresolved",
                "evidence_kind": "unresolved",
                "reason": b.get("reason"),
            }
        )
        if isinstance(name, str) and name.strip():
            unresolved_names.append(name.strip())
    # Pick up any resolved entries that were demoted to unresolved by
    # the empty-candidates branch above; their names belong in the
    # unresolved list too.
    for b in bindings:
        if (
            isinstance(b, dict)
            and b.get("status") == "unresolved"
            and isinstance(b.get("name"), str)
            and b["name"].strip()
            and b["name"].strip() not in unresolved_names
        ):
            unresolved_names.append(b["name"].strip())
    receipt["bindings"] = bindings
    receipt["unresolved"] = unresolved_names
    # Normalise open_questions: ensure the key exists as a list so
    # downstream readers (reasoner_report builder, briefer, SPA)
    # don't have to defensive-check for absence.
    oqs = receipt.get("open_questions") or []
    if not isinstance(oqs, list):
        oqs = []
    receipt["open_questions"] = oqs
    return receipt


# ---------------------------------------------------------------------------
# Stage-1 JSON schema (one-shot structured output)
# ---------------------------------------------------------------------------

STAGE1_PLAN_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "target_noun",
        "target_habitat",
        "rough_plan",
        "anchors",
        "sam_concepts",
        "discriminators",
    ],
    "properties": {
        "target_noun": {
            "type": "string",
            "description": "The thing the drone is looking for, in the operator's words.",
        },
        "target_habitat": {
            "type": "string",
            "description": (
                "Short tile-relative phrase distinguishing this reasoner's "
                "target from a generic instance of target_noun. Not a generic "
                "habitat description."
            ),
        },
        "rough_plan": {
            "type": "string",
            "description": (
                "2-5 sentences interpreting the instruction: where on the tile "
                "the target sits and which named anchors to look up next stage."
            ),
        },
        "anchors": {
            "type": "array",
            "description": (
                "Named places to ground in Stage 2. Only what you actually plan "
                "to look up; not every noun in the instruction."
            ),
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "name_or_concept", "kind", "role"],
                "properties": {
                    "label": {"type": "string"},
                    "name_or_concept": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": [
                            "named_osm",
                            "visual_class",
                            "terrain",
                            "none",
                        ],
                    },
                    "role": {
                        "type": "string",
                        "enum": ["target", "context"],
                    },
                },
            },
        },
        "sam_concepts": {
            "type": "array",
            "description": (
                "Visual classes the open-vocabulary segmentation model "
                "should segment, each tagged with a role so downstream "
                "scouts can triage detections. Pooled across "
                "reasoners; a single SAM pass covers the union. "
                "Class strings must name attributes the active "
                "sensor rig can resolve. Atomize compound "
                "descriptions: every conjunct of a 'with X and Y' / "
                "'between L and M' / multi-attribute list becomes "
                "its own entry. Proper nouns are NOT SAM classes; "
                "emit the generic-noun form with role=anchor and "
                "put the proper name in ``discriminators`` with "
                "kind=``named``."
            ),
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["class", "role"],
                "properties": {
                    "class": {
                        "type": "string",
                        "description": (
                            "One natural-language phrase: head noun "
                            "plus any modifiers folded into the same "
                            "string. SAM-segmentable visual class "
                            "only; never a proper name."
                        ),
                    },
                    "role": {
                        "type": "string",
                        "enum": ["target", "anchor"],
                        "description": (
                            "'target' for the head-noun class "
                            "describing the target itself; "
                            "'anchor' for either a target sub-part "
                            "(the operator's named feature on the "
                            "target, e.g. a colour-qualified roof or "
                            "wall) or a generic-noun class used as "
                            "spatial reference for an OSM-name lookup."
                        ),
                    },
                },
            },
        },
        "discriminators": {
            "type": "array",
            "description": (
                "Short phrases the operator used to single this "
                "target out from same-class siblings. The runtime "
                "scout citation gate requires every ``target_yes`` "
                "verdict to substring-cite at least one entry, so "
                "include EVERY distinguishing phrase the operator "
                "uses — appearance attributes, spatial relations "
                "rendered as generic phrases, and proper-noun "
                "anchors. Conjunctive lists decompose to one entry "
                "per conjunct. Keep each phrase short (≤6 words) "
                "and copy the operator's wording where possible."
            ),
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["phrase", "kind"],
                "properties": {
                    "phrase": {
                        "type": "string",
                        "description": (
                            "One short distinguishing phrase as the operator wrote it."
                        ),
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["attribute", "spatial", "named"],
                        "description": (
                            "'attribute' for appearance / material "
                            "clauses; 'spatial' for generic "
                            "prepositional relations (next to, "
                            "across from, between); 'named' for "
                            "proper-noun anchors (road names, "
                            "landmark names, water-body names)."
                        ),
                    },
                },
            },
        },
    },
}
