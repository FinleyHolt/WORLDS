"""A follow-on compile reuses the live Reasoners and keeps the episode's concept union.

The flight harness's revised instruction (``update_compile(delta=True)``)
continues each armed Reasoner's conversation into Ground and Ask without a
new Interpret. The union the segmenter holds is frozen for the episode: a
Reasoner the first turn's race culled has no conversation to continue, and
its concepts stay in the union all the same. Each continued Reasoner's
record keeps its seed.
"""

from __future__ import annotations

import json
import threading

from worlds.search import search_loop as sl

EXTRA = ["crate", "barrel", "bench", "kiosk", "tent"]


def test_a_follow_on_compile_keeps_the_concept_union(wire, monkeypatch):
    serve = wire.serve
    lock, served = threading.Lock(), []
    interpret = serve.script["interpret"]

    def one_concept_each(body):
        message = interpret(body)
        plan = json.loads(message["content"])
        with lock:
            plan["sam_concepts"].append({"class": EXTRA[len(served)], "role": "anchor"})
            served.append(EXTRA[len(served)])
        return dict(message, content=json.dumps(plan))

    serve.script["interpret"] = one_concept_each

    orig = sl.SearchLoop.update_compile
    results = []

    def twice(self, **kw):
        out = orig(self, **kw)
        if not results and out is not None:
            results.append(out)
            pushed = []
            setter, self._sam_concept_setter = self._sam_concept_setter, pushed.append
            out = orig(self, **dict(kw, instruction="Revised: look north of it.", delta=True))
            self._sam_concept_setter = setter
            results.append((out, pushed))
        return out

    monkeypatch.setattr(sl.SearchLoop, "update_compile", twice)
    assert wire.run() == 0

    first, (follow_on, pushed) = results
    union = first["sam_concepts_union"]
    assert set(EXTRA) <= set(union)
    # Interpret ran once per Reasoner, on the first turn only.
    assert len(serve.bodies("interpret")) == len(EXTRA)
    # The follow-on turn re-armed only the Reasoners the race kept.
    assert len(follow_on["reasoners"]) == 3
    # Each continued Reasoner keeps its seed, so a resume of this turn sends it.
    seeds = {r["reasoner_id"]: r["seed"] for r in first["reasoners"]}
    assert all(r["seed"] == seeds[r["reasoner_id"]] is not None for r in follow_on["reasoners"])
    assert follow_on["sam_concepts_union"] == union
    # The turn's tour.json carries the union it flew, which resume restores.
    (tour,) = wire.out.rglob("compile/turn_*/tour.json")
    assert json.loads(tour.read_text())["sam_concepts_union"] == union
    assert pushed == [union]
    # Ask on the follow-on turn is served the episode's union.
    asks = serve.user_texts("ask")
    assert all(c in asks[-1] for c in EXTRA)
