"""The search state's concept union is the one the segmenter holds.

A flight's compiles grow the segmenter's concepts; the state grows with
them in the same order, so a delta compile that continues the alive
Reasoners is served the mission's union. A compile that returns no union
(no Reasoner kept) leaves the state's union as it was.
"""

from __future__ import annotations

from tests.wire import map_object, reasoner_record


class _Compiler:
    """Answers each compile with the next scripted result and records the
    union a delta compile is served."""

    vllm_url, api_key, model, sensor_description = "http://serve.invalid/v1", "", "m", ""

    def __init__(self, results):
        self.results, self.served = list(results), []

    def compile(self, _ci, **kw):
        self.served.append(kw.get("sam_concept_union"))
        return self.results.pop(0)


def _result(union):
    return {"reasoners": [], "ensemble": {"launch_l": 5, "alive_rids": [], "broken_rids": []},
            **({"sam_concepts_union": union} if union is not None else {})}


def _delta(loop):
    return loop.update_compile(step_idx=1, pose_xy=(10.0, 10.0), altitude_m=120.0,
                               heading_deg=0.0, instruction="Revised: north of it.", delta=True)


def test_a_compile_grows_the_union_and_an_empty_one_keeps_it(engine):
    compiler = _Compiler([_result(None), _result(["tree", "car"]), _result(None)])
    asked = {"target_fid": "parking_3", "question_ids": ["r0::q1"]}
    record = reasoner_record(0, target_noun="car", concepts=["car", "road"], observations=[asked],
                             questions=[{"id": "r0::q1", "kind": "leaf", "text": "is it red?",
                                         "referent_fid": "parking_3"}])
    loop = engine([map_object("parking_3", (10, 20), cls="parking", half=1)],
                  reasoners=[record], compiler=compiler)
    pushed = []
    loop._sam_concept_setter = pushed.append
    assert loop.state.sam_concepts == ["car", "road"]

    _delta(loop)  # continues the alive Reasoner; the compile keeps none
    assert compiler.served == [["car", "road"]]
    assert loop.state.sam_concepts == ["car", "road"]

    loop.state.reasoner_alive_rids = set()
    _delta(loop)  # none alive: a fresh compile, whose union adds "tree"
    _delta(loop)  # a fresh compile that returns no union
    assert compiler.served == [["car", "road"], None, None]
    assert loop.state.sam_concepts == ["car", "road", "tree"]
    assert pushed[-1] == ["car", "road", "tree"]
