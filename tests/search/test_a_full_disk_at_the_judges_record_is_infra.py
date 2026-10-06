"""A disk fault writing the Judge's record raises, so the episode is infra's.

``write_judge_decision`` lands every pass's record and the commit the row
reads. A host that cannot write it (``ENOSPC``) leaves the row without its
commit while the replay still flies the one in memory; the fault raises out
of the write, and ``errors.is_infra_fault`` re-queues the episode instead of
scoring a row that says ``none``.
"""

from __future__ import annotations

import errno
from types import SimpleNamespace

import pytest

from worlds.search import adjudication
from worlds.search.reasoning.errors import is_infra_fault


def test_a_full_disk_at_the_judges_record_raises_as_infra(tmp_path, monkeypatch):
    def full(path, payload):
        raise OSError(errno.ENOSPC, "No space left on device", str(path))

    monkeypatch.setattr(adjudication, "write_commit_decision", full)
    blocks = SimpleNamespace(operator_intel="the red car", parser_decomposition={}, neighbours_block="",
                             alive_reasoner_candidates={0: [{"target_fid": "car_4"}]},
                             runtime_examiner_verdicts=[])
    with pytest.raises(OSError) as raised:
        adjudication.write_judge_decision(
            workdir=tmp_path, decision={"terminal": "submit_final_target", "target_fid": "car_4"},
            extension_idx=0, blocks=blocks, candidate_world_xy={"car_4": [12.0, 34.0]})
    assert is_infra_fault(raised.value)
