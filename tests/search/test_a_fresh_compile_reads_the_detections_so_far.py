"""A fresh compile's Interpret packet lists the detections flown so far.

Before takeoff the log is empty and the brief is too; a flight that re-tasks
with no Reasoner alive compiles afresh, and its Interpret reads each
detection's label, confidence and source tier, newest last.
"""

from __future__ import annotations

import time

from worlds.search.protocol import EvidenceItem
from worlds.search.reasoning.interpret import render_evidence_brief


def test_the_brief_lists_each_detection_and_nothing_before_takeoff():
    assert render_evidence_brief([]) == ""
    now = time.time()
    log = [EvidenceItem(kind="sensor_update", reference_time=now - 30,
                        raw={"label": "red car", "confidence": 0.8700000047683716}, metadata={"source": "sam"}),
           EvidenceItem(kind="sensor_update", reference_time=now - 300,
                        raw={"label": "van", "confidence": 0.5}, metadata={"source": "sam"})]
    assert render_evidence_brief(log).splitlines() == [
        "- [sensor_update:sam 30s ago] detection 'red car' confidence=0.87",
        "- [sensor_update:sam 5m ago] detection 'van' confidence=0.50",
    ]
