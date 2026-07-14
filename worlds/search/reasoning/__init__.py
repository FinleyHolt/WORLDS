"""Structured world-state reasoning engine for agentic robotic search.

K parallel Reasoners each run the Interpret-Ground-Ask loop over the
current tile, deterministic validators police every structured interface
they commit, and the multimodal Examiner (``examiner_agent.py``) inspects
the imagery behind each candidate and returns a per-(object, predicate)
Pass/Fail/Unknown verdict. A Grader (``grader_agent.py``) assigns each
reasoner's plan a 5-level ordinal quality, a Judge adjudicates the final
target, tour synthesis turns the accepted plan into a waypoint tour, and a
Compactor distils the turn's evidence for the next turn.
"""
