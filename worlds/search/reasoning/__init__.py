"""Structured world-state reasoning engine for agentic robotic search.

K parallel Reasoners each run the Interpret-Ground-Ask loop over the
current tile, deterministic validators police every structured interface
they commit, and a grader scores the resulting candidates. A multimodal
Examiner inspects the imagery behind the survivors, a Judge adjudicates
the final target, tour synthesis turns the accepted plan into a waypoint
tour, and a Compactor distils the turn's evidence for the next turn.
"""
