"""Structured world-state reasoning engine for agentic robotic search.

L Reasoners launched in parallel each run the Interpret-Ground-Ask loop over
the current tile (the first M whose plans reach a grounded question are kept), deterministic validators police every structured interface
they commit, and the multimodal Examiner (``examiner_agent.py``) inspects
the imagery behind each candidate and returns a per-(object, predicate)
Pass/Fail/Unknown verdict. A deterministic broken filter keeps the plans
whose observations reach a grounded question, tour synthesis turns the kept
plans into one sensing tour, a Judge commits the final target, and a
Compactor shortens a transcript that outgrows its call's budget.
"""
