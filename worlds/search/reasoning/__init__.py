"""Structured world-state reasoning for agentic robotic search.

L Reasoners run Interpret-Ground-Ask over the tile and the first M whose
plans reach a grounded question are kept; deterministic validators police
every structured output; tour synthesis turns the kept plans into one
sensing tour; the multimodal Examiner (``examiner_agent.py``) returns a
Pass/Fail/Unknown verdict per (object, predicate); the Judge commits the
target; a Compactor shortens a transcript that outgrows its call's budget.
"""
