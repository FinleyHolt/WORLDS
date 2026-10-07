"""Find and Inspect: the two read-only retrieval tools over the Structured World State.

A city-scale prior holds thousands of objects and few bear on a hypothesis,
so the agents reach the graph through two retrieval tools (paper §III-B,
"Agentic retrieval"). Find (``search_features``) returns the identifiers of
objects matching a description, filtered by name, tag, class, provenance
(prior or runtime), size, and spatial relation to one or more anchors.
Inspect (``get_feature_context``) returns the stored information for one
identifier: its attributes, neighbouring objects with distances and
bearings, relations, and observation context. Neither writes the graph. The
Reasoners call both at Ground and in their stop rounds, and so does the
Examiner.

The modules, in reading order:

- ``context``: ``ToolContext``, what a call reads (the tile's prior
  features, the one graph, the drone's pose), and the tile line the
  Interpret packet opens with;
- ``index``: the text index Find matches against (each object's searchable
  text, query words, colour ordering, the IDF-weighted relevance score);
- ``fuzzy``: Find's fallback when no row passes every filter and no
  anchor is given;
- ``anchors``: Find's spatial filter, the objects in a relation, radius or
  direction from one or more anchors;
- ``find``: Find;
- ``inspect_feature``: Inspect;
- ``schemas``: the two tools' schemas as the model is served them;
- ``dispatch``: one tool call by name, and the JSON string the model reads.

Both tools report bearings and directions on the graph's one compass,
``worlds.sws.spatial`` (a larger row is further north).

The tool names, their arguments and the keys of their results are what the
prompts teach, and every module here is one of the run manifest's prompt
sources.
"""

from __future__ import annotations

from worlds.search.llm.tools.context import ToolContext, get_graph_summary
from worlds.search.llm.tools.dispatch import dispatch_tool
from worlds.search.llm.tools.find import search_features
from worlds.search.llm.tools.index import unmatched_query_tokens
from worlds.search.llm.tools.inspect_feature import axis_ends_rc, get_feature_context
from worlds.search.llm.tools.schemas import OPENAI_GRAPH_TOOLS

__all__ = [
    "OPENAI_GRAPH_TOOLS",
    "ToolContext",
    "axis_ends_rc",
    "dispatch_tool",
    "get_feature_context",
    "get_graph_summary",
    "search_features",
    "unmatched_query_tokens",
]
