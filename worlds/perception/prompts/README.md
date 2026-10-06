# worlds/perception/prompts: perception data assets

Static data the perception code reads (not Python), from the source tree: the
package installs editable (the top-level README's Installation), and a built
wheel does not carry this file.

- `class_hint_map.json`: the lookup `worlds/perception/class_hint.py` reads
  to map a detection's free-form label to the graph category its OSM feature
  files under (`worlds/sws/osm_prior.py::CATEGORIES`: `buildings`, `roads`,
  `leisure`, ...; an unmatched label lands in `pois`).
