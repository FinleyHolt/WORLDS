# worlds/perception/prompts: perception data assets

Static data the perception code reads (not Python), shipped as package data.

- `class_hint_map.json`: the lookup `worlds/perception/class_hint.py` reads
  to map a detection's free-form label to its coarse class bucket
  (`buildings`, `roads`, `parking`, ...; an unmatched label lands in `pois`).
