# worlds/sws/ingest — offline graph bake

Offline ingest: prebake the prior SWS `ObjectGraph` plus its mask sidecars once
per tile so per-episode runs load the graph instead of rebuilding it. Run via
`scripts/bake_data.sh`.

- `bake_graphs.py` — walk the baked tiles, build each block's prior graph from
  `features.json`, and write the graph `.npz` plus the co-located
  `_mask_cache.npz` sidecar the runtime loader attaches.
