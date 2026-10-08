# The OpenStreetMap prior

`citynav_2m_osmv3/` is the prior every CityNav number in the paper was
measured on: one `<block>_features.json` per SensatUrban block (OSM geometry
in CityNav's local metric frame, every OSM tag verbatim, rasterized at 2 m)
and its `<block>_meta.json` (block bounds, grid, georeference residuals).
It holds 8,450 OSM objects over 34 blocks and nothing from CityRefer: no
object names, descriptions, types, or target positions.

## Where the prior came from

Each `<block>_meta.json` carries a `provenance` block, and it records this
much:

| Field | Birmingham (12 blocks) | Cambridge (22 blocks) |
| --- | --- | --- |
| `osm_cache`: the OSM extract the rows were cut from | `birmingham_osm_local.geojson`, 3,599 records | `cambridge_osm_local.geojson`, 17,745 records |
| `osm_cache_sha256` | `8668258ca545…` | `5bb99d7dc173…` |
| `georef`: the fit from the extract's frame to CityNav's local metric frame | `birmingham_georef.json`: scale 1.000059, rotation 0.051° | `cambridge_georef.json`: scale 1.000300, rotation −0.023° |
| leave-one-out residual (median / p90 / max) | 0.89 / 1.66 / 2.13 m | 1.12 / 1.85 / 2.02 m |
| `acceptance_fraction_5m`, `passed` | 0.84, true | 0.835, true |
| `baked_at_utc`, `bake_git_sha` | 2026-08-17, `552b2491` | 2026-08-17, `552b2491` |

The extracts are OpenStreetMap exports (`fetched_at_utc`, the export date,
is null). They, the georeference files and their reports, and the rows here
come from the tile builder in a separate repository, at commit `552b2491`
(`bake_git_sha`); this release ships the rows.

## The runtime bake

`scripts/bake_data.sh` (step 2) turns it into the runtime bake
`citynav_2m_osmv3_v1/`: the grouped features and meta per block, with
`bake_provenance.json` beside them; an episode builds its Structured World
State graph from them at load. Each baked block stamps
`bake.v1_features.features_set_sha256` over the source files; the paper's bake reads
`0a69a5ffe1cff8a31da8f780d87e493b87e78ed79dabf7187a7108a0fe6b015d`
(`tests/citynav/test_prior_is_osm_only.py` checks it).

The field study's twin bakes the same way: `scripts/bake_stanford.sh` turns
`roble/`, the OSM-only prior of Stanford's Roble Field district, into
`roble_v1/`, which `configs/stanford.yaml` flies. Neither ships, and neither
does that district's ortho.

Map data © OpenStreetMap contributors, available under the
[Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
This directory is a derived database and is distributed under the ODbL; the
rest of the repository is MIT.
