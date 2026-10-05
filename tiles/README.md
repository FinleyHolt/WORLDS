# The OpenStreetMap prior

`citynav_2m_osmv3/` is the prior every CityNav number in the paper was
measured on: one `<block>_features.json` per SensatUrban block (OSM geometry
in CityNav's local metric frame, every OSM tag verbatim, rasterized at 2 m)
and its `<block>_meta.json` (block bounds, grid, georeference residuals).
It holds 8,450 OSM objects over 34 blocks and nothing from CityRefer: no
object names, descriptions, types, or target positions.

`scripts/bake_data.sh` (step 2) turns it into the runtime bake
`citynav_2m_osmv3_v1/`: the Structured World State graph, mask cache, and
scene per block. Each baked block stamps `bake.v1_graph.features_set_sha256`
over these files; the paper's bake reads
`0a69a5ffe1cff8a31da8f780d87e493b87e78ed79dabf7187a7108a0fe6b015d`
(`tests/test_prior_is_osm_only.py` checks it).

The field study's twin bakes the same way: `scripts/bake_stanford.sh` turns
`roble/`, the OSM-only prior of Stanford's Roble Field district, into
`roble_v1/`, which `configs/stanford.yaml` flies. Neither ships, and neither
does that district's ortho.

Map data © OpenStreetMap contributors, available under the
[Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
This directory is a derived database and is distributed under the ODbL; the
rest of the repository is MIT.
