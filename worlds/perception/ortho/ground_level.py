# Per-block ground level (meters): the single source for both
# the nadir ortho view-square sizing (``side = 2*(altitude - GROUND_LEVEL[map])``,
# ``observation.crop_ortho_observation``) and the flight harness's
# above-ground-level. The CityNav block values are the
# lowest-point-percentile ground extraction from each SensatUrban PLY, from
# water-cookie/citynav ``gsamllavanav/mapdata.py`` (MIT, Copyright (c) 2024);
# the local (fieldsite) blocks below are additive.
GROUND_LEVEL = {
    'birmingham_block_8': 9.767633576781428,
    'birmingham_block_5': 9.035724612581797,
    'cambridge_block_4': 37.4447906884959,
    'cambridge_block_32': 37.43283726180316,
    'cambridge_block_2': 37.619963888870764,
    'birmingham_block_10': 8.163523742999931,
    'birmingham_block_4': 12.510308110043573,
    'cambridge_block_12': 41.64058599525279,
    'cambridge_block_14': 43.83640200944717,
    'birmingham_block_9': 9.839007739084987,
    'cambridge_block_25': 40.61091891460477,
    'cambridge_block_9': 38.49224945510375,
    'cambridge_block_17': 35.684234558137426,
    'cambridge_block_27': 40.6977502452132,
    'cambridge_block_8': 41.62273423227555,
    'cambridge_block_28': 31.608505851194376,
    'birmingham_block_3': 13.178169088193988,
    'birmingham_block_6': 8.342005752216762,
    'birmingham_block_1': 10.02721669169363,
    'cambridge_block_18': 39.98595895231467,
    'cambridge_block_26': 42.35843426980253,
    'cambridge_block_33': 38.33041905329609,
    'cambridge_block_10': 34.02419401450328,
    'cambridge_block_21': 36.74889242048286,
    'birmingham_block_0': 16.048856444156698,
    'cambridge_block_22': 34.080272548771816,
    'cambridge_block_16': 36.817109712105065,
    'birmingham_block_12': 4.4762829987220245,
    'birmingham_block_13': 7.38571378212217,
    'birmingham_block_11': 7.368852686277198,
    'birmingham_block_7': 9.069972432079426,
    'cambridge_block_19': 41.064048426704154,
    'cambridge_block_13': 43.69745461677479,
    'cambridge_block_7': 39.464565007249114,
    'cambridge_block_20': 41.84850877729182,
    'cambridge_block_6': 35.84253359519473,
    'cambridge_block_15': 37.940351251848824,
    'cambridge_block_3': 37.80057158222191,
    'birmingham_block_2': 7.0204973115052995,
    'cambridge_block_23': 34.436207572934606
}

# --------------------------------------------------------------------------
# Local (non-upstream) tiles. Additive only: the upstream GROUND_LEVEL
# literals above stay byte-identical to water-cookie/citynav.
# These map names are not SensatUrban blocks — they are built from OSM + SCC
# 2025 survey data. Values are in the tile's local UTM-minus-
# origin frame (meters) with a NAVD88 vertical datum, copied from each tile
# build's cache/ground_level.json.
# --------------------------------------------------------------------------
_LOCAL_GROUND_LEVEL: dict[str, float] = {
    "roble_block_0": 34.849851,
}

GROUND_LEVEL.update(_LOCAL_GROUND_LEVEL)
