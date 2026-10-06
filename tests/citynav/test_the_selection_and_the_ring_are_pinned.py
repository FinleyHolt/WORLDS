"""Two numbers every result stands on are pinned to their values: which
episodes a selection names, and where the success ring's edge falls.

The selection. The shared 1,000 is ``(seed 1234, offset 2656, limit 1000)``
over ``test_unseen``'s 5,311 rows, and the shuffle is Python's
``random.Random(seed).shuffle``. A change to Python's shuffle, to the seed's
use, or to the order offset and limit apply in would select other episodes
under the same command with nothing failing, so the permutation over the
split's row indices is pinned here by its first five and by a hash of the
whole. (``tests/citynav/test_split_is_the_papers.py`` pins the same selections
over the real split file when it is fetched.)

The ring. Upstream CityNav (water-cookie/citynav at 372ecbd,
``gsamllavanav/evaluate.py::eval_goal_predictor``) counts a success as
``dist <= args.success_dist`` with ``success_dist`` 20 m and ``dist`` the
2-D Euclidean norm (``space.Point2D.dist_to``): a final pose exactly 20 m
from the target succeeds, and one a floating-point step further fails. The
scorer and the readers that measure against the ring keep that edge.
"""

from __future__ import annotations

import hashlib
import math

import pytest

from benchmarks.citynav import episodes
from benchmarks.citynav.analysis import candidate_coverage
from benchmarks.citynav.scoring import score_goal_prediction_citynav_native

N_TEST_UNSEEN = 5311
SHARED = dict(seed=1234, offset=2656, limit=1000)


def _sha(indices: list[int]) -> str:
    return hashlib.sha1(",".join(map(str, indices)).encode()).hexdigest()[:12]


def test_the_shared_1000_is_the_pinned_permutation_of_the_split():
    picked = episodes.select_shard(list(range(N_TEST_UNSEEN)), **SHARED)
    assert picked[:5] == [782, 867, 1049, 1574, 3767]
    assert (len(picked), _sha(picked)) == (1000, "a8391736e866")


def test_the_full_split_is_the_same_shuffle_and_the_shared_1000_a_slice_of_it():
    full = episodes.select_shard(list(range(N_TEST_UNSEEN)), seed=1234, offset=0, limit=0)
    assert full[:5] == [1395, 1954, 1483, 303, 1934]
    assert (len(full), _sha(full)) == (N_TEST_UNSEEN, "bef905e3101e")
    assert sorted(full) == list(range(N_TEST_UNSEEN))
    assert episodes.select_shard(list(range(N_TEST_UNSEEN)), **SHARED) == full[2656:3656]
    # Two sites sharing the seed carve disjoint slices of the one order.
    head = episodes.select_shard(list(range(N_TEST_UNSEEN)), seed=1234, offset=0, limit=2656)
    assert head == full[:2656] and not set(head) & set(full[2656:3656])


def test_the_shuffle_is_over_the_enumerated_rows_the_cli_hands_it():
    rows = [{"row": i} for i in range(N_TEST_UNSEEN)]
    picked = episodes.select_shard(list(enumerate(rows)), **SHARED)
    assert [i for i, _ in picked][:5] == [782, 867, 1049, 1574, 3767]
    assert all(row == {"row": i} for i, row in picked)


EDGE = 20.0
PAST_EDGE = math.nextafter(EDGE, math.inf)


@pytest.mark.parametrize("pose, sr", [
    ((12.0, 16.0), 1),            # 3-4-5: exactly 20 m
    ((0.0, EDGE), 1),
    ((0.0, PAST_EDGE), 0),        # one floating-point step past the edge
    ((0.0, 19.999), 1),
    ((0.0, 20.001), 0),
])
def test_the_ring_includes_its_edge_as_upstream_does(pose, sr):
    m = score_goal_prediction_citynav_native(
        final_pos_xy=pose, pred_xy=pose, target_xy=(0.0, 0.0),
        pos_trajectory=[(100.0, 100.0), pose], pred_trajectory=[pose], success_dist_m=20.0,
    )
    assert (m["SR"], m["OSR"], m["sr_pos_to_goal"], m["sr_pred_to_goal"], m["osr_pred_to_goal"]) == (sr,) * 5
    assert m["NE"] == round(math.hypot(*pose), 2)
    assert (m["spl_pos"] > 0) == bool(sr)


def test_the_oracle_ring_reads_the_whole_path_at_the_same_edge():
    on_edge = score_goal_prediction_citynav_native(
        final_pos_xy=(0.0, 80.0), pred_xy=(0.0, 80.0), target_xy=(0.0, 0.0),
        pos_trajectory=[(0.0, 100.0), (0.0, EDGE), (0.0, 80.0)],
    )
    past = score_goal_prediction_citynav_native(
        final_pos_xy=(0.0, 80.0), pred_xy=(0.0, 80.0), target_xy=(0.0, 0.0),
        pos_trajectory=[(0.0, 100.0), (0.0, PAST_EDGE), (0.0, 80.0)],
    )
    assert (on_edge["SR"], on_edge["OSR"], past["SR"], past["OSR"]) == (0, 1, 0, 0)


@pytest.mark.parametrize("xy, covered", [((0.0, EDGE), "covered"), ((0.0, PAST_EDGE), "uncovered")])
def test_the_coverage_reader_measures_against_the_same_edge(tmp_path, xy, covered):
    record = {"alive_reasoner_candidates": {"0": [{"target_fid": "buildings_1"}]},
              "candidate_world_xy": {"buildings_1": list(xy)}}
    row = {"target_xy": [0.0, 0.0], "map_name": "birmingham_block_1"}
    assert candidate_coverage.coverage(record, row, tmp_path, 20.0) == covered
