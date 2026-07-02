"""Bayesian per-voxel mask-belief blender.

A tracked detection's footprint drifts a few voxels frame to frame:
camera angle changes, the SAM mask edge flickers, the depth surface
shifts under viewing direction. Replacing the voxel set with each
frame's observation throws away the accumulated shape signal; keeping
a union bloats every merge. We treat each voxel's membership in the
object as a latent Bernoulli and update the posterior via log-odds
addition weighted by the detection's per-frame confidence.

The belief is sparse — stored as ``(voxels: list[[z, r, c]], values:
list[float])`` on :class:`~world_state.graph.model.MapObject.mask_belief`
— and materialised dense only at the boundaries where it matters
(serialization roundtrip, debug rendering). The voxel lattice matches
the classmap fine grid (``classmap.VOXEL_LENGTH_M = 0.5 m``) so the
matcher's SAM voxels and prebake voxels share coordinates with the
belief voxels.

Model (per-voxel)::

    p_i        posterior P(voxel_i ∈ object) before this frame
    obs_i      ∈ {0, 1} whether voxel_i is in the frame's observation
    w          = clamp(detection_confidence * WEIGHT_GAIN, W_MIN, W_MAX)
    δ          = w if obs_i else -w
    logit'     = logit(p_i) + δ
    p'_i       = sigmoid(logit')

Voxels that appear in the frame's observation but not in the prior start
at ``INIT_PRIOR = 0.5``. Voxels that haven't been observed for
``decay_frames`` ticks decay toward ``0.5`` so a long-missed track
doesn't keep a hot mask forever.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Log-odds gain per unit confidence. Picked so a confident 0.9 detection
# shifts logit by ~1.8 (a solid shove from 0.5 to ~0.86) while a weak
# 0.3 frame nudges by ~0.6 (0.5 → ~0.64).
WEIGHT_GAIN = 2.0
W_MIN = 0.1
W_MAX = 3.0

# Clip probabilities so logit(p) never blows up when a voxel saturates.
P_CLIP_LO = 1e-3
P_CLIP_HI = 1.0 - 1e-3

INIT_PRIOR = 0.5

# Voxels below this threshold after an update are dropped from the sparse
# representation so serialisation stays small. A voxel that dips below
# this and then re-appears simply re-enters at ``INIT_PRIOR``, which
# matches the Bernoulli interpretation.
PRUNE_THRESHOLD = 0.05

# Hard-mask threshold for matcher / dashboard consumption.
HARD_MASK_THRESHOLD = 0.5


@dataclass
class MaskBelief:
    """Sparse per-voxel posterior for one tracked detection's volume.

    ``voxels`` is an ``(N, 3)`` int32 array of ``(z_idx, row, col)``
    positions on the 0.5 m fine grid; ``values`` is a parallel ``(N,)``
    float32 array of posteriors in (0, 1). ``grid_shape`` is
    ``(D, H, W)`` on that same fine grid.
    """

    voxels: np.ndarray  # (N, 3) int32
    values: np.ndarray  # (N,) float32
    grid_shape: tuple[int, int, int]

    def __post_init__(self) -> None:
        self.voxels = np.asarray(self.voxels, dtype=np.int32).reshape(-1, 3)
        self.values = np.asarray(self.values, dtype=np.float32).reshape(-1)
        if self.voxels.shape[0] != self.values.shape[0]:
            raise ValueError(
                "MaskBelief voxels/values length mismatch: "
                f"{self.voxels.shape[0]} vs {self.values.shape[0]}"
            )

    def to_sparse_serializable(self) -> tuple[list[list[int]], list[float]]:
        """Pack as the two-list form stored on ``MapObject.mask_belief``.

        Voxel rows serialise as ``[z, r, c]``. Readers that still expect
        ``[r, c]`` pairs will choke; the schema bump is intentional.
        """
        return (
            [[int(z), int(r), int(c)] for z, r, c in self.voxels],
            [float(v) for v in self.values],
        )

    @classmethod
    def from_sparse_serializable(
        cls,
        pair: tuple[list[list[int]], list[float]],
        grid_shape: tuple[int, int, int],
    ) -> "MaskBelief":
        voxels, values = pair
        return cls(
            voxels=np.asarray(voxels, dtype=np.int32).reshape(-1, 3)
            if voxels
            else np.empty((0, 3), dtype=np.int32),
            values=np.asarray(values, dtype=np.float32)
            if values
            else np.empty((0,), dtype=np.float32),
            grid_shape=grid_shape,
        )

def _detection_weight(confidence: float) -> float:
    """Confidence → log-odds shove magnitude. Clamped so no single frame
    can dominate a well-supported track."""
    return float(min(W_MAX, max(W_MIN, confidence * WEIGHT_GAIN)))


# Threshold (in voxels) above which the dense-tile path stops amortising the
# sparse-path cost. The dense path allocates ``bbox_d * bbox_h * bbox_w``
# floats per update; the sparse path scales with the number of non-zero
# voxels in ``prior ∪ obs``. Same numerical cap as the 2D version; 3D
# bbox volumes for typical detections (≤ 16x16x32) stay well under.
_DENSE_BBOX_VOLUME_CAP = 16_384
_DENSE_BBOX_OVERHEAD = 8.0


def update_mask_belief(
    prior: MaskBelief | None,
    observation_voxels: np.ndarray,
    *,
    confidence: float,
    grid_shape: tuple[int, int, int],
    shrink_on_miss: bool = False,
) -> MaskBelief:
    """Fold a new frame's voxel observation into the sparse posterior.

    Voxels in the observation that weren't in the prior enter at
    ``INIT_PRIOR`` and then get shoved by ``+w``. Prior voxels outside
    the observation get ``-w`` (``shrink_on_miss=True``) or are left
    untouched (default).

    ``observation_voxels`` is ``(N, 3)`` int32 ``(z, r, c)`` rows on the
    fine grid. Duplicates within the input are tolerated (treated as one
    observation per unique voxel).
    """
    obs = np.asarray(observation_voxels, dtype=np.int32).reshape(-1, 3)
    if obs.shape[0]:
        obs = np.unique(obs, axis=0)
    w = float(_detection_weight(confidence))

    prior_voxels = prior.voxels if (prior is not None and prior.voxels.size) else None
    prior_values = prior.values if (prior is not None and prior.values.size) else None

    if prior_voxels is None and obs.shape[0] == 0:
        return MaskBelief(
            voxels=np.empty((0, 3), dtype=np.int32),
            values=np.empty((0,), dtype=np.float32),
            grid_shape=grid_shape,
        )

    # Union bbox over (prior ∪ obs). Empty side contributes no bound.
    have_any = False
    z_min = z_max = r_min = r_max = c_min = c_max = 0
    if prior_voxels is not None and prior_voxels.size:
        z_min = int(prior_voxels[:, 0].min()); z_max = int(prior_voxels[:, 0].max())
        r_min = int(prior_voxels[:, 1].min()); r_max = int(prior_voxels[:, 1].max())
        c_min = int(prior_voxels[:, 2].min()); c_max = int(prior_voxels[:, 2].max())
        have_any = True
    if obs.shape[0]:
        if have_any:
            z_min = min(z_min, int(obs[:, 0].min()))
            z_max = max(z_max, int(obs[:, 0].max()))
            r_min = min(r_min, int(obs[:, 1].min()))
            r_max = max(r_max, int(obs[:, 1].max()))
            c_min = min(c_min, int(obs[:, 2].min()))
            c_max = max(c_max, int(obs[:, 2].max()))
        else:
            z_min = int(obs[:, 0].min()); z_max = int(obs[:, 0].max())
            r_min = int(obs[:, 1].min()); r_max = int(obs[:, 1].max())
            c_min = int(obs[:, 2].min()); c_max = int(obs[:, 2].max())
            have_any = True

    if not have_any:
        return MaskBelief(
            voxels=np.empty((0, 3), dtype=np.int32),
            values=np.empty((0,), dtype=np.float32),
            grid_shape=grid_shape,
        )

    bbox_d = z_max - z_min + 1
    bbox_h = r_max - r_min + 1
    bbox_w = c_max - c_min + 1
    bbox_volume = bbox_d * bbox_h * bbox_w
    universe_size = (
        0 if prior_voxels is None else int(prior_voxels.shape[0])
    ) + int(obs.shape[0])

    use_sparse = (
        bbox_volume > _DENSE_BBOX_VOLUME_CAP
        and bbox_volume > _DENSE_BBOX_OVERHEAD * max(1, universe_size)
    )
    if use_sparse:
        return _update_sparse(
            prior_voxels,
            prior_values,
            obs,
            w=w,
            grid_shape=grid_shape,
            shrink_on_miss=shrink_on_miss,
        )
    return _update_dense_tile(
        prior_voxels,
        prior_values,
        obs,
        z_min=z_min,
        r_min=r_min,
        c_min=c_min,
        bbox_d=bbox_d,
        bbox_h=bbox_h,
        bbox_w=bbox_w,
        w=w,
        grid_shape=grid_shape,
        shrink_on_miss=shrink_on_miss,
    )


def _update_dense_tile(
    prior_voxels: np.ndarray | None,
    prior_values: np.ndarray | None,
    obs: np.ndarray,
    *,
    z_min: int,
    r_min: int,
    c_min: int,
    bbox_d: int,
    bbox_h: int,
    bbox_w: int,
    w: float,
    grid_shape: tuple[int, int, int],
    shrink_on_miss: bool = False,
) -> MaskBelief:
    """Dense-tile vectorised update across a small 3D bbox."""
    dense_prior = np.full((bbox_d, bbox_h, bbox_w), INIT_PRIOR, dtype=np.float32)
    in_prior = np.zeros((bbox_d, bbox_h, bbox_w), dtype=bool)
    if prior_voxels is not None and prior_voxels.size and prior_values is not None:
        pz = prior_voxels[:, 0] - z_min
        pr = prior_voxels[:, 1] - r_min
        pc = prior_voxels[:, 2] - c_min
        dense_prior[pz, pr, pc] = prior_values
        in_prior[pz, pr, pc] = True

    dense_obs = np.zeros((bbox_d, bbox_h, bbox_w), dtype=bool)
    if obs.shape[0]:
        oz = obs[:, 0] - z_min
        orr = obs[:, 1] - r_min
        oc = obs[:, 2] - c_min
        dense_obs[oz, orr, oc] = True

    universe = in_prior | dense_obs

    p_clip = np.clip(dense_prior, P_CLIP_LO, P_CLIP_HI)
    logit_p = np.log(p_clip / (1.0 - p_clip))
    neg_delta = -w if shrink_on_miss else 0.0
    delta = np.where(dense_obs, w, neg_delta).astype(np.float32)
    p_new = 1.0 / (1.0 + np.exp(-(logit_p + delta)))

    keep = universe & (p_new >= PRUNE_THRESHOLD)
    if not keep.any():
        return MaskBelief(
            voxels=np.empty((0, 3), dtype=np.int32),
            values=np.empty((0,), dtype=np.float32),
            grid_shape=grid_shape,
        )
    zs, rs, cs = np.where(keep)
    values = p_new[zs, rs, cs].astype(np.float32)
    voxels = np.stack(
        [zs + z_min, rs + r_min, cs + c_min], axis=1
    ).astype(np.int32)
    return MaskBelief(voxels=voxels, values=values, grid_shape=grid_shape)


def _update_sparse(
    prior_voxels: np.ndarray | None,
    prior_values: np.ndarray | None,
    obs: np.ndarray,
    *,
    w: float,
    grid_shape: tuple[int, int, int],
    shrink_on_miss: bool = False,
) -> MaskBelief:
    """Sparse numpy update for fragmented priors over a huge 3D bbox."""
    blocks_zrc: list[np.ndarray] = []
    blocks_priorval: list[np.ndarray] = []
    blocks_in_prior: list[np.ndarray] = []
    blocks_in_obs: list[np.ndarray] = []

    if prior_voxels is not None and prior_voxels.size and prior_values is not None:
        blocks_zrc.append(prior_voxels.astype(np.int64))
        blocks_priorval.append(prior_values.astype(np.float32))
        blocks_in_prior.append(np.ones(prior_voxels.shape[0], dtype=bool))
        blocks_in_obs.append(np.zeros(prior_voxels.shape[0], dtype=bool))
    if obs.shape[0]:
        blocks_zrc.append(obs.astype(np.int64))
        blocks_priorval.append(np.full(obs.shape[0], INIT_PRIOR, dtype=np.float32))
        blocks_in_prior.append(np.zeros(obs.shape[0], dtype=bool))
        blocks_in_obs.append(np.ones(obs.shape[0], dtype=bool))

    if not blocks_zrc:
        return MaskBelief(
            voxels=np.empty((0, 3), dtype=np.int32),
            values=np.empty((0,), dtype=np.float32),
            grid_shape=grid_shape,
        )

    stacked = np.concatenate(blocks_zrc, axis=0)
    stacked_prior = np.concatenate(blocks_priorval, axis=0)
    stacked_in_prior = np.concatenate(blocks_in_prior, axis=0)
    stacked_in_obs = np.concatenate(blocks_in_obs, axis=0)

    unique_zrc, inverse = np.unique(stacked, axis=0, return_inverse=True)
    n_unique = unique_zrc.shape[0]
    merged_prior = np.full(n_unique, INIT_PRIOR, dtype=np.float32)
    merged_in_prior = np.zeros(n_unique, dtype=bool)
    merged_in_obs = np.zeros(n_unique, dtype=bool)

    # When a voxel appears in both prior and obs, keep the prior value. Sort
    # so in_prior entries come last; the final scatter write wins.
    order = np.argsort(~stacked_in_prior, kind="stable")
    merged_prior[inverse[order]] = stacked_prior[order]
    np.logical_or.at(merged_in_prior, inverse, stacked_in_prior)
    np.logical_or.at(merged_in_obs, inverse, stacked_in_obs)

    universe = merged_in_prior | merged_in_obs
    p_clip = np.clip(merged_prior, P_CLIP_LO, P_CLIP_HI)
    logit_p = np.log(p_clip / (1.0 - p_clip))
    neg_delta = -w if shrink_on_miss else 0.0
    delta = np.where(merged_in_obs, w, neg_delta).astype(np.float32)
    p_new = (1.0 / (1.0 + np.exp(-(logit_p + delta)))).astype(np.float32)

    keep = universe & (p_new >= PRUNE_THRESHOLD)
    if not keep.any():
        return MaskBelief(
            voxels=np.empty((0, 3), dtype=np.int32),
            values=np.empty((0,), dtype=np.float32),
            grid_shape=grid_shape,
        )
    return MaskBelief(
        voxels=unique_zrc[keep].astype(np.int32),
        values=p_new[keep],
        grid_shape=grid_shape,
    )


def decay_unobserved(
    belief: MaskBelief | None,
    *,
    decay_rate: float = 0.1,
) -> MaskBelief | None:
    """Pull every voxel's posterior toward :data:`INIT_PRIOR` by
    ``decay_rate`` when a track goes a frame without an observation."""
    if belief is None or belief.voxels.size == 0:
        return belief
    new_values = belief.values + decay_rate * (INIT_PRIOR - belief.values)
    keep = new_values >= PRUNE_THRESHOLD
    if not np.any(keep):
        return MaskBelief(
            voxels=np.empty((0, 3), dtype=np.int32),
            values=np.empty((0,), dtype=np.float32),
            grid_shape=belief.grid_shape,
        )
    return MaskBelief(
        voxels=belief.voxels[keep],
        values=new_values[keep].astype(np.float32),
        grid_shape=belief.grid_shape,
    )
