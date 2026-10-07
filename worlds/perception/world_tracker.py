"""World-space multi-object tracker (UCMCTrack core, static-scene variant).

Stamps a stable cross-frame ``metadata["track_id"]`` on each
``DetectedObject``, which the graph upsert's exact-id match reads
(``worlds.sws.graph.runtime_match``). UCMCTrack (arXiv:2312.08952)
associates on the world plane with a Mapped Mahalanobis Distance cost; here:

* constant-position Kalman (``F = I``), since the scene is static;
* tracks are never deleted: unseen ones go dormant with capped covariance
  inflation, so the gate widens and a revisit re-binds the old id; only
  never-confirmed tracks are pruned;
* a track is confirmed after ``n_init`` consecutive hits (from ByteTrack);
* association is gated on exact ``label`` equality.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from worlds.perception.detection import DetectedObject

log = logging.getLogger(__name__)

# χ²(2 dof, p=0.99) ≈ 9.21: Mahalanobis gate for a 2-D position residual.
_CHI2_2DOF_P99 = 9.21
_BIG = 1.0e9  # finite sentinel for gated-out assignment-matrix cells


@dataclass
class WorldTrackerConfig:
    """All knobs in metres² / dimensionless. Tune ``r_pos_var`` to the
    actual world-projection 1σ position error (depth-error dominated)."""

    q_pos_var: float = 0.2**2  # per-frame position random-walk variance
    r_pos_var: float = 1.0**2  # measurement (world-projection) variance
    p0_pos_var: float = 1.0**2  # initial track covariance
    p_max_pos_var: float = 20.0**2  # cap on dormant-track covariance
    gate_chi2: float = _CHI2_2DOF_P99
    n_init: int = 3  # consecutive hits before a track is "confirmed"


@dataclass
class _Track:
    track_id: int
    label: str
    x: np.ndarray  # (2,) world (east, north) metres
    p: np.ndarray  # (2, 2) covariance
    hits: int = 1
    misses: int = 0
    confirmed: bool = False


@dataclass
class WorldTracker:
    """UCMCTrack-core, constant-position, persistent-ID world tracker."""

    cfg: WorldTrackerConfig = field(default_factory=WorldTrackerConfig)
    _tracks: list[_Track] = field(default_factory=list, init=False)
    _next_id: int = field(default=0, init=False)

    def update(self, detections: list[DetectedObject]) -> None:
        """Predict → Mahalanobis-assign → KF-update → lifecycle, then
        stamp a stable ``metadata['track_id']`` ('wt_<int>') in place on
        every detection: each binds to a track or spawns one."""
        cfg = self.cfg

        # --- predict (constant position; covariance inflates, capped) --
        q = np.array([[cfg.q_pos_var, 0.0], [0.0, cfg.q_pos_var]])
        for t in self._tracks:
            t.p = t.p + q
            np.fill_diagonal(t.p, np.minimum(np.diag(t.p), cfg.p_max_pos_var))

        # --- gather detections ---------------------------------------
        dets: list[tuple[int, np.ndarray, str]] = [
            (i, np.asarray(d.world_xy, dtype=np.float64).reshape(2), d.label)
            for i, d in enumerate(detections)
        ]

        # --- associate (Mahalanobis-gated Hungarian) ------------------
        # Births only append, so these indices stay valid; a miss is a track
        # neither matched nor born this frame.
        matched_track_idx: set[int] = set()
        if self._tracks and dets:
            cost, gated = self._cost_matrix(dets)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if gated[r, c]:
                    continue  # assignment fell outside the χ² gate
                trk = self._tracks[r]
                det_i, z, _ = dets[c]
                self._kf_update(trk, z)
                trk.hits += 1
                trk.misses = 0
                if not trk.confirmed and trk.hits >= cfg.n_init:
                    trk.confirmed = True
                matched_track_idx.add(r)
                detections[det_i].metadata["track_id"] = f"wt_{trk.track_id}"
                dets[c] = (-1, z, "")  # consume

        # --- unmatched detections -> births ---------------------------
        born_idx: set[int] = set()
        for det_i, z, label in dets:
            if det_i < 0:
                continue
            trk = _Track(
                track_id=self._next_id,
                label=label,
                x=z.copy(),
                p=np.array([[cfg.p0_pos_var, 0.0], [0.0, cfg.p0_pos_var]]),
                confirmed=cfg.n_init <= 1,
            )
            self._next_id += 1
            self._tracks.append(trk)
            born_idx.add(len(self._tracks) - 1)
            detections[det_i].metadata["track_id"] = f"wt_{trk.track_id}"

        # --- true misses -> dormant (confirmed tracks never deleted) --
        survivors: list[_Track] = []
        for idx, trk in enumerate(self._tracks):
            if idx in matched_track_idx or idx in born_idx:
                survivors.append(trk)
                continue
            trk.misses += 1
            # Never-confirmed tracks are pruned after n_init consecutive misses.
            if trk.confirmed or trk.misses < cfg.n_init:
                survivors.append(trk)
        self._tracks = survivors

    # ------------------------------------------------------------------
    def _cost_matrix(
        self, dets: list[tuple[int, np.ndarray, str]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mapped Mahalanobis Distance ``εᵀS⁻¹ε + ln|S|`` (UCMCTrack),
        χ²-gated, with a hard class gate. Vectorised over T×D."""
        cfg = self.cfg
        tx = np.stack([t.x for t in self._tracks])  # (T,2)
        tp = np.stack([t.p for t in self._tracks])  # (T,2,2)
        dz = np.stack([z for _, z, _ in dets])  # (D,2)

        r = np.array([[cfg.r_pos_var, 0.0], [0.0, cfg.r_pos_var]])
        s = tp + r  # (T,2,2) innovation covariance
        a, b = s[:, 0, 0], s[:, 0, 1]
        c_, d_ = s[:, 1, 0], s[:, 1, 1]
        det_s = a * d_ - b * c_  # (T,)
        det_s = np.where(det_s > 1e-12, det_s, 1e-12)
        # closed-form 2×2 inverse
        sinv = np.empty_like(s)
        sinv[:, 0, 0] = d_ / det_s
        sinv[:, 0, 1] = -b / det_s
        sinv[:, 1, 0] = -c_ / det_s
        sinv[:, 1, 1] = a / det_s

        eps = dz[None, :, :] - tx[:, None, :]  # (T,D,2)
        # mahalanobis m[t,d] = εᵀ Sinv ε
        se = np.einsum("tij,tdj->tdi", sinv, eps)  # (T,D,2)
        maha = np.einsum("tdi,tdi->td", eps, se)  # (T,D)
        logdet = np.log(det_s)[:, None]  # (T,1)
        cost = maha + logdet

        gated = maha > cfg.gate_chi2
        # Class gate: a detection binds only to a track of the same label.
        tl = np.array([t.label for t in self._tracks], dtype=object)
        dl = np.array([lab for _, _, lab in dets], dtype=object)
        label_mismatch = tl[:, None] != dl[None, :]
        gated = gated | label_mismatch
        cost = np.where(gated, _BIG, cost)
        return cost.astype(np.float64), gated

    def _kf_update(self, trk: _Track, z: np.ndarray) -> None:
        """Linear KF correction, H = I (we observe position directly)."""
        cfg = self.cfg
        r = np.array([[cfg.r_pos_var, 0.0], [0.0, cfg.r_pos_var]])
        s = trk.p + r
        det_s = s[0, 0] * s[1, 1] - s[0, 1] * s[1, 0]
        det_s = det_s if abs(det_s) > 1e-12 else math.copysign(1e-12, det_s)
        sinv = np.array([[s[1, 1], -s[0, 1]], [-s[1, 0], s[0, 0]]]) / det_s
        k = trk.p @ sinv  # Kalman gain (2,2)
        trk.x = trk.x + k @ (z - trk.x)
        trk.p = (np.eye(2) - k) @ trk.p


__all__ = ["WorldTracker", "WorldTrackerConfig"]
