# perception

Turns a robot pose into a cropped observation and a set of world-located
detections: the runtime "sensing" half of a WORLDS sensing tour, sitting
between the flight model and the Structured World State (SWS) graph.

## Open these first

- `detection.py`: the contract: `DetectedObject` + the `PerceptionAdapter` protocol every backend implements.
- `observation.py`: pose to cropped `Observation` — the hole-free ortho over upstream's view square, at the ortho's native 0.1 m/px.
- `ortho/`: the ortho itself: `camera_model.py` loads or bakes it, `ortho_fill.py` fills interior holes, `ground_level.py` is the per-block datum the view square is sized from, `detection_stamping.py` is the one paint pass after `detect`.
- `sam/detect_client.py`: the shipped adapter: SAHI-tile the crop, POST each tile, get masks, emit `DetectedObject`s.
- `geolocate.py`: pixel to world (x, y) projection over the orthographic view square.
- `world_tracker.py`: world-plane Kalman tracker that stamps the stable cross-frame `track_id` the fold re-identifies by.
- `synthetic.py`: the `gt_perfect` perfect sensor over ground-truth objects, a diagnostic upper bound and never a headline (`configs/citynav_gtperfect.yaml`).

Paper anchor: the **sensing tour**; each stop yields one observation whose
detections feed the SWS graph the Reasoners and Examiner then read.
