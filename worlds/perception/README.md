# worlds/perception: from a pose to world-located detections

Turns a pose into an observation and a set of world-located detections: the
sensing half of a stop, between the vehicle's pose and the Structured World
State (SWS) graph.

## Open these first

- `observation.py`: pose → `Observation`: the hole-free ortho cropped over upstream's view square (`view_square_corners_xy`) at native 0.1 m/px, resampled to the model input (`rgb_upscale_px`).
- `frame_observation.py`: a camera frame as the same `Observation` (`live_observation`): the sensor's ground footprint at the fix's height, the frame turned north-up.
- `ortho/`: the ortho itself: `camera_model.py` bakes it from a block's rasters and maps it into every process, `ortho_fill.py` fills interior holes and leaves boundary no-data black, `ground_level.py` is the per-block datum the view square is sized from, `detection_stamping.py` is the one paint pass after `detect`.
- `sam/detect_client.py`: the segmentation client: SAHI-tiles every frame into SAM 3.1's native 1008 px input (a frame that fits is one tile), POSTs each, merges masks across the seams (`sahi_nms_iou`), splits merged instances, and projects every mask into the map frame as a `DetectedObject`. A tile that never answers leaves the frame partial-blind: it is logged and counted on the client (`sahi_tiles_failed`); a frame no tile answers raises `SamServerOutage`.
- `geolocate.py`: pixel → world over the view square's affine.
- `world_tracker.py`: world-plane Kalman tracker that stamps the stable cross-frame `track_id` the graph upsert re-identifies by.
- `concepts.py`: the episode's segmentation concepts, the Reasoners' union, frozen after the pre-flight compile (`ReasonerUnionConceptProvider`).
- `examiner_view.py`: the Examiner's marked view: the candidate's footprint and the runtime masks on or beside it, outlined and numbered, with a legend binding each numeral to a graph id (`viz/mllm_overlay.py` draws the marks).
- `sensor_spec.py`: the registered sensors; a sensor's `description` is patched into the Reasoner prompts, so changing it is a prompt change.
- `detection.py`: the contract: `DetectedObject`, what `detect` returns.

Also here: `class_hint.py` (a free-form label → its coarse class bucket, from
`prompts/class_hint_map.json`), `target_spec.py` (the parser's structured
target), `viz/color.py` (perceived colour from a mask's pixels, used for
ordering, never as a filter).

## The segmentation endpoint

The tree ships no segmentation server. `SAM_SERVER_URL` names one or more
replicas (comma-separated) of a stateless server that answers two requests:

| Request | Body | Answer |
| --- | --- | --- |
| `GET /health` | | JSON; a `service` field, when present, must contain `sam` |
| `POST /segment` | `image_b64` (a 1008 × 1008 PNG), `concepts` (the episode's phrases), `score_threshold`, `min_area_px`, `max_per_image`, `resolution` | `image_shape_hw` and `detections`, each with `label` (its concept), `score`, `object_id`, and its mask as `pixel_bbox_rcrc`, `mask_shape`, `mask_zpacked_b64` (`worlds/util/mask_codec.py`) |

One `/segment` call segments every concept on the image. The paper's server
ran `facebook/sam3.1`; the client's thresholds are the config's `sam:` block.

Paper anchor: perception at each **sensing stop**: the segmenter is prompted
with the Reasoners' concepts and its masks are projected into the map frame,
where they enter the SWS graph the Reasoners and the Examiner read.
