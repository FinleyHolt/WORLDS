# worlds/perception: from a pose to world-located detections

Turns a pose into an observation and a set of world-located detections: the
sensing half of a stop, between the vehicle's pose and the Structured World
State (SWS) graph.

## Open these first

- `observation.py`: pose → `Observation`: the hole-free ortho cropped over upstream's view square (`frame_corners_xy`) at native 0.1 m/px, resampled to the model input (`rgb_upscale_px`).
- `frame_observation.py`: a camera frame as the same `Observation` (`live_observation`): the sensor's ground footprint at the fix's height with the frame turned north-up, or, for a frame its caller posed, the frame rectified north-up by the perspective its four ground corners give.
- `ortho/`: the ortho itself: `camera_model.py` bakes it from a block's rasters and maps it into every process, `ortho_fill.py` fills interior holes and leaves boundary no-data black, `ground_level.py` is the per-block datum the view square is sized from, `detection_stamping.py` is the one paint pass after `detect`.
- `sam/detect_client.py`: the segmentation client: SAHI-tiles every frame into SAM 3.1's native 1008 px input (a frame that fits is one tile), POSTs each, merges masks across the seams (`sahi_nms_iou`), splits merged instances, and projects every mask into the map frame as a `DetectedObject`. A tile that never answers leaves the frame partial-blind: it is logged and counted on the client (`sahi_tiles_failed`); a frame no tile answers raises `SamServerOutage`.
- `geolocate.py`: pixel → world over the view square's affine.
- `world_tracker.py`: world-plane Kalman tracker that stamps the stable cross-frame `track_id` the graph upsert re-identifies by.
- `concepts.py`: the episode's segmentation concepts, the Reasoners' union, frozen after the pre-flight compile (`ReasonerUnionConceptProvider`).
- `examiner_view.py`: the Examiner's marked view: the candidate's footprint and the runtime masks on or beside it, outlined and numbered, with a legend binding each numeral to a graph id (`viz/mllm_overlay.py` draws the marks).
- `sensor_spec.py`: the registered sensors; a sensor's `description` is patched into the Reasoner prompts, so changing it is a prompt change.
- `detection.py`: the contract: `DetectedObject`, what `detect` returns.

Also here: `class_hint.py` (a free-form label → the graph category its OSM
feature files under, from `prompts/class_hint_map.json`) and `viz/color.py` (perceived colour from a
mask's pixels, used for ordering, never as a filter).

## The segmentation endpoint

The tree ships no segmentation server. `SAM_SERVER_URL` names one or more
replicas (comma-separated; unset, `http://127.0.0.1:8772`) of a stateless
server that answers two requests; any server that speaks this contract works:

- `GET /health` returns 2xx JSON. If the payload has a `service` field, it
  contains `sam`.
- `POST /segment` takes JSON `{image_b64, concepts, score_threshold,
  min_area_px, max_per_image, resolution}`: a base64 lossless RGB PNG, always
  1008 × 1008 (one SAHI tile of the frame, at its own pixels), the
  episode's concept prompts, and the client's settings: the config's `sam:`
  `score_threshold` (0.3), `min_area_px` (32) and `max_per_step` (1024), and
  SAM 3.1's native input size (1008). One call segments every concept on the
  image.
- The response is `{image_shape_hw, detections}`, each detection
  `{label, score, object_id, pixel_bbox_rcrc, mask_shape, mask_zpacked_b64}`:
  the concept string, its score, an id unique within the image, an inclusive
  `[r0, c0, r1, c1]` box in the posted image, and the box crop's binary mask as
  base64 of zlib of `numpy.packbits` over the row-major crop
  (`worlds/util/mask_codec.py`). Empty masks are omitted.

Each `/segment` call goes to the replica with the least expected wait, its
recent round trip times one more than the calls this process already has on
it; a replica not yet measured, or passed over 40 times, is tried next
(`sam/detect_client.py::_pick_url`). A connection or read error, or a 502,
503, or 504, is retried up to three times at the same replica; any other 5xx,
a 408 or 429, or those retries spent, moves the call to a newly picked
replica, three attempts in all. Any other 4xx is the client's own request
refused: the episode lands `crashed`, scored. A frame whose tiles all fail
ends the episode as `infra`, which a resume flies again; a frame with some
tiles failed keeps the rest, says so in the log, and counts them on the row
(`metrics.sam_tiles_failed`).

The paper's server ran `facebook/sam3.1`.

Paper anchor: perception at each **sensing stop**: the segmenter is prompted
with the Reasoners' concepts and its masks are projected into the map frame,
where they enter the SWS graph the Reasoners and the Examiner read.
