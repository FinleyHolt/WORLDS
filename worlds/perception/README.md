# perception

Turns a robot pose into a cropped observation and a set of world-located
detections — the runtime "sensing" half of a WORLDS sensing tour, sitting
between the flight model and the Structured World State (SWS) graph.

## Why this exists

The upstream CityNav submodule only renders a nadir RGB/depth crop; it has
no detector, no world-frame geolocation, and no cross-frame object identity.
This package supplies exactly that missing layer: it drives a SAM 3.1
endpoint over HTTP, projects masks to world (x, y), and assigns stable
`track_id`s so the SWS graph can re-identify objects across steps. Config
picks *which* backend and sensor; this code is the machinery config cannot be.

## Open these first

- `detection.py` — the contract: `DetectedObject` + the `PerceptionAdapter` protocol every backend implements.
- `observation.py` — pose to cropped `Observation` (citynav_native nadir crop).
- `sam3_1_video_adapter.py` — the shipped adapter: POST frames, get masks, emit `DetectedObject`s.
- `geolocate.py` — pixel to world (x, y) projection over the orthographic view square.

Paper anchor: the **sensing tour** — each stop yields one observation whose
detections feed the SWS graph the Reasoners and Examiner then read.
