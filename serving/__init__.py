"""GPU-side SAM 3.1 serving — the one model that runs locally (see ``sam/README.md``).

The CPU-only WORLDS host reaches this over HTTP. Open ``sam/server.py`` (the
FastAPI ``/segment`` service) and ``sam/sam3_1_engine.py`` (the ``facebook/sam3.1``
inference engine). Client contract: ``worlds/perception/sam3_1_video_adapter.py``.
"""
