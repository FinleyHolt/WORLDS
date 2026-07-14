# serving

Out-of-process model services the WORLDS runtime reaches over HTTP. Today it
holds exactly one service: `sam/`, the standalone **SAM 3.1** segmentation
server (`/segment`) — the only model WORLDS runs itself (the Reasoner, Examiner,
and Judge are reached through an LLM API instead). The `worlds-bench` process
points `SAM_VIDEO_SERVER_URL` at wherever this runs.

Open first:

- `sam/README.md` — setup, serve command, endpoints, and the client contract.
- `sam/server.py` — the FastAPI `/segment` service.
- `sam/sam3_1_engine.py` — the `facebook/sam3.1` inference engine.

Paper-term anchor: the pixel masks this serves are what ground the Find/Inspect
tools during the sensing tour.
