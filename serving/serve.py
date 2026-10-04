"""Daemon launcher: python -m serving.serve sam.

Runs the FastAPI daemon in the CURRENT env via uvicorn (activate the `sam3_1`
env first; see serving/README.md). Resolution: CLI flag > env >
default. --cuda sets CUDA_VISIBLE_DEVICES for the daemon process and OVERRIDES
an inherited CUDA_VISIBLE_DEVICES -- a caller that already pinned the card in
the environment leaves the flag off, and a disagreement between the two warns
on stderr.

Examples:
    micromamba run -n sam3_1 python -m serving.serve sam --port 8772
    micromamba run -n sam3_1 python -m serving.serve sam --port 8773 --cuda 1
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SERVICES: dict[str, tuple[str, str, int, str]] = {
    # name: (uvicorn target, port env var, default port, cuda env var)
    "sam": ("serving.sam_server:app", "SAM_PORT", 8772, "SAM_CUDA"),
}


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="python -m serving.serve",
        description="Launch a WORLDS serving daemon via uvicorn.",
    )
    ap.add_argument("service", choices=sorted(SERVICES))
    ap.add_argument("--port", type=int, default=None, help="bind port (default: env or service default)")
    ap.add_argument("--host", default=os.environ.get("SERVE_HOST", "0.0.0.0"))
    ap.add_argument("--cuda", default=None, help="CUDA_VISIBLE_DEVICES for the daemon")
    args = ap.parse_args()

    target, port_env, port_default, cuda_env = SERVICES[args.service]
    port = args.port if args.port is not None else int(os.environ.get(port_env, port_default))

    env = dict(os.environ)
    inherited = env.get("CUDA_VISIBLE_DEVICES")
    cuda = args.cuda if args.cuda is not None else env.get(cuda_env)
    # A caller that pins the daemon by exporting CUDA_VISIBLE_DEVICES and then
    # copies --cuda off a usage example gets the flag's card, not its own: two
    # services co-reside on one GPU, nothing errors, and every throughput
    # number taken afterwards is measured against the wrong placement. The
    # override stands — callers depend on it — but it stops being silent.
    if args.cuda is not None and inherited is not None and str(args.cuda) != inherited:
        print(
            f"[serve] {args.service}: --cuda {args.cuda} overrides inherited "
            f"CUDA_VISIBLE_DEVICES={inherited}; the daemon takes card {args.cuda}. "
            f"Drop --cuda to keep {inherited}.",
            file=sys.stderr,
        )
    if cuda is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # GPU envs don't `pip install -e .` — put the repo root on PYTHONPATH so the
    # daemon resolves both `serving.*` and the `worlds.*` package it
    # lazily imports inside its routes.
    repo = Path(os.environ.get("WORLDS_REPO", Path(__file__).resolve().parents[1]))
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([str(repo)] + ([existing] if existing else []))

    os.execvpe(
        sys.executable,
        [sys.executable, "-u", "-m", "uvicorn", target, "--host", args.host, "--port", str(port)],
        env,
    )


if __name__ == "__main__":
    main()
