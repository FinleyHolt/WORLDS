"""Importing the graph package touches no GPU; only a bake's edge build does.

Every bench worker imports ``worlds.sws.graph`` on its way to the runtime
upsert, often beside a serve that holds the GPU. Nothing there uses CUDA:
the bake's edge matmul (``builder._edge_columns``) is the one cupy user,
and it imports cupy itself when it runs.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

_PROBE = textwrap.dedent(
    """
    import sys, types

    touched = []

    class _Runtime:
        def getDeviceCount(self):
            touched.append("getDeviceCount")
            return 1

    fake = types.ModuleType("cupy")
    fake.cuda = types.SimpleNamespace(runtime=_Runtime())
    fake.asarray = lambda *a, **k: touched.append("asarray")
    sys.modules["cupy"] = fake

    import worlds.sws.graph  # noqa: F401
    import worlds.sws.graph.edge_ops  # noqa: F401
    import worlds.sws.graph.runtime  # noqa: F401
    print(",".join(touched))
    """
)


def test_importing_the_graph_package_touches_no_gpu():
    out = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
