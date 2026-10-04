"""The replica picker sends a stop's tiles where they will wait least."""

from __future__ import annotations

from worlds.perception.sam import detect_client as dc


def _reset(monkeypatch, urls):
    monkeypatch.setenv("SAM_SERVER_URL", ",".join(urls))
    dc._lat.clear(); dc._busy.clear(); dc._idle.clear()


def test_a_slow_replica_stops_receiving_tiles_and_is_probed_again(monkeypatch):
    _reset(monkeypatch, ["http://a", "http://b", "http://c"])
    # Every replica is measured once (score 0 until tried).
    first = {dc._pick_url() for _ in range(3)}
    assert first == {"http://a", "http://b", "http://c"}
    for u in first:
        dc._release_url(u, 16.0 if u == "http://a" else 0.2)
    # A fast replica with one call queued (0.2*2) still beats the slow idle one (16).
    picks = [dc._pick_url() for _ in range(6)]
    assert "http://a" not in picks
    # Passed over enough times, the slow one is probed again (once, then its
    # estimate is what the probe measured).
    probed = []
    for _ in range(dc._PROBE_AFTER + 3):
        u = dc._pick_url(); probed.append(u); dc._release_url(u, 0.2)
    assert "http://a" in probed


def test_an_even_plane_still_rotates(monkeypatch):
    _reset(monkeypatch, ["http://a", "http://b"])
    for u in ("http://a", "http://b"):
        dc._release_url(dc._pick_url(), 0.2)
    seen = [dc._pick_url() for _ in range(4)]
    for u in seen:
        dc._release_url(u, 0.2)
    assert set(seen) == {"http://a", "http://b"}
