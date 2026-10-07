"""Discovery reads the SAM model off the replicas the segmenter posts to.

With ``SAM_SERVER_URL`` unset the segmenter posts to its default replica
(``detect_client.sam_endpoints``), so discovery probes that one: the run's
identity names the model it serves, and a run with nothing listening there
does not start.
"""

from __future__ import annotations

import socket

import pytest

from tests.wire import ScriptedServe, SegmentServe
from worlds.llm import endpoint_spec
from worlds.llm.endpoint_spec import EndpointDiscoveryError
from worlds.perception.sam import detect_client


@pytest.fixture
def chat(served, monkeypatch):
    served(None)  # no spec installed yet; the tokenizer is the local one
    serve = ScriptedServe()
    for name in ("LLM_MODEL", "LLM_BASE_URL", "SEARCH_ENDPOINT_SPEC_OVERRIDE", "SAM_SERVER_URL",
                 "LLM_API_KEY"):
        monkeypatch.setenv(name, "")  # restored at teardown, whatever discovery exports
        monkeypatch.delenv(name)
    monkeypatch.setenv("SEARCH_REASONER_URL", serve.url)
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    monkeypatch.setattr(endpoint_spec, "_GET_BACKOFF_S", 0.0)
    yield serve
    serve.close()


@pytest.fixture
def segmenter():
    sam = SegmentServe()
    sam.model_id = "facebook/sam3.1-at-the-default"
    yield sam
    sam.close()


def test_with_no_sam_url_discovery_reads_the_segmenters_default(chat, segmenter, monkeypatch):
    default = f"http://127.0.0.1:{segmenter.port}"
    monkeypatch.setattr(detect_client, "DEFAULT_SAM_SERVER_URL", default)
    assert detect_client.sam_endpoints() == [default]
    assert endpoint_spec.discover_and_install().sam_model_id == "facebook/sam3.1-at-the-default"


def test_with_no_sam_url_and_no_segmenter_at_the_default_the_run_does_not_start(chat, monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        default = f"http://127.0.0.1:{s.getsockname()[1]}"
    monkeypatch.setattr(detect_client, "DEFAULT_SAM_SERVER_URL", default)
    with pytest.raises(EndpointDiscoveryError, match=f"{default}/health"):
        endpoint_spec.discover_and_install()
    assert not endpoint_spec.spec_installed()


def test_a_named_replica_list_is_what_discovery_reads(chat, segmenter, monkeypatch):
    monkeypatch.setenv("SAM_SERVER_URL", f"http://127.0.0.1:{segmenter.port}/")
    monkeypatch.setattr(detect_client, "DEFAULT_SAM_SERVER_URL", "http://127.0.0.1:9")
    assert endpoint_spec.discover_and_install().sam_model_id == "facebook/sam3.1-at-the-default"


@pytest.mark.parametrize("blank", ["", " ", " , "])
def test_a_blank_sam_url_is_refused_not_read_as_the_default(chat, monkeypatch, blank):
    monkeypatch.setattr(detect_client, "DEFAULT_SAM_SERVER_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("SAM_SERVER_URL", blank)
    with pytest.raises(ValueError, match="SAM_SERVER_URL is empty"):
        detect_client.sam_endpoints()
    with pytest.raises(EndpointDiscoveryError, match="SAM_SERVER_URL is empty"):
        endpoint_spec.discover_and_install()
    assert not endpoint_spec.spec_installed()
