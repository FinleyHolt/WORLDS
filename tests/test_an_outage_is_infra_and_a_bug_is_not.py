"""Only the infrastructure's failures leave the denominator.

``is_infra_fault`` is the one classifier the compiler and the runner share.
It reads an exception's explicit cause chain and never its implicit context:
a ``KeyError`` raised while handling a ``ReadTimeout`` is the method's bug,
and calling it infra would drop a real failure from SR and re-queue the
episode forever.
"""

from __future__ import annotations

import httpx
import pytest

from worlds.search.reasoning.errors import (
    CompileInfraError,
    is_cuda_oom,
    is_infra_fault,
    is_transient_infra,
)


def _status(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://serve.invalid/v1/chat/completions")
    return httpx.HTTPStatusError(f"{code}", request=request, response=httpx.Response(code, request=request))


def _raised(fn) -> BaseException:
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001 - the test inspects it
        return exc
    raise AssertionError("did not raise")


def test_a_bug_raised_while_handling_a_timeout_is_the_methods():
    def handler_bug():
        try:
            raise httpx.ReadTimeout("read timed out")
        except httpx.ReadTimeout:
            {}["buildings_9"]

    exc = _raised(handler_bug)
    assert isinstance(exc, KeyError) and isinstance(exc.__context__, httpx.ReadTimeout)
    assert not is_transient_infra(exc) and not is_infra_fault(exc)


def test_a_failure_raised_from_a_transport_fault_is_infra():
    def chained():
        try:
            raise httpx.ConnectError("Connection refused")
        except httpx.ConnectError as e:
            raise RuntimeError("reasoner dropped") from e

    assert is_infra_fault(_raised(chained))


@pytest.mark.parametrize("code, infra", [(408, True), (429, True), (500, True), (503, True),
                                         (400, False), (404, False), (413, False)])
def test_a_status_is_infra_only_when_it_is_the_serves_weather(code, infra):
    assert is_infra_fault(_status(code)) is infra


def test_an_outage_type_and_a_compile_infra_error_are_infra():
    outage = type("SamServerOutage", (RuntimeError,), {})("no replica answered")
    assert is_infra_fault(outage)
    assert is_infra_fault(CompileInfraError("serve down", cause_tag="serve_unreachable"))
    assert not is_infra_fault(RuntimeError("bad plan"))
    assert not is_infra_fault(TimeoutError("a builtin timeout is not a transport"))


def test_an_oom_counts_through_its_cause_not_its_context():
    def oom_in_handler():
        try:
            raise RuntimeError("CUDA error: out of memory")
        except RuntimeError:
            raise ValueError("bad mask")

    def oom_cause():
        try:
            raise RuntimeError("CUDA error: out of memory")
        except RuntimeError as e:
            raise ValueError("pose resolution failed") from e

    assert not is_cuda_oom(_raised(oom_in_handler))
    assert is_cuda_oom(_raised(oom_cause)) and is_infra_fault(_raised(oom_cause))
