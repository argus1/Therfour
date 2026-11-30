"""Transport checks for the real-inference local audio validation utility."""

from __future__ import annotations

import json

import pytest

from scripts.validate_local_audio_call import LocalAudioTransport


@pytest.mark.asyncio
async def test_only_response_marker_signals_completion() -> None:
    transport = LocalAudioTransport()
    await transport.send_text(json.dumps({"event": "media", "media": {"payload": "AA=="}}))
    assert not transport.response_ready.is_set()
    await transport.send_text(json.dumps({"event": "mark", "mark": {"name": "end_of_response"}}))
    assert transport.response_ready.is_set()
    assert len(transport.outbound) == 2


@pytest.mark.asyncio
async def test_local_transport_consumes_events_and_closes() -> None:
    transport = LocalAudioTransport()
    await transport.receive({"event": "stop"})
    await transport.close()
    assert [json.loads(raw) async for raw in transport.iter_text()] == [{"event": "stop"}]