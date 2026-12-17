import asyncio
import base64
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import numpy as np
import pytest


class FakeDuplexSession:
    def __init__(self, events=()):
        self.events = events
        self.send = AsyncMock()
        self.cancel = AsyncMock()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def receive(self):
        for event in self.events:
            if isinstance(event, BaseException):
                raise event
            yield event


def test_duplex_defaults_and_timed_pricing(gemini_duplex_service):
    from speaknow_ai_realtime_text_to_speech.ai_services.prices import realtime_costs

    defaults = gemini_duplex_service.set_default_config_options_on_change()
    assert defaults["model"] == "gemini-live-duplex-1"
    assert defaults["api_key_env"] == "GEMINI_API_KEY"
    assert "save_result" in defaults["DISABLED"]
    assert gemini_duplex_service.log_token_usage is False
    assert gemini_duplex_service.log_per_interval_pricing is True
    assert gemini_duplex_service.transcription_pricing_cls is None
    assert realtime_costs["gemini-live-duplex-1"] == {"per_interval": 0.09}
    assert realtime_costs["gemini-live-1-duplex"] == {"per_interval": 0.09}


async def test_duplex_does_not_send_without_session(gemini_duplex_service):
    assert await gemini_duplex_service.send_audio(np.array([1, 2, 3], dtype=np.int16), False) is False


@pytest.mark.parametrize("dtype,samples", [
    (np.int16, np.full(480, 1000, dtype=np.int16)),
    (np.float32, np.full(480, 0.5, dtype=np.float32)),
])
async def test_duplex_resamples_24khz_pcm_to_16khz_and_sends_event(gemini_duplex_service, dtype, samples):
    gemini_duplex_service.session = NS(send=AsyncMock())
    assert await gemini_duplex_service.send_audio(samples, False) is True
    payload = gemini_duplex_service.session.send.call_args.args[0]
    assert payload["event_type"] == "input.audio.append"
    pcm_16k = np.frombuffer(base64.b64decode(payload["data"]), dtype=np.int16)
    # 480 samples at 24 kHz (20 ms) -> ~320 samples at 16 kHz.
    assert 318 <= len(pcm_16k) <= 322


@pytest.mark.parametrize("configured_model", ["gemini-live-duplex-1", "gemini-live-1-duplex"])
async def test_duplex_streams_audio_transcripts_and_records_connection_time(
    gemini_duplex_service, configured_model,
):
    gemini_duplex_service.user_config["model"] = configured_model
    audio_b64 = base64.b64encode(b"\x01\x00\x02\x00").decode("ascii")
    events = [
        NS(event_type="output.transcript.start", transcript_id="u1", source="user"),
        NS(event_type="output.transcript.delta", transcript_id="u1", source="user",
           transcription_type="interim", text="Hel"),
        NS(event_type="output.transcript.delta", transcript_id="u1", source="user",
           transcription_type="final", text="Hello"),
        NS(event_type="output.transcript.stop", transcript_id="u1", source="user"),
        NS(event_type="step.delta", delta=NS(type="thought", text="ignored")),
        NS(event_type="output.transcript.start", transcript_id="m1", source="model"),
        NS(event_type="output.audio.append", data=audio_b64),
        NS(event_type="output.audio.append", data=audio_b64),
        NS(event_type="output.transcript.delta", transcript_id="m1", source="model",
           transcription_type="final", text="Hi"),
        NS(event_type="output.transcript.delta", transcript_id="m1", source="model",
           transcription_type="final", text=" there"),
        NS(event_type="output.transcript.stop", transcript_id="m1", source="model"),
        NS(event_type="interaction.completed"),
    ]
    session = FakeDuplexSession(events)
    gemini_duplex_service.client.aio.interactions.create = AsyncMock(return_value=NS(id="int_123"))
    gemini_duplex_service.client.aio.interactions.connect.return_value = session
    gemini_duplex_service.write_connection_time = AsyncMock()

    queue = asyncio.Queue()
    with pytest.raises(ConnectionError, match="session closed"):
        await gemini_duplex_service.handle_realtime_connection(queue)

    create_kwargs = gemini_duplex_service.client.aio.interactions.create.call_args.kwargs
    assert create_kwargs["model"] == "gemini-live-duplex-1"
    assert create_kwargs["store"] is False
    assert create_kwargs["api_version"] == "v1beta"
    assert create_kwargs["system_instruction"] == gemini_duplex_service.user_config["prompt"]
    assert create_kwargs["generation_config"]["audio_config"]["input_stream"] == "audio/pcm;rate=16000"
    gemini_duplex_service.client.aio.interactions.connect.assert_called_once_with(
        "int_123", api_version="v1beta",
    )

    queued = [queue.get_nowait() for _ in range(queue.qsize())]
    assert queued[0] == {"type": "session_updated"}
    assert queued[1] == {"type": "session_id", "session_id": "gemini-live-duplex-1 int_123"}
    assert [e for e in queued if e["type"] == "transcription_received"] == [
        {"type": "transcription_received", "item_id": "u1", "text": "Hello"},
    ]
    assert [e for e in queued if e["type"] == "response_received"] == [
        {"type": "response_received", "item_id": "m1", "text": "Hi"},
        {"type": "response_received", "item_id": "m1", "text": "Hi there"},
    ]
    assert [e for e in queued if e["type"] == "audio_response"] == [
        {"type": "audio_response", "data": b"\x01\x00\x02\x00", "is_first_in_response": True},
        {"type": "audio_response", "data": b"\x01\x00\x02\x00", "is_first_in_response": False},
    ]

    assert gemini_duplex_service.user_config["model"] == configured_model
    assert gemini_duplex_service.session is None
    gemini_duplex_service.write_connection_time.assert_awaited_once()
    assert gemini_duplex_service.write_connection_time.call_args.args[0] == "gemini-live-duplex-1"


async def test_duplex_respects_disabled_user_transcription(gemini_duplex_service):
    gemini_duplex_service.user_config["transcription_enabled"] = False
    events = [
        {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
        {"event_type": "output.transcript.delta", "transcript_id": "u1", "source": "user", "text": "Secret"},
        {"event_type": "output.transcript.stop", "transcript_id": "u1", "source": "user"},
        {"event_type": "interaction.completed"},
    ]
    gemini_duplex_service.client.aio.interactions.create = AsyncMock(return_value=NS(id="int_1"))
    gemini_duplex_service.client.aio.interactions.connect.return_value = FakeDuplexSession(events)
    gemini_duplex_service.write_connection_time = AsyncMock()

    queue = asyncio.Queue()
    with pytest.raises(ConnectionError, match="session closed"):
        await gemini_duplex_service.handle_realtime_connection(queue)

    queued = [queue.get_nowait() for _ in range(queue.qsize())]
    assert not any(e["type"] == "transcription_received" for e in queued)


async def test_duplex_error_event_raises_and_cleans_up(gemini_duplex_service):
    events = [NS(event_type="error", error=NS(message="Quota exceeded"))]
    gemini_duplex_service.client.aio.interactions.create = AsyncMock(return_value=NS(id="int_err"))
    gemini_duplex_service.client.aio.interactions.connect.return_value = FakeDuplexSession(events)
    gemini_duplex_service.write_connection_time = AsyncMock()

    with pytest.raises(RuntimeError, match="Quota exceeded"):
        await gemini_duplex_service.handle_realtime_connection(asyncio.Queue())

    assert gemini_duplex_service.session is None
    gemini_duplex_service.write_connection_time.assert_awaited_once()


async def test_duplex_sends_silence_keepalive_while_idle(gemini_duplex_service):
    gemini_duplex_service.keepalive_interval_s = 0.01
    sent_silence = asyncio.Event()

    class IdleSession(FakeDuplexSession):
        def __init__(self):
            super().__init__()
            self.send = AsyncMock(side_effect=self._on_send)

        async def _on_send(self, payload):
            if payload.get("event_type") == "input.audio.append":
                sent_silence.set()

        async def receive(self):
            await asyncio.wait_for(sent_silence.wait(), timeout=1.0)
            yield NS(event_type="interaction.completed")

    session = IdleSession()
    gemini_duplex_service.client.aio.interactions.create = AsyncMock(return_value=NS(id="int_idle"))
    gemini_duplex_service.client.aio.interactions.connect.return_value = session
    gemini_duplex_service.write_connection_time = AsyncMock()

    with pytest.raises(ConnectionError, match="session closed"):
        await gemini_duplex_service.handle_realtime_connection(asyncio.Queue())

    assert session.send.await_count >= 1
    payload = session.send.call_args_list[0].args[0]
    assert payload["event_type"] == "input.audio.append"
    raw = base64.b64decode(payload["data"])
    assert raw == bytes(3200)
    assert gemini_duplex_service.session is None
    session.cancel.assert_not_awaited()


async def test_duplex_cancels_active_server_interaction_on_client_cancel(gemini_duplex_service):
    session = FakeDuplexSession([asyncio.CancelledError()])
    gemini_duplex_service.client.aio.interactions.create = AsyncMock(return_value=NS(id="int_cancel"))
    gemini_duplex_service.client.aio.interactions.connect.return_value = session
    gemini_duplex_service.write_connection_time = AsyncMock()

    with pytest.raises(asyncio.CancelledError):
        await gemini_duplex_service.handle_realtime_connection(asyncio.Queue())

    session.cancel.assert_awaited_once()
    gemini_duplex_service.write_connection_time.assert_awaited_once()
    assert gemini_duplex_service.session is None

