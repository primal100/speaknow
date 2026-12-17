import asyncio
import audioop
import base64
from contextlib import suppress
from datetime import datetime
import logging
import os
import time
from typing import Any

from google import genai
from google.genai import types
from gpt_token_tracker.pricing_timed import PricingTimeInterval
import numpy as np

from speaknow_ai_realtime_text_to_speech.audio_util import CHANNELS, SAMPLE_RATE
from .base import BaseAIService

log = logging.getLogger("realtime_app")
events_log = logging.getLogger("events")

DEFAULT_DUPLEX_MODEL = "gemini-live-duplex-1"
DEFAULT_DUPLEX_VOICE = "Fola"
DUPLEX_MODEL_ALIASES = {
    "gemini-live-1-duplex": DEFAULT_DUPLEX_MODEL,
}
DUPLEX_INPUT_SAMPLE_RATE = 16000
KEEPALIVE_INTERVAL_S = 0.2
KEEPALIVE_CHUNK_BYTES = int(DUPLEX_INPUT_SAMPLE_RATE * 0.1) * 2
_SILENCE_CHUNK_B64 = base64.b64encode(bytes(KEEPALIVE_CHUNK_BYTES)).decode("ascii")


def normalize_gemini_duplex_model(model: str | None) -> str:
    cleaned = (model or "").strip()
    if not cleaned:
        return DEFAULT_DUPLEX_MODEL
    return DUPLEX_MODEL_ALIASES.get(cleaned, cleaned)


def is_gemini_duplex_model(model: str | None) -> bool:
    cleaned = (model or "").strip()
    return (
        cleaned in DUPLEX_MODEL_ALIASES
        or cleaned.startswith("gemini-live-duplex")
        or cleaned.startswith("gemini-live-1-duplex")
    )


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class GeminiLiveDuplexService(BaseAIService):
    """Google Gemini Live Duplex via the v1beta Live Interactions API."""

    prefix = "gemini_duplex"
    client: genai.Client
    session: Any | None
    realtime_pricing_cls = PricingTimeInterval
    transcription_pricing_cls = None
    log_token_usage = False
    log_per_interval_pricing = True
    keepalive_interval_s: float = KEEPALIVE_INTERVAL_S

    @classmethod
    def set_default_config_options_on_change(cls) -> dict[str, Any]:
        return {
            "model": DEFAULT_DUPLEX_MODEL,
            "api_key_env": "GEMINI_API_KEY",
            "base_url": os.environ.get("GEMINI_NEXT_GEN_API_BASE_URL") or "https://generativelanguage.googleapis.com/",
            "DISABLED": ("mode", "transcription_model", "audio", "language", "save_result"),
        }

    def __init__(self, user_config: dict[str, Any]):
        super().__init__(user_config)
        self.client = genai.Client(
            api_key=os.environ[self.user_config["api_key_env"]],
            http_options=types.HttpOptions(api_version="v1beta"),
        )
        self.session = None
        self._send_lock = asyncio.Lock()
        self._resample_state: Any = None
        self._last_audio_sent_at = 0.0

    async def send_audio(self, data: np.ndarray, sent_audio: bool) -> bool:
        if not self.session:
            return False

        if data.dtype != np.int16:
            pcm_bytes = (data * 32767).astype(np.int16).tobytes()
        else:
            pcm_bytes = data.tobytes()

        if SAMPLE_RATE != DUPLEX_INPUT_SAMPLE_RATE:
            pcm_16k, self._resample_state = audioop.ratecv(
                pcm_bytes, 2, CHANNELS, SAMPLE_RATE, DUPLEX_INPUT_SAMPLE_RATE, self._resample_state
            )
        else:
            pcm_16k = pcm_bytes

        payload = {
            "event_type": "input.audio.append",
            "data": base64.b64encode(pcm_16k).decode("ascii"),
        }
        async with self._send_lock:
            if not self.session:
                return False
            await self.session.send(payload)
            self._last_audio_sent_at = time.monotonic()
        return True

    async def _silence_keepalive(self, session: Any) -> None:
        """Keep the full-duplex WebSocket active during mic pauses (60s idle timeout)."""
        while self.session is session:
            await asyncio.sleep(self.keepalive_interval_s)
            if self.session is not session:
                break
            if time.monotonic() - self._last_audio_sent_at >= self.keepalive_interval_s:
                async with self._send_lock:
                    if self.session is not session:
                        break
                    if time.monotonic() - self._last_audio_sent_at >= self.keepalive_interval_s:
                        await session.send({
                            "event_type": "input.audio.append",
                            "data": _SILENCE_CHUNK_B64,
                        })
                        self._last_audio_sent_at = time.monotonic()

    async def handle_realtime_connection(self, event_queue: asyncio.Queue[dict[str, Any]]) -> None:
        model_id = normalize_gemini_duplex_model(
            self.user_config.get("model", self.set_default_config_options_on_change()["model"])
        )
        create_kwargs: dict[str, Any] = {
            "model": model_id,
            "store": False,
            "generation_config": {
                "audio_config": {
                    "input_stream": f"audio/pcm;rate={DUPLEX_INPUT_SAMPLE_RATE}",
                },
                "speech_config": [
                    {
                        "voice": self.user_config.get("voice", DEFAULT_DUPLEX_VOICE),
                        "language": "en-US",
                    }
                ],
            },
            "api_version": "v1beta",
        }
        if prompt := self.user_config.get("prompt"):
            create_kwargs["system_instruction"] = prompt

        started_at: datetime | None = None
        keepalive_task: asyncio.Task[None] | None = None
        open_transcripts: dict[str, dict[str, str]] = {}
        first_audio_chunk = True

        try:
            interaction = await self.client.aio.interactions.create(**create_kwargs)
            interaction_id = _field(interaction, "id", "") or ""
            async with self.client.aio.interactions.connect(interaction_id, api_version="v1beta") as session:
                self.session = session
                self._resample_state = None
                self._last_audio_sent_at = time.monotonic()
                started_at = datetime.now()
                keepalive_task = asyncio.create_task(self._silence_keepalive(session))
                session_terminated = False
                log.info("Gemini Live Duplex Session Started")
                event_queue.put_nowait({"type": "session_updated"})
                session_label = f"{model_id} {interaction_id}".strip()
                event_queue.put_nowait({"type": "session_id", "session_id": session_label})

                try:
                    async for event in session.receive():
                        events_log.debug(event)
                        etype = _field(event, "event_type")

                        if etype in ("output.audio.start", "output.audio.stop"):
                            first_audio_chunk = True

                        elif etype == "output.audio.append":
                            encoded = _field(event, "data")
                            if encoded:
                                audio_bytes = (
                                    base64.b64decode(encoded) if isinstance(encoded, str) else bytes(encoded)
                                )
                                event_queue.put_nowait({
                                    "type": "audio_response",
                                    "data": audio_bytes,
                                    "is_first_in_response": first_audio_chunk,
                                })
                                first_audio_chunk = False

                        elif etype == "output.transcript.start":
                            tid = _field(event, "transcript_id")
                            source = _field(event, "source") or "model"
                            key = tid or source
                            open_transcripts[key] = {"source": source, "text": ""}
                            if source != "user":
                                first_audio_chunk = True

                        elif etype == "output.transcript.delta":
                            if _field(event, "transcription_type") == "interim":
                                continue
                            text = _field(event, "text")
                            if not text:
                                continue
                            tid = _field(event, "transcript_id")
                            source = _field(event, "source")
                            key = tid or source or "model"
                            stream = open_transcripts.setdefault(key, {"source": source or "model", "text": ""})
                            stream["text"] += text
                            if stream["source"] == "user":
                                if self.user_config.get("transcription_enabled", True):
                                    event_queue.put_nowait({
                                        "type": "transcription_received",
                                        "item_id": tid,
                                        "text": stream["text"],
                                    })
                            else:
                                event_queue.put_nowait({
                                    "type": "response_received",
                                    "item_id": tid,
                                    "text": stream["text"],
                                })

                        elif etype in ("output.transcript.stop", "output.transcript"):
                            tid = _field(event, "transcript_id")
                            source = _field(event, "source")
                            key = tid or source or "model"
                            stream = open_transcripts.pop(key, None)
                            if stream and stream["source"] == "user" and stream["text"]:
                                log.info("[TRANSCRIPTION] REALTIME: %s", stream["text"])
                            if not stream or stream["source"] != "user":
                                first_audio_chunk = True

                        elif etype == "interaction.requires_reconnection":
                            log.warning("Gemini Live Duplex session requires reconnection")

                        elif etype in ("interaction.completed", "interaction.cancelled"):
                            session_terminated = True
                            log.info("Gemini Live Duplex interaction %s", etype.split(".")[-1])
                            break

                        elif etype == "error":
                            err_obj = _field(event, "error")
                            message = (
                                _field(err_obj, "message")
                                or _field(event, "message")
                                or "Gemini Live Duplex session error"
                            )
                            raise RuntimeError(str(message))
                finally:
                    if keepalive_task is not None:
                        keepalive_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await keepalive_task
                        keepalive_task = None
                    self.session = None
                    self._resample_state = None
                    if not session_terminated and hasattr(session, "cancel"):
                        with suppress(Exception):
                            await asyncio.wait_for(session.cancel(), timeout=2.0)

            raise ConnectionError("Gemini Live Duplex session closed")
        except asyncio.CancelledError:
            raise
        except ConnectionError:
            raise
        except Exception as e:
            log.error("Gemini Live Duplex Connection Error: %s", e)
            raise
        finally:
            if keepalive_task is not None:
                keepalive_task.cancel()
                with suppress(asyncio.CancelledError):
                    await keepalive_task
            self.session = None
            self._resample_state = None
            if started_at is not None:
                await self.write_connection_time(model_id, started_at)

    async def request_response(self) -> None:
        # Gemini Live Duplex speaks continuously without manual turn triggers.
        pass

    async def request_response_if_manual_mode(self) -> None:
        pass
