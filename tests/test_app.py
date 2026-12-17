import asyncio
from contextlib import suppress
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, call

import pytest


@pytest.fixture
def app_state(config):
    """Small UI boundary double; the queue and application methods stay real."""
    return NS(
        user_config=config, event_queue=asyncio.Queue(),
        session_updated=asyncio.Event(), connection_cancelled=asyncio.Event(),
        should_send_audio=asyncio.Event(), audio_player=Mock(), query_one=Mock(),
        config_manager=Mock(), notify=Mock(), restart_workers=AsyncMock(),
        ai_service=NS(request_response_if_manual_mode=AsyncMock()),
        send_mic_audio_worker=None, show_connection_error=Mock(),
        update_audio_devices=Mock(return_value="Microphone: USB mic\nOutput: Headphones"),
    )


async def process(app_module, state, events):
    task = asyncio.create_task(app_module.RealtimeApp.process_event_queue(state))
    try:
        for event in events:
            state.event_queue.put_nowait(event)
        await asyncio.wait_for(state.event_queue.join(), timeout=1)
        # Propagate handler errors rather than leaving them as background warnings.
        if task.done():
            await task
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.parametrize("play_audio", [False, True])
async def test_audio_playback_obeys_mute_setting(app_module, app_state, play_audio):
    app_state.user_config["play_audio"] = play_audio
    await process(app_module, app_state, [{"type": "audio_response", "data": b"pcm"}])
    if play_audio:
        app_state.audio_player.add_data.assert_called_once_with(b"pcm")
    else:
        app_state.audio_player.add_data.assert_not_called()


async def test_session_events_update_display_and_signal_ready(app_module, app_state):
    display = NS(session_id=None)
    app_state.query_one.return_value = display
    await process(app_module, app_state, [
        {"type": "session_id", "session_id": "s1"}, {"type": "session_updated"},
    ])
    assert display.session_id == "s1"
    assert app_state.session_updated.is_set()


@pytest.mark.parametrize("event_type,pane", [
    ("transcription_received", "#middle-pane"), ("response_received", "#lower-middle-pane"),
])
@pytest.mark.parametrize("item_id", [None, "item-1"])
async def test_transcripts_replace_pane_content(app_module, app_state, event_type, pane, item_id):
    widget = Mock()
    app_state.query_one.return_value = widget
    await process(app_module, app_state, [{"type": event_type, "item_id": item_id, "text": "Hello"}])
    assert app_state.query_one.call_args.args[0] == pane
    assert widget.method_calls == [call.clear()] + (
        [call.write(item_id)] if item_id else []
    ) + [call.write("Hello")]


async def test_bad_event_still_acknowledged_to_avoid_queue_join_deadlock(app_module, app_state):
    with pytest.raises(KeyError):
        await process(app_module, app_state, [{}])
    await asyncio.wait_for(app_state.event_queue.join(), timeout=1)


async def test_recording_toggle_updates_button_status_and_manual_response(app_module, app_state):
    app_state.session_updated.set()
    button, indicator = NS(label="Record"), NS(is_recording=False)
    app_state.query_one.side_effect = lambda selector, *args: button if selector == "#send-button" else indicator
    await app_module.RealtimeApp.toggle_recording(app_state)
    assert app_state.should_send_audio.is_set()
    assert indicator.is_recording is True
    assert button.label == "Stop"
    app_state.update_audio_devices.assert_called_once()
    app_state.ai_service.request_response_if_manual_mode.assert_not_awaited()
    await app_module.RealtimeApp.toggle_recording(app_state)
    assert not app_state.should_send_audio.is_set()
    assert indicator.is_recording is False
    assert button.label == "Record"
    app_state.ai_service.request_response_if_manual_mode.assert_awaited_once()


@pytest.mark.parametrize("play_audio,provider,modalities,expected", [
    (True, "openai", ["audio"], "Headphones [USB]"),
    (False, "openai", ["audio"], "Disabled (playback off)"),
    (True, "openai", ["text"], "Not used (text-only responses)"),
    (True, "xai", ["text"], "Not used (text-only responses)"),
    (True, "google", ["text"], "Headphones [USB]"),
    (True, "google_duplex", ["text"], "Headphones [USB]"),
])
async def test_device_display_at_automatic_recording_start(
    app_module, monkeypatch, audio_backend, play_audio, provider, modalities, expected,
):
    microphone = Mock(device=7, read_available=0)
    monkeypatch.setattr(audio_backend, "InputStream", Mock(return_value=microphone))
    monkeypatch.setattr(audio_backend, "query_devices", Mock(
        side_effect=lambda index: {"name": {7: "Microphone [USB]", 9: "Headphones [USB]"}[index]}
    ))
    monkeypatch.setattr(app_module, "AudioPlayerAsync", Mock(return_value=Mock(stream=Mock(device=9))))
    for name in ("realtime_app", "realtime_tokens"):
        monkeypatch.setattr(app_module.logging.getLogger(name), "handlers", [])

    async def connected(queue):
        queue.put_nowait({"type": "session_updated"})
        await asyncio.Event().wait()

    service = NS(handle_realtime_connection=connected, cleanup_resources=AsyncMock(),
                 request_response_if_manual_mode=AsyncMock())
    monkeypatch.setattr(app_module, "get_ai_service", Mock(return_value=service))
    app = app_module.RealtimeApp()
    app.user_config.update(immediate_initialisation=True, play_audio=play_audio,
                           ai_service=provider, output_modalities=modalities)
    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        assert app.query_one(app_module.AudioStatusIndicator).is_recording
        label = app.query_one("#audio-devices")
        assert str(label.render()) == f"Microphone: Microphone [USB]\nOutput: {expected}"
        microphone.start.assert_called_once()
        await app.toggle_recording()
        await app.toggle_recording()
        assert str(label.render()) == f"Microphone: Microphone [USB]\nOutput: {expected}"
    microphone.close.assert_called_once()


@pytest.mark.parametrize("settings", [None, {"prompt": "Updated"}])
async def test_config_save_restarts_session_but_cancel_does_nothing(app_module, app_state, settings):
    await app_module.RealtimeApp.apply_config(app_state, settings)
    if settings:
        assert app_state.user_config == settings
        app_state.config_manager.save.assert_called_once_with(settings)
        app_state.restart_workers.assert_awaited_once()
    else:
        app_state.config_manager.save.assert_not_called()
        app_state.restart_workers.assert_not_awaited()


async def test_provider_failure_cleans_resources_and_signals_disconnect(app_module, app_state, monkeypatch):
    service = NS(handle_realtime_connection=AsyncMock(side_effect=RuntimeError("Disconnected")),
                 cleanup_resources=AsyncMock())
    monkeypatch.setattr(app_module, "get_ai_service", Mock(return_value=service))
    app_state.session_updated.set()
    await app_module.RealtimeApp.handle_realtime_connection(app_state)
    app_state.show_connection_error.assert_called_once()
    assert app_state.connection_cancelled.is_set()
    assert not app_state.session_updated.is_set()
    service.cleanup_resources.assert_awaited_once()


async def test_constructor_failure_signals_disconnect_and_allows_retry(app_module, app_state, monkeypatch):
    monkeypatch.setattr(app_module, "get_ai_service", Mock(side_effect=ValueError("Bad settings")))
    await app_module.RealtimeApp.handle_realtime_connection(app_state)
    assert app_state.connection_cancelled.is_set()
    assert app_state.ai_service is None
    app_state.show_connection_error.assert_called_once()


async def test_cleanup_failure_does_not_hide_original_error_or_block_retry(app_module, app_state, monkeypatch):
    service = NS(handle_realtime_connection=AsyncMock(side_effect=RuntimeError("Connection failed")),
                 cleanup_resources=AsyncMock(side_effect=RuntimeError("Cleanup failed")))
    monkeypatch.setattr(app_module, "get_ai_service", Mock(return_value=service))
    await app_module.RealtimeApp.handle_realtime_connection(app_state)
    assert str(app_state.show_connection_error.call_args.args[0]) == "Connection failed"
    assert app_state.connection_cancelled.is_set()


async def test_cancelled_connection_does_not_show_error(app_module, app_state, monkeypatch):
    service = NS(handle_realtime_connection=AsyncMock(side_effect=asyncio.CancelledError()),
                 cleanup_resources=AsyncMock())
    monkeypatch.setattr(app_module, "get_ai_service", Mock(return_value=service))
    with pytest.raises(asyncio.CancelledError):
        await app_module.RealtimeApp.handle_realtime_connection(app_state)
    app_state.show_connection_error.assert_not_called()
    assert app_state.connection_cancelled.is_set()
    service.cleanup_resources.assert_awaited_once()


async def test_session_timeout_shows_error_instead_of_exiting(app_module, app_state):
    app_state._send_mic_audio = AsyncMock(side_effect=TimeoutError())
    app_state.handle_realtime_connection_worker = Mock(is_finished=False)
    await app_module.RealtimeApp.send_mic_audio(app_state)
    app_state.show_connection_error.assert_called_once()
    app_state.handle_realtime_connection_worker.cancel.assert_called_once()


@pytest.mark.parametrize("missing_key", [False, True])
async def test_launch_error_dialog_keeps_app_open_and_can_retry(app_module, monkeypatch, missing_key):
    monkeypatch.setattr(app_module, "AudioPlayerAsync", Mock())
    monkeypatch.setattr(app_module.RealtimeApp, "_send_mic_audio", AsyncMock())
    for name in ("realtime_app", "realtime_tokens"):
        monkeypatch.setattr(app_module.logging.getLogger(name), "handlers", [])
    if missing_key:
        monkeypatch.delenv("OPENAI_API_KEY")

    async def connected(queue):
        queue.put_nowait({"type": "session_updated"})
        await asyncio.Event().wait()

    service = NS(handle_realtime_connection=AsyncMock(side_effect=connected), cleanup_resources=AsyncMock())
    rejected = RuntimeError("Authentication rejected")
    rejected.status_code = 401
    failed_service = NS(handle_realtime_connection=AsyncMock(side_effect=rejected), cleanup_resources=AsyncMock())
    factory = Mock(side_effect=[failed_service, service] if not missing_key else [service])
    monkeypatch.setattr(app_module, "get_ai_service", factory)
    app = app_module.RealtimeApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert isinstance(app.screen, app_module.ConnectionErrorModal)
        assert app.connection_cancelled.is_set()
        log_pane = app.screen_stack[0].query_one("#bottom-pane", app_module.RichLog)
        dialog = app.screen.query_one("#connection-error-dialog")
        assert dialog.region.bottom <= log_pane.region.y
        app.post_message(app_module.TextualLogMessage("Log entry while the error is open"))
        await pilot.pause()
        assert any("Log entry while the error is open" in line.text for line in log_pane.lines)
        if missing_key:
            assert "OPENAI_API_KEY" in app.screen.message
            factory.assert_not_called()
            monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        else:
            assert "Authentication was rejected" in app.screen.message
        await pilot.click("#error-retry")
        await pilot.pause()
        assert not isinstance(app.screen, app_module.ConnectionErrorModal)
        assert app.session_updated.is_set()


async def test_drag_selection_copies_formatted_log_and_transcripts(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "AudioPlayerAsync", Mock())
    monkeypatch.setattr(app_module.RealtimeApp, "restart_workers", AsyncMock())
    monkeypatch.setattr(app_module.RealtimeApp, "on_mount", AsyncMock())
    app = app_module.RealtimeApp()
    async with app.run_test(size=(80, 30)) as pilot:
        for pane_id in ("middle-pane", "lower-middle-pane", "bottom-pane"):
            pane = app.query_one(f"#{pane_id}", app_module.RichLog)
            pane.write("[bold]Copy[/bold] this")
            await pilot.pause()
            await pilot.mouse_down(pane, offset=(1, 1))
            await pilot.hover(pane, offset=(4, 1))
            await pilot.mouse_up(pane, offset=(4, 1))
            await pilot.press("ctrl+c")
            assert app.clipboard == "Copy"
            app.clear_selection()
            app.copy_to_clipboard("")


@pytest.mark.parametrize("status", [401, 403, 429])
def test_error_message_explains_status_without_leaking_credentials(config, status):
    from speaknow_ai_realtime_text_to_speech.connection_errors import connection_error_message

    error = RuntimeError("secret-api-key must never be displayed")
    error.status_code = status
    message = connection_error_message(error, config)
    assert "secret-api-key" not in message
    assert ("Authentication" if status != 429 else "quota") in message


@pytest.mark.parametrize("service_name", ["google", "google_duplex"])
def test_websocket_404_explains_handshake_without_exposing_response_body(config, service_name):
    from websockets.datastructures import Headers
    from websockets.exceptions import InvalidStatus
    from websockets.http11 import Response

    from speaknow_ai_realtime_text_to_speech.connection_errors import connection_error_message

    response = Response(404, "Not Found", Headers(), b"private provider response")
    message = connection_error_message(InvalidStatus(response), {**config, "ai_service": service_name})

    assert "WebSocket handshake (HTTP 404 Not Found)" in message
    assert "before SpeakNow could send the model selection" in message
    assert "private provider response" not in message
    assert "model selection" not in connection_error_message(InvalidStatus(response), config)
