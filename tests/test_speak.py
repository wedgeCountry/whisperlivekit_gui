"""Speak client tests; real loopback WebSockets, fake microphone and credential store."""

import asyncio
import json
import logging
import queue
from http import HTTPStatus
from unittest.mock import MagicMock

import numpy as np
import pytest
from websockets.asyncio.server import serve
from websockets.exceptions import InvalidStatus

from transcribe_app.engine_protocol import create_engine_manager
from transcribe_app.i18n import t
from transcribe_app.settings import Settings, load, save
from transcribe_app.speak_connection import (
    SpeakConnection, error_message, load_api_key, save_api_key, test_connection as probe_connection,
)
from transcribe_app.ui.main_window import TranscriptionApp


@pytest.mark.parametrize("host", ["", "ws://localhost", "localhost:8000", "example.net/path", "a@b", "[example.net]"])
def test_rejects_non_host_inputs(host):
    with pytest.raises(ValueError):
        SpeakConnection(host)


def test_settings_round_trip_without_secret(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    store = MagicMock()
    monkeypatch.setattr("transcribe_app.speak_connection._credential_store", lambda: store)
    store.get_password.return_value = "test-secret"
    save_api_key("test-secret")
    store.set_password.assert_called_once()
    assert load_api_key() == "test-secret"
    connection = SpeakConnection("[::1]", 8443, tls=True, has_key=True)
    save(Settings(engine_type="speak", speak=connection), path)
    stored = load(path)
    assert stored.engine_type == "speak"
    assert stored.speak == connection
    assert stored.speak.uri("de") == "wss://[::1]:8443/v1/stt/stream?language=de"
    assert "test-secret" not in path.read_text(encoding="utf-8")
    save_api_key("")
    store.delete_password.assert_called_once()


def test_invalid_saved_endpoint_falls_back(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"engine_type":"speak","speak":{"host":"https://invalid","port":true}}', encoding="utf-8")
    assert load(path).speak == SpeakConnection()


def _manager(server, events, *, has_key=False):
    return create_engine_manager(
        "speak", lambda msg: None, lambda ok: events.put(("ready", ok)),
        lambda committed, partial: events.put(("update", committed, partial)),
        lambda committed: events.put(("finalise", committed)),
        lambda: events.put(("open_mic",)),
        speak=SpeakConnection(port=server.sockets[0].getsockname()[1], has_key=has_key),
        on_session_error=lambda committed, msg: events.put(("error", committed, msg)),
    )


async def _next(events):
    return await asyncio.to_thread(events.get, True, 4)


def test_streams_audio_and_flushes_all_final_segments(monkeypatch):
    events = queue.Queue()
    mic = MagicMock()
    open_stream = MagicMock(return_value=mic)
    monkeypatch.setattr("transcribe_app.speak_engine_manager.EngineManager.open_input_stream", open_stream)
    monkeypatch.setattr("transcribe_app.speak_engine_manager.load_api_key", lambda: "test-key")
    received = []

    async def handler(ws):
        received.append((ws.request.path, ws.request.headers["Authorization"], await ws.recv()))
        for event in [
            {"type": "partial", "text": "Hal"},
            {"type": "partial", "text": "Hallo"},
            {"type": "final", "text": "Hallo"},
            {"type": "partial", "text": "Wel"},
        ]:
            await ws.send(json.dumps(event))
        received.append(json.loads(await ws.recv()))
        await ws.send('{"type":"final","text":"Welt"}')
        await ws.send('{"type":"done"}')

    async def run():
        async with serve(handler, "127.0.0.1", 0) as server:
            manager = _manager(server, events, has_key=True)
            try:
                manager.start("Deutsch", "not sent")
                assert await _next(events) == ("ready", True)
                manager.start_session()
                assert await _next(events) == ("open_mic",)
                manager.mic_gain = 2
                manager.open_mic_stream(device=3)
                callback, device, _ = open_stream.call_args.args
                assert device == 3
                callback(np.array([[1000], [-20000]], dtype=np.int16), 2, None, None)
                assert await _next(events) == ("update", "", "Hal")
                assert await _next(events) == ("update", "", "Hallo")
                assert await _next(events) == ("update", "Hallo", "")
                assert await _next(events) == ("update", "Hallo", "Wel")
                manager.stop_session()
                assert await _next(events) == ("update", "Hallo Welt", "")
                assert await _next(events) == ("finalise", "Hallo Welt")
                mic.close.assert_called_once()
            finally:
                manager.shutdown()

    asyncio.run(run())
    pcm = np.array([2000, -32768], dtype="<i2").tobytes()
    assert received == [("/v1/stt/stream?language=de", "Bearer test-key", pcm), {"type": "end"}]


@pytest.mark.parametrize("server_event, error_key", [
    ('{"type":"error","message":"session too long"}', "speak.error.limit"),
    (None, "speak.error.disconnected"),
])
def test_failure_preserves_finals_and_discards_preview(server_event, error_key):
    events = queue.Queue()

    async def handler(ws):
        await ws.send('{"type":"final","text":"Keep this"}')
        await ws.send('{"type":"partial","text":"Not confirmed"}')
        if server_event:
            await ws.send(server_event)

    async def run():
        async with serve(handler, "127.0.0.1", 0) as server:
            manager = _manager(server, events)
            try:
                manager.start_session()
                assert await _next(events) == ("open_mic",)
                assert await _next(events) == ("update", "Keep this", "")
                assert await _next(events) == ("update", "Keep this", "Not confirmed")
                assert await _next(events) == ("error", "Keep this", t(error_key))
                assert events.empty()
            finally:
                manager.shutdown()

    asyncio.run(run())


def test_stop_times_out_if_server_doesnt_send_done(monkeypatch):
    events = queue.Queue()
    monkeypatch.setattr("transcribe_app.speak_engine_manager.FINAL_TIMEOUT", 0.1)

    async def handler(ws):
        await ws.send('{"type":"final","text":"Keep this"}')
        assert json.loads(await ws.recv()) == {"type": "end"}
        await ws.wait_closed()

    async def run():
        async with serve(handler, "127.0.0.1", 0) as server:
            manager = _manager(server, events)
            try:
                manager.start_session()
                assert await _next(events) == ("open_mic",)
                assert await _next(events) == ("update", "Keep this", "")
                manager.stop_session()
                assert await _next(events) == ("error", "Keep this", t("speak.error.final_timeout"))
            finally:
                manager.shutdown()

    asyncio.run(run())


def test_probe_checks_auth_and_sends_no_audio(caplog):
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.WARNING, logger="websockets.server")
    received = []

    def authenticate(conn, request):
        if request.headers.get("Authorization") != "Bearer correct-test-key":
            return conn.respond(HTTPStatus.FORBIDDEN, "Forbidden")
        return None

    async def handler(ws):
        received.append(json.loads(await ws.recv()))
        await ws.send('{"type":"done"}')

    async def run():
        async with serve(handler, "127.0.0.1", 0, process_request=authenticate) as server:
            connection = SpeakConnection(port=server.sockets[0].getsockname()[1])
            with pytest.raises(InvalidStatus) as exc:
                await probe_connection(connection, "en", "wrong-test-key")
            assert error_message(exc.value) == t("speak.error.auth")
            await probe_connection(connection, "en", "correct-test-key")

    asyncio.run(run())
    assert received == [{"type": "end"}]
    assert "test-key" not in caplog.text


def test_probe_never_follows_redirect_with_api_key():
    redirected = []

    async def handler(ws):
        redirected.append(ws.request.headers.get("Authorization"))

    async def run():
        async with serve(handler, "127.0.0.1", 0) as target:
            port = target.sockets[0].getsockname()[1]

            def redirect(conn, request):
                response = conn.respond(HTTPStatus.TEMPORARY_REDIRECT, "Redirect")
                response.headers["Location"] = f"ws://127.0.0.1:{port}/"
                return response

            async with serve(handler, "127.0.0.1", 0, process_request=redirect) as server:
                connection = SpeakConnection(port=server.sockets[0].getsockname()[1])
                with pytest.raises(InvalidStatus):
                    await probe_connection(connection, "en", "secret")

    asyncio.run(run())
    assert not redirected


def test_gui_recovers_from_remote_error():
    app = TranscriptionApp.__new__(TranscriptionApp)
    app._ui_queue = queue.Queue()
    app._ui_queue.put(("session_error", "Keep this", "Server disconnected"))
    app._active_engine_type = "speak"
    app._recording = True
    app._stop_recording = MagicMock(side_effect=lambda: setattr(app, "_recording", False))
    app._set_text = MagicMock()
    app._postprocess = MagicMock()
    app._status_var = MagicMock()
    app._status_restore_id = "pending status restore"
    app.root = MagicMock()
    app._poll_ui()
    app._stop_recording.assert_called_once()
    app._set_text.assert_called_once_with("Keep this", "")
    app._postprocess.assert_called_once()
    app.root.after_cancel.assert_called_once_with("pending status restore")
    app._status_var.set.assert_called_once_with("Server disconnected")
