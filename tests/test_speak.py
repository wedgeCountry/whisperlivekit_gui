"""Speak client tests; real loopback WebSockets, fake microphone and credential store."""

import asyncio
import json
import logging
import queue
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock

import numpy as np
import pytest
from websockets.asyncio.server import serve
from websockets.exceptions import InvalidStatus

from transcribe_app.engine_protocol import create_engine_manager
from transcribe_app.i18n import t
from transcribe_app.settings import Settings, load, save
from transcribe_app.speak_connection import (
    SpeakConnection, SpeakError, error_message, format_labeled_segments, load_api_key,
    parse_event, post_stt_wav, save_api_key, test_connection as probe_connection, wav_bytes,
)
from transcribe_app.speak_engine_manager import _Session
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


def test_backlog_drops_oldest_chunk_instead_of_faulting(monkeypatch):
    monkeypatch.setattr("transcribe_app.speak_engine_manager.AUDIO_QUEUE_MAX", 2)
    mic = MagicMock()
    open_stream = MagicMock(return_value=mic)
    monkeypatch.setattr("transcribe_app.speak_engine_manager.EngineManager.open_input_stream", open_stream)
    events = queue.Queue()
    manager = create_engine_manager(
        "speak", lambda msg: None, lambda ok: events.put(("ready", ok)),
        lambda committed, partial: None, lambda committed: None, lambda: None,
        speak=SpeakConnection(port=1),
    )
    try:
        manager._session = _Session()
        manager.open_mic_stream()
        callback = open_stream.call_args.args[0]
        chunk = np.array([[7]], dtype=np.int16)
        for _ in range(5):
            callback(chunk, 1, None, None)
        session = manager._session
        assert session.fault is None
        assert session.dropped == 3
        assert session.audio.qsize() == 2
        assert len(session.chunks) == 10  # 5 chunks × 2 bytes each — nothing lost for the WAV fallback
    finally:
        manager.shutdown()


def test_stream_failure_recovers_via_wav_fallback(monkeypatch):
    events = queue.Queue()
    mic = MagicMock()
    open_stream = MagicMock(return_value=mic)
    monkeypatch.setattr("transcribe_app.speak_engine_manager.EngineManager.open_input_stream", open_stream)
    monkeypatch.setattr("transcribe_app.speak_engine_manager.FINAL_TIMEOUT", 0.5)
    calls = []

    def fake_post(connection, language, key, wav, timeout=120.0, diarize=False):
        calls.append((language, wav, diarize))
        return "Recovered text"

    monkeypatch.setattr("transcribe_app.speak_engine_manager.post_stt_wav", fake_post)

    async def handler(ws):
        await ws.send('{"type":"final","text":"Keep this"}')
        while True:
            msg = await ws.recv()
            if isinstance(msg, str):
                assert json.loads(msg) == {"type": "end"}
                break
        await ws.wait_closed()

    async def run():
        async with serve(handler, "127.0.0.1", 0) as server:
            manager = _manager(server, events)
            try:
                manager.start("English", "")
                assert await _next(events) == ("ready", True)
                manager.start_session()
                assert await _next(events) == ("open_mic",)
                manager.open_mic_stream()
                callback = open_stream.call_args.args[0]
                callback(np.array([[1000]], dtype=np.int16), 1, None, None)
                # Wait until the stream is confirmed live before stopping:
                # stopping before the worker connected would make the session
                # return immediately (deadline already set) - a real race.
                assert await _next(events) == ("update", "Keep this", "")
                manager.stop_session()
                assert await _next(events) == ("finalise", "Recovered text")
                assert events.empty()
            finally:
                manager.shutdown()

    asyncio.run(run())
    assert len(calls) == 1
    language, wav, diarize = calls[0]
    assert language == "en"
    assert diarize is False
    assert wav.startswith(b"RIFF") and wav.endswith(np.array([[1000]], dtype="<i2").tobytes())


def test_post_stt_wav_roundtrip_and_auth_error():
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received["path"] = self.path
            received["auth"] = self.headers.get("Authorization")
            received["body"] = self.rfile.read(int(self.headers["Content-Length"]))
            if received["auth"] != "Bearer secret-key":
                self.send_response(HTTPStatus.UNAUTHORIZED)
                self.end_headers()
                return
            payload = json.dumps({"text": "Hallo Welt", "language": "de"}).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        connection = SpeakConnection("127.0.0.1", server.server_address[1])
        wav = wav_bytes(np.array([0, 1000, -1000], dtype="<i2").tobytes())
        assert post_stt_wav(connection, "de", "secret-key", wav) == "Hallo Welt"
        assert received["path"] == "/v1/stt?language=de"
        assert received["auth"] == "Bearer secret-key"
        assert wav in received["body"]
        with pytest.raises(SpeakError) as exc:
            post_stt_wav(connection, "de", "wrong-key", wav)
        assert str(exc.value) == "speak.error.auth"
    finally:
        server.shutdown()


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


def test_uri_diarize_param_is_opt_in():
    conn = SpeakConnection("127.0.0.1", 8000)
    assert conn.uri("en") == "ws://127.0.0.1:8000/v1/stt/stream?language=en"
    assert conn.uri("de", diarize=True) == "ws://127.0.0.1:8000/v1/stt/stream?language=de&diarize=true"


def test_parse_event_accepts_optional_speaker_fields():
    ev = parse_event('{"type":"final","text":"Hallo","language":"de","speaker":"Speaker 1","speaker_new":true}')
    assert ev["speaker"] == "Speaker 1" and ev["speaker_new"] is True
    assert parse_event('{"type":"final","text":"Hallo","language":"de"}')["type"] == "final"
    assert parse_event('{"type":"speakers","speakers":["Speaker 1","Speaker 2"]}')["speakers"] == ["Speaker 1", "Speaker 2"]
    with pytest.raises(SpeakError):
        parse_event('{"type":"final","text":"x","speaker":42}')
    with pytest.raises(SpeakError):
        parse_event('{"type":"final","text":"x","speaker_new":"yes"}')
    with pytest.raises(SpeakError):
        parse_event('{"type":"speakers","speakers":"Speaker 1"}')


def test_format_labeled_segments():
    segs = [
        {"text": "Hallo", "speaker": "Speaker 1"},
        {"text": "Welt", "speaker": "Speaker 2"},
        {"text": "   "},
        {"text": "unlabeled"},
    ]
    assert format_labeled_segments(segs) == "**Speaker 1:** Hallo\n**Speaker 2:** Welt unlabeled"
    assert format_labeled_segments([]) == ""


def test_settings_round_trip_speak_diarize(tmp_path):
    path = tmp_path / "settings.json"
    save(Settings(engine_type="speak", speak_diarize=True), path)
    assert load(path).speak_diarize is True
    save(Settings(), path)
    assert load(path).speak_diarize is False


def test_stream_diarize_labels_finals_and_passes_param(monkeypatch):
    events = queue.Queue()
    monkeypatch.setattr("transcribe_app.speak_engine_manager.EngineManager.open_input_stream", MagicMock())
    monkeypatch.setattr("transcribe_app.speak_engine_manager.load_api_key", lambda: "")
    received = []

    async def handler(ws):
        received.append(ws.request.path)
        await ws.send('{"type":"final","text":"Hallo","language":"en","speaker":"Speaker 1","speaker_new":true}')
        await ws.send('{"type":"final","text":"Welt","language":"en","speaker":"Speaker 2","speaker_new":true}')
        await ws.send('{"type":"speakers","speakers":["Speaker 1","Speaker 2"]}')
        await ws.recv()  # end message
        await ws.send('{"type":"done"}')

    async def run():
        async with serve(handler, "127.0.0.1", 0) as server:
            manager = create_engine_manager(
                "speak", lambda msg: None, lambda ok: events.put(("ready", ok)),
                lambda committed, partial: events.put(("update", committed, partial)),
                lambda committed: events.put(("finalise", committed)),
                lambda: events.put(("open_mic",)),
                speak=SpeakConnection(port=server.sockets[0].getsockname()[1]),
                diarize=True,
                on_session_error=lambda c, m: events.put(("error", c, m)),
            )
            try:
                manager.start("English", "")
                assert await _next(events) == ("ready", True)
                manager.start_session()
                assert await _next(events) == ("open_mic",)
                assert await _next(events) == ("update", "**Speaker 1:** Hallo", "")
                assert await _next(events) == ("update", "**Speaker 1:** Hallo\n**Speaker 2:** Welt", "")
                manager.stop_session()
                assert await _next(events) == ("finalise", "**Speaker 1:** Hallo\n**Speaker 2:** Welt")
                assert events.empty()
            finally:
                manager.shutdown()

    asyncio.run(run())
    assert received == ["/v1/stt/stream?language=en&diarize=true"]


def test_stream_diarize_graceful_when_server_sends_no_speakers(monkeypatch):
    """An old Speak server without diarization ignores the param: plain text."""
    events = queue.Queue()
    monkeypatch.setattr("transcribe_app.speak_engine_manager.EngineManager.open_input_stream", MagicMock())
    monkeypatch.setattr("transcribe_app.speak_engine_manager.load_api_key", lambda: "")

    async def handler(ws):
        await ws.send('{"type":"final","text":"Hallo Welt","language":"en"}')
        await ws.recv()
        await ws.send('{"type":"done"}')

    async def run():
        async with serve(handler, "127.0.0.1", 0) as server:
            manager = create_engine_manager(
                "speak", lambda msg: None, lambda ok: events.put(("ready", ok)),
                lambda committed, partial: events.put(("update", committed, partial)),
                lambda committed: events.put(("finalise", committed)),
                lambda: events.put(("open_mic",)),
                speak=SpeakConnection(port=server.sockets[0].getsockname()[1]),
                diarize=True,
                on_session_error=lambda c, m: events.put(("error", c, m)),
            )
            try:
                manager.start("English", "")
                assert await _next(events) == ("ready", True)
                manager.start_session()
                assert await _next(events) == ("open_mic",)
                assert await _next(events) == ("update", "Hallo Welt", "")
                manager.stop_session()
                assert await _next(events) == ("finalise", "Hallo Welt")
            finally:
                manager.shutdown()

    asyncio.run(run())


def test_post_stt_wav_diarize_prefers_labeled_segments_over_plain_text():
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received["path"] = self.path
            if "diarize=true" in self.path:
                payload = json.dumps({
                    "text": "Hallo Welt",
                    "language": "en",
                    "segments": [
                        {"start": 0.0, "end": 1.0, "text": "Hallo", "speaker": "Speaker 1"},
                        {"start": 1.5, "end": 2.5, "text": "Welt", "speaker": "Speaker 2"},
                    ],
                }).encode()
            else:
                payload = json.dumps({"text": "Hallo Welt", "language": "en"}).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        connection = SpeakConnection("127.0.0.1", server.server_address[1])
        wav = wav_bytes(np.array([0, 1000, -1000], dtype="<i2").tobytes())
        labeled = post_stt_wav(connection, "en", "", wav, diarize=True)
        assert labeled == "**Speaker 1:** Hallo\n**Speaker 2:** Welt"
        assert received["path"] == "/v1/stt?language=en&diarize=true"
        # Same server without the param (old server path): plain text fallback.
        assert post_stt_wav(connection, "en", "", wav) == "Hallo Welt"
        assert received["path"] == "/v1/stt?language=en"
    finally:
        server.shutdown()


def test_render_markdown_bolds_speaker_labels():
    app = TranscriptionApp.__new__(TranscriptionApp)
    app._text = MagicMock()
    app._text.get.return_value = "**Speaker 1:** Hallo\nplain **Speaker 2:** Welt\n"
    app._render_markdown()
    bold = [c.args for c in app._text.tag_add.call_args_list if c.args[0] == "bold"]
    assert ("bold", "1.0", "1.14") in bold   # **Speaker 1:** on line 1
    assert ("bold", "2.6", "2.20") in bold   # **Speaker 2:** on line 2


def test_format_labeled_segments_merges_same_speaker_and_newlines_on_change():
    segs = [
        {"text": "Hallo", "speaker": "Speaker 1"},
        {"text": "wie gehts", "speaker": "Speaker 1"},   # same speaker -> merged
        {"text": "Gut", "speaker": "Speaker 2"},        # change -> new line
        {"text": "und dir", "speaker": "Speaker 2"},
    ]
    assert format_labeled_segments(segs) == "**Speaker 1:** Hallo wie gehts\n**Speaker 2:** Gut und dir"


def test_stream_merges_consecutive_same_speaker_finals(monkeypatch):
    events = queue.Queue()
    monkeypatch.setattr("transcribe_app.speak_engine_manager.EngineManager.open_input_stream", MagicMock())
    monkeypatch.setattr("transcribe_app.speak_engine_manager.load_api_key", lambda: "")

    async def handler(ws):
        await ws.send('{"type":"final","text":"Hallo","language":"en","speaker":"Speaker 1","speaker_new":true}')
        await ws.send('{"type":"final","text":"wie gehts","language":"en","speaker":"Speaker 1"}')
        await ws.send('{"type":"final","text":"Gut","language":"en","speaker":"Speaker 2","speaker_new":true}')
        await ws.recv()
        await ws.send('{"type":"done"}')

    async def run():
        async with serve(handler, "127.0.0.1", 0) as server:
            manager = create_engine_manager(
                "speak", lambda msg: None, lambda ok: events.put(("ready", ok)),
                lambda committed, partial: events.put(("update", committed, partial)),
                lambda committed: events.put(("finalise", committed)),
                lambda: events.put(("open_mic",)),
                speak=SpeakConnection(port=server.sockets[0].getsockname()[1]),
                diarize=True,
                on_session_error=lambda c, m: events.put(("error", c, m)),
            )
            try:
                manager.start("English", "")
                assert await _next(events) == ("ready", True)
                manager.start_session()
                assert await _next(events) == ("open_mic",)
                assert await _next(events) == ("update", "**Speaker 1:** Hallo", "")
                assert await _next(events) == ("update", "**Speaker 1:** Hallo wie gehts", "")
                assert await _next(events) == ("update", "**Speaker 1:** Hallo wie gehts\n**Speaker 2:** Gut", "")
                manager.stop_session()
                assert await _next(events) == ("finalise", "**Speaker 1:** Hallo wie gehts\n**Speaker 2:** Gut")
            finally:
                manager.shutdown()

    asyncio.run(run())
