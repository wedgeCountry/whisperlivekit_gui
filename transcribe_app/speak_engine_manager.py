"""Remote transcription backend: one Speak WebSocket per recording.

Reliability (learned from the speak web example): the microphone opens
immediately and audio buffers while the socket connects; a full queue drops
the oldest chunk instead of killing the session; a stalled send only marks
the stream broken, and the whole recording is then recovered through the
non-streaming POST /v1/stt (WAV upload fallback).
"""

import asyncio
import logging
import queue
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

_log = logging.getLogger(__name__)

from transcribe_app.config import LANGUAGE_OPTS
from transcribe_app.engine_manager import EngineManager
from transcribe_app.engine_protocol import EngineManagerProtocol
from transcribe_app.i18n import t
from transcribe_app.speak_connection import (
    END_MESSAGE, FINAL_TIMEOUT, OPEN_TIMEOUT, SpeakConnection, SpeakError,
    connect_speak, error_message, load_api_key, parse_event, post_stt_wav, wav_bytes,
)

# PortAudio -> network thread buffer, in chunks. Bounded so a stalled server
# can't grow it indefinitely (~5 min at 0.3 s chunks, matching the server's
# session limit); on overflow the oldest chunk is dropped, never a fault.
AUDIO_QUEUE_MAX = 1000

# Cap on the full-recording buffer kept for the WAV fallback. At 32 KB/s
# (16 kHz int16 mono), 512 MB ≈ 4.4 hours of audio. When exceeded, the oldest
# bytes are dropped (FIFO) in blocks to avoid per-chunk memmove costs. Live
# transcription is unaffected — only the WAV fallback loses ancient audio.
MAX_CHUNKS_BYTES = 512 * 1024 * 1024
_CHUNKS_TRIM_TARGET = int(MAX_CHUNKS_BYTES * 0.9)  # trim down to 90% when over cap


class _StreamBroken(Exception):
    """Internal: a send stalled; the session is recovered via the WAV fallback."""


def _append_labeled(segments: list[str], text: str, speaker: str | None) -> None:
    """Append a final segment to the transcript.

    Same speaker as the previous segment -> append to the existing labeled
    block (no repeated label).  Speaker change -> start a new line with a
    fresh label.  Unlabeled segments are appended as plain text.
    """
    if not speaker:
        segments.append(text)
        return
    prefix = f"**{speaker}:**"
    if segments and segments[-1].startswith(prefix):
        segments[-1] = f"{segments[-1]} {text}"
    else:
        entry = f"{prefix} {text}"
        segments.append(f"\n{entry}" if segments else entry)


@dataclass
class _Session:
    audio: queue.Queue[bytes] = field(default_factory=lambda: queue.Queue(maxsize=AUDIO_QUEUE_MAX))
    chunks: bytearray = field(default_factory=bytearray)  # full recording, for the WAV fallback
    chunks_dropped: int = 0  # bytes dropped from the front due to MAX_CHUNKS_BYTES cap
    stream_broken: bool = False
    dropped: int = 0
    finished: threading.Event = field(default_factory=threading.Event)
    deadline: float | None = None  # set by Tk after closing the microphone
    fault: str | None = None
    # Published by the network thread; Tk/PortAudio only use call_soon_threadsafe.
    worker: tuple[asyncio.AbstractEventLoop, asyncio.Task, asyncio.Event] | None = None
    segments: list[str] = field(default_factory=list)
    end_sent: bool = False

    def wake_sender(self) -> None:
        if self.worker is not None:
            loop, _, wake = self.worker
            with suppress(RuntimeError):  # loop may have closed meanwhile
                loop.call_soon_threadsafe(wake.set)


class SpeakEngineManager(EngineManagerProtocol):
    def __init__(
        self, on_status: Callable[[str], None], on_ready: Callable[[bool], None],
        on_update: Callable[[str, str], None], on_finalise: Callable[[str], None],
        on_open_mic: Callable[[], None], *, connection: SpeakConnection,
        on_session_error: Callable[[str, str], None], diarize: bool = False,
    ) -> None:
        self._on_status = on_status
        self._on_ready = on_ready
        self._on_update = on_update
        self._on_finalise = on_finalise
        self._on_open_mic = on_open_mic
        self._on_session_error = on_session_error
        self._connection = connection
        self._diarize = diarize
        self._language = "en"
        self._session: _Session | None = None
        self._stream = None  # Owned by Tk, never closed from PortAudio or the worker.
        self._closed = False
        self.mic_gain = 1.0
        self.audio_sink: Callable[[np.ndarray], None] | None = None

    def start(self, lang: str, prompt: str, speed: str = "normal", compute_device: str = "cpu") -> None:
        # Don't load a model or require a reachable server at GUI startup.
        self._language = LANGUAGE_OPTS[lang]["lan"]
        self._on_status(t("speak.status.ready", lang=lang))
        self._on_ready(True)

    def reload(self, lang: str, prompt: str, speed: str = "normal", compute_device: str | None = None) -> None:
        self.start(lang, prompt)

    def start_session(self) -> None:
        if self._closed or (self._session is not None and not self._session.finished.is_set()):
            _log.debug("start_session: skipped (closed=%s, session_active=%s)",
                       self._closed, self._session is not None and not self._session.finished.is_set())
            return
        session = self._session = _Session()
        _log.debug("start_session: new session created, language=%s", self._language)
        self._on_status(t("speak.status.connecting"))
        # Open the mic now; audio buffers in the session queue until the
        # WebSocket is up, so no speech is lost while connecting.
        self._on_open_mic()
        threading.Thread(target=self._run, args=(session, self._language), daemon=True, name="speak_session").start()

    def open_mic_stream(self, device: int | None = None) -> None:
        session = self._session
        if session is None or session.deadline is not None or session.finished.is_set() or self._closed:
            _log.debug("open_mic_stream: skipped (session=%s, deadline=%s, finished=%s, closed=%s)",
                       session is not None, session.deadline if session else None,
                       session.finished.is_set() if session else None, self._closed)
            return

        _chunk_count = [0]

        def callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            if status:
                _log.warning("sounddevice stream status: %s", status)
            if self._closed or session.deadline is not None:
                return
            if self.mic_gain == 1.0:
                audio = indata.astype("<i2", copy=False)
            else:
                audio = (indata.astype(np.float32) * self.mic_gain).clip(-32768, 32767).astype("<i2")
            pcm = audio.tobytes()
            _chunk_count[0] += 1
            if _chunk_count[0] % 50 == 0:
                _log.debug("mic callback: %d chunks captured, queue_size=%d, dropped=%d, chunks_bytes=%d",
                           _chunk_count[0], session.audio.qsize(), session.dropped, len(session.chunks))
            session.chunks.extend(pcm)  # full recording, for the WAV fallback
            if len(session.chunks) > MAX_CHUNKS_BYTES:
                # FIFO truncation: drop oldest bytes. Trim down to 90% of the
                # cap in one block rather than per-chunk, so the memmove cost
                # is paid once per ~10% of cap instead of on every callback.
                excess = len(session.chunks) - _CHUNKS_TRIM_TARGET
                del session.chunks[:excess]
                session.chunks_dropped += excess
                _log.warning(
                    "mic callback: chunks cap exceeded — dropped %d oldest bytes "
                    "(total dropped=%d, remaining=%d bytes)",
                    excess, session.chunks_dropped, len(session.chunks),
                )
            if session.finished.is_set() or session.fault is not None:
                return
            try:
                session.audio.put_nowait(pcm)
            except queue.Full:
                # A stalled connection must not kill the session: drop the
                # oldest queued chunk and keep going.
                _log.warning("mic callback: audio queue full (max=%d), dropping oldest chunk (total dropped=%d)",
                             AUDIO_QUEUE_MAX, session.dropped + 1)
                with suppress(queue.Empty):
                    session.audio.get_nowait()
                with suppress(queue.Full):
                    session.audio.put_nowait(pcm)
                session.dropped += 1
            session.wake_sender()
            if self.audio_sink is not None:
                self.audio_sink(audio)

        try:
            _log.debug("open_mic_stream: opening stream, device=%s", device)
            self._on_status(t("status.recording"))
            self._stream = EngineManager.open_input_stream(callback, device, self._on_status)
            _log.debug("open_mic_stream: stream opened: %s", self._stream)
        except Exception:
            _log.error("open_mic_stream: failed to open stream", exc_info=True)
            session.fault = "speak.error.mic"
            session.wake_sender()

    def stop_session(self) -> None:
        session = self._session
        stream, self._stream = self._stream, None
        _log.debug("stop_session: stream=%s, session=%s", stream is not None, session is not None)
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                _log.warning("stop_session: stream.stop() failed", exc_info=True)
                if session is not None:
                    session.fault = "speak.error.mic"
            finally:
                with suppress(Exception):
                    stream.close()
        if session is not None and session.deadline is None:
            session.deadline = time.monotonic() + FINAL_TIMEOUT
            _log.debug("stop_session: deadline set to %.1fs from now (FINAL_TIMEOUT=%d)", FINAL_TIMEOUT, FINAL_TIMEOUT)
            session.wake_sender()

    def shutdown(self) -> None:
        self._closed = True
        self.stop_session()
        worker = self._session.worker if self._session is not None else None
        if worker is not None:
            loop, task, _ = worker
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)

    @property
    def whisper_asr(self) -> None:
        return None

    def transcribe_audio(self, audio: np.ndarray, prompt: str) -> None:
        return None

    def _run(self, session: _Session, language: str) -> None:
        _log.debug("_run: starting session thread for language=%s", language)
        error = None
        key = ""
        try:
            key = load_api_key() if self._connection.has_key and not self._closed else ""
            _log.debug("_run: connecting to %s:%d (tls=%s, has_key=%s)",
                       self._connection.host, self._connection.port, self._connection.tls, self._connection.has_key)
            asyncio.run(self._stream_session(session, language, key))
        except asyncio.CancelledError:
            _log.debug("_run: cancelled")
            return  # app closed or manager replaced
        except _StreamBroken:
            _log.warning("_run: stream broken — will attempt WAV fallback (%d bytes captured, %d dropped)",
                         len(session.chunks), session.chunks_dropped)
        except Exception as exc:
            _log.error("_run: session failed", exc_info=True)
            error = error_message(exc)
        finally:
            session.finished.set()
            _log.debug("_run: session finished (error=%s, stream_broken=%s, fault=%s, chunks_bytes=%d, chunks_dropped=%d, dropped=%d)",
                       error, session.stream_broken, session.fault, len(session.chunks), session.chunks_dropped, session.dropped)
        if self._closed:
            return
        committed = " ".join(session.segments).replace(" \n", "\n")
        if session.chunks and session.fault is None and (error is not None or session.stream_broken):
            # The stream failed mid-recording: recover the whole recording via
            # the non-streaming endpoint (same fallback as the speak web example).
            _log.info("_run: attempting WAV fallback recovery (%d bytes, %d dropped from front)",
                      len(session.chunks), session.chunks_dropped)
            try:
                text = post_stt_wav(self._connection, language, key, wav_bytes(bytes(session.chunks)), diarize=self._diarize)
            except Exception as exc:
                _log.error("_run: WAV fallback failed", exc_info=True)
                error = error or error_message(exc)
            else:
                if text:
                    _log.info("_run: WAV fallback succeeded (%d chars)", len(text))
                    committed = text  # full re-transcription supersedes partial finals
                    error = None
        if error is None:
            _log.debug("_run: finalising with %d chars", len(committed))
            self._on_finalise(committed)
        else:
            _log.warning("_run: session error: %s", error)
            self._on_session_error(committed, error)

    async def _stream_session(self, session: _Session, language: str, key: str) -> None:
        wake = asyncio.Event()
        session.worker = (asyncio.get_running_loop(), asyncio.current_task(), wake)
        if self._closed or session.deadline is not None:
            _log.debug("_stream_session: early return (closed=%s, deadline=%s)", self._closed, session.deadline)
            return
        _log.debug("_stream_session: connecting WebSocket")
        async with connect_speak(self._connection, language, key, self._diarize) as websocket:
            _log.debug("_stream_session: WebSocket connected, starting send/recv tasks")
            tasks = [asyncio.create_task(self._send(websocket, session, wake)),
                     asyncio.create_task(self._receive(websocket, session))]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                _log.debug("_stream_session: cleaning up tasks")
                # Tell the audio callback to stop enqueueing immediately, even while closing.
                session.finished.set()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def _send(self, websocket, session: _Session, wake: asyncio.Event) -> None:
        _sent = 0
        while True:
            wake.clear()
            if session.fault is not None:
                _log.warning("_send: session fault: %s", session.fault)
                raise SpeakError(session.fault)
            deadline = session.deadline
            timeout = OPEN_TIMEOUT if deadline is None else min(OPEN_TIMEOUT, deadline - time.monotonic())
            if timeout <= 0:
                _log.warning("_send: deadline exceeded, marking stream broken")
                session.stream_broken = True
                raise _StreamBroken
            try:
                audio = session.audio.get_nowait()
            except queue.Empty:
                if deadline is None:
                    await wake.wait()
                    continue
                _log.debug("_send: queue empty and deadline set — sending END_MESSAGE")
                session.end_sent = True
                audio = END_MESSAGE
            try:
                async with asyncio.timeout(timeout):
                    await websocket.send(audio)
                _sent += 1
                if _sent % 100 == 0:
                    _log.debug("_send: %d chunks sent", _sent)
            except TimeoutError:
                # A stalled send must not kill the session — the recording is
                # recovered via the WAV fallback once this task group ends.
                _log.warning("_send: send timed out after %.1fs — marking stream broken", timeout)
                session.stream_broken = True
                raise _StreamBroken from None
            if session.end_sent:
                # The receiver finishes this task group when it sees `done`.
                _log.debug("_send: END sent, waiting for receiver")
                await asyncio.sleep(max(0, deadline - time.monotonic()))
                _log.warning("_send: final timeout reached")
                session.stream_broken = True
                raise SpeakError("speak.error.final_timeout")

    async def _receive(self, websocket, session: _Session) -> None:
        _recv_count = 0
        while True:
            raw = await websocket.recv()
            _recv_count += 1
            event = parse_event(raw)
            kind = event["type"]
            _log.debug("_receive: event #%d type=%s", _recv_count, kind)
            if kind == "done":
                if not session.end_sent:
                    _log.warning("_receive: got 'done' but end was not sent — unexpected disconnect")
                    raise SpeakError("speak.error.disconnected")
                _log.debug("_receive: got 'done', returning")
                return
            if kind == "speakers":
                continue  # session summary; labels are already on the final events
            text = event["text"].strip()
            speaker = event.get("speaker")
            if kind == "final":
                _log.debug("_receive: final segment: %r (speaker=%s)", text[:80], speaker)
                if text:
                    _append_labeled(session.segments, text, speaker)
                text = ""
            elif speaker and text:
                # live preview of the in-progress segment, incl. the first
                # speaker who is labeled from the first partial on
                text = f"**{speaker}:** {text}"
            committed = " ".join(session.segments).replace(" \n", "\n")
            self._on_update(committed, text)
