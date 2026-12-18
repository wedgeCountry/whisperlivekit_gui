"""Remote transcription backend: one Speak WebSocket per recording.

Reliability (learned from the speak web example): the microphone opens
immediately and audio buffers while the socket connects; a full queue drops
the oldest chunk instead of killing the session; a stalled send only marks
the stream broken, and the whole recording is then recovered through the
non-streaming POST /v1/stt (WAV upload fallback).
"""

import asyncio
import queue
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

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
    chunks: list[bytes] = field(default_factory=list)  # full recording, kept for the WAV fallback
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
            return
        session = self._session = _Session()
        self._on_status(t("speak.status.connecting"))
        # Open the mic now; audio buffers in the session queue until the
        # WebSocket is up, so no speech is lost while connecting.
        self._on_open_mic()
        threading.Thread(target=self._run, args=(session, self._language), daemon=True).start()

    def open_mic_stream(self, device: int | None = None) -> None:
        session = self._session
        if session is None or session.deadline is not None or session.finished.is_set() or self._closed:
            return

        def callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            if self._closed or session.deadline is not None:
                return
            if self.mic_gain == 1.0:
                audio = indata.astype("<i2", copy=False)
            else:
                audio = (indata.astype(np.float32) * self.mic_gain).clip(-32768, 32767).astype("<i2")
            pcm = audio.tobytes()
            session.chunks.append(pcm)  # full recording, for the WAV fallback
            if session.finished.is_set() or session.fault is not None:
                return
            try:
                session.audio.put_nowait(pcm)
            except queue.Full:
                # A stalled connection must not kill the session: drop the
                # oldest queued chunk and keep going.
                with suppress(queue.Empty):
                    session.audio.get_nowait()
                with suppress(queue.Full):
                    session.audio.put_nowait(pcm)
                session.dropped += 1
            session.wake_sender()
            if self.audio_sink is not None:
                self.audio_sink(audio)

        try:
            self._on_status(t("status.recording"))
            self._stream = EngineManager.open_input_stream(callback, device, self._on_status)
        except Exception:
            session.fault = "speak.error.mic"
            session.wake_sender()

    def stop_session(self) -> None:
        session = self._session
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                if session is not None:
                    session.fault = "speak.error.mic"
            finally:
                with suppress(Exception):
                    stream.close()
        if session is not None and session.deadline is None:
            session.deadline = time.monotonic() + FINAL_TIMEOUT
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
        error = None
        key = ""
        try:
            key = load_api_key() if self._connection.has_key and not self._closed else ""
            asyncio.run(self._stream_session(session, language, key))
        except asyncio.CancelledError:
            return  # app closed or manager replaced
        except _StreamBroken:
            pass  # stalled send — recovered via the WAV fallback below
        except Exception as exc:
            error = error_message(exc)
        finally:
            session.finished.set()
        if self._closed:
            return
        committed = " ".join(session.segments).replace(" \n", "\n")
        if session.chunks and session.fault is None and (error is not None or session.stream_broken):
            # The stream failed mid-recording: recover the whole recording via
            # the non-streaming endpoint (same fallback as the speak web example).
            try:
                text = post_stt_wav(self._connection, language, key, wav_bytes(b"".join(list(session.chunks))), diarize=self._diarize)
            except Exception as exc:
                error = error or error_message(exc)
            else:
                if text:
                    committed = text  # full re-transcription supersedes partial finals
                    error = None
        if error is None:
            self._on_finalise(committed)
        else:
            self._on_session_error(committed, error)

    async def _stream_session(self, session: _Session, language: str, key: str) -> None:
        wake = asyncio.Event()
        session.worker = (asyncio.get_running_loop(), asyncio.current_task(), wake)
        if self._closed or session.deadline is not None:
            return
        async with connect_speak(self._connection, language, key, self._diarize) as websocket:
            tasks = [asyncio.create_task(self._send(websocket, session, wake)),
                     asyncio.create_task(self._receive(websocket, session))]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                # Tell the audio callback to stop enqueueing immediately, even while closing.
                session.finished.set()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def _send(self, websocket, session: _Session, wake: asyncio.Event) -> None:
        while True:
            wake.clear()
            if session.fault is not None:
                raise SpeakError(session.fault)
            deadline = session.deadline
            timeout = OPEN_TIMEOUT if deadline is None else min(OPEN_TIMEOUT, deadline - time.monotonic())
            if timeout <= 0:
                session.stream_broken = True
                raise _StreamBroken
            try:
                audio = session.audio.get_nowait()
            except queue.Empty:
                if deadline is None:
                    await wake.wait()
                    continue
                session.end_sent = True
                audio = END_MESSAGE
            try:
                async with asyncio.timeout(timeout):
                    await websocket.send(audio)
            except TimeoutError:
                # A stalled send must not kill the session — the recording is
                # recovered via the WAV fallback once this task group ends.
                session.stream_broken = True
                raise _StreamBroken from None
            if session.end_sent:
                # The receiver finishes this task group when it sees `done`.
                await asyncio.sleep(max(0, deadline - time.monotonic()))
                session.stream_broken = True
                raise SpeakError("speak.error.final_timeout")

    async def _receive(self, websocket, session: _Session) -> None:
        while True:
            event = parse_event(await websocket.recv())
            kind = event["type"]
            if kind == "done":
                if not session.end_sent:
                    raise SpeakError("speak.error.disconnected")
                return
            if kind == "speakers":
                continue  # session summary; labels are already on the final events
            text = event["text"].strip()
            speaker = event.get("speaker")
            if kind == "final":
                if text:
                    _append_labeled(session.segments, text, speaker)
                text = ""
            elif speaker and text:
                # live preview of the in-progress segment, incl. the first
                # speaker who is labeled from the first partial on
                text = f"**{speaker}:** {text}"
            committed = " ".join(session.segments).replace(" \n", "\n")
            self._on_update(committed, text)
