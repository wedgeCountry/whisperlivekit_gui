"""End-to-end test: GUI Speak engine manager against a real Speak server on localhost:8000.

The Speak repository (env SPEAK_REPO, or a sibling checkout) is started as a
real uvicorn server on 127.0.0.1:8000 with fake STT/VAD/embedding models but
the real FastAPI app, WebSocket protocol, endpointing and speaker registry.
A synthetic two-speaker conversation (A = 120 Hz, B = 210 Hz voices) is streamed
through the GUI's SpeakEngineManager exactly as the microphone callback would,
and the final transcript is asserted to contain every turn with its speaker
label — no content loss, speakers shown.

Skipped when the speak repo or port 8000 is unavailable.
"""

import os
import queue
import socket
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

SR = 16000
FRAME = 512
TURNS = [("A", 2.0), ("B", 2.0), ("A", 1.0), ("B", 2.5)]
PAUSE_S = 1.2
F0 = {"A": 120.0, "B": 210.0}


def _speak_repo() -> Path | None:
    env = os.environ.get("SPEAK_REPO")
    candidates = [Path(env)] if env else []
    candidates += [Path(__file__).resolve().parent.parent.parent / "github__wedgeCountry__speak",
                   Path(__file__).resolve().parents[2] / "speak"]
    for c in candidates:
        if c and (c / "app" / "main.py").is_file():
            return c
    return None


speak_repo = _speak_repo()
pytestmark = pytest.mark.skipif(speak_repo is None, reason="speak repo not found (set SPEAK_REPO)")

if speak_repo is not None:
    sys.path.insert(0, str(speak_repo))


def _voice(speaker: str, seconds: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = F0[speaker]
    sig = sum((1.0 / k) * np.sin(2 * np.pi * f0 * k * t) for k in range(1, 6))
    sig *= (0.6 + 0.4 * np.sin(2 * np.pi * 4.5 * t)) ** 2
    sig += 0.05 * rng.standard_normal(t.size)
    return (0.5 * sig / np.max(np.abs(sig))).astype(np.float32)


def conversation_audio() -> np.ndarray:
    parts = []
    for i, (speaker, seconds) in enumerate(TURNS):
        parts.append(_voice(speaker, seconds, seed=1000 + i))
        parts.append(np.zeros(int(PAUSE_S * SR), dtype=np.float32))
    parts.append(np.zeros(int(1.5 * SR), dtype=np.float32))
    return np.concatenate(parts)


def conversation_vad_pattern() -> list[bool]:
    pattern = []
    for _speaker, seconds in TURNS:
        pattern += [True] * int(round(seconds * SR / FRAME))
        pattern += [False] * int(round(PAUSE_S * SR / FRAME))
    pattern += [False] * int(round(1.5 * SR / FRAME))
    return pattern


class _FakeSTT:
    sample_rate = SR

    def transcribe(self, audio, language=None, vad=True):
        if audio is None or audio.size < SR // 10:
            return ""
        return f"heard {audio.size / SR:.1f}s"

    def detect_language(self, audio):
        return "en", 0.99


class _PatternVAD:
    def __init__(self, pattern):
        self.pattern = list(pattern)
        self.pos = 0

    def reset(self):
        pass

    def __call__(self, frame):
        v = self.pattern[self.pos] if self.pos < len(self.pattern) else False
        self.pos += 1
        return v


class _FakeLID:
    def detect(self, audio):
        return "en", 0.99


class _FakeTTS:
    sample_rate = 24000

    def synthesize(self, text, voice=None, language=None):
        return np.zeros(100, dtype=np.float32)

    def synthesize_stream(self, sentences, voice=None, language=None):
        return iter(())

    def sample_rate_for(self, language=None):
        return self.sample_rate


class _FrequencyEmbedder:
    """Content-based stand-in for the ONNX model: band energy at each speaker's
    fundamental, so A (120 Hz) -> [1, 0] and B (210 Hz) -> [0, 1]."""

    def embed(self, audio):
        n = audio.size
        spec = np.abs(np.fft.rfft(audio * np.hanning(n)))
        freqs = np.fft.rfftfreq(n, 1 / SR)
        v = np.zeros(2, dtype=np.float32)
        for i, f0 in enumerate((F0["A"], F0["B"])):
            band = (freqs > f0 - 15) & (freqs < f0 + 15)
            v[i] = spec[band].max() if band.any() else 0.0
        norm = float(np.linalg.norm(v))
        return v / norm if norm else v


def _port_8000_free() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", 8000))
        except OSError:
            return False
    return True


@pytest.fixture
def speak_server():
    if not _port_8000_free():
        pytest.skip("localhost:8000 is already in use")
    import uvicorn
    from app.config import Settings
    from app.main import create_app

    app = create_app(
        settings=Settings(),
        stt_engine=_FakeSTT(),
        tts_engine=_FakeTTS(),
        vad_factory=lambda: _PatternVAD(conversation_vad_pattern()),
        lid_factory=lambda: _FakeLID(),
        llm_client=object(),
        speaker_factory=lambda: _FrequencyEmbedder(),
    )
    config = uvicorn.Config(app, host="127.0.0.1", port=8000, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        if time.monotonic() > deadline:
            pytest.fail("speak server did not start on localhost:8000")
        time.sleep(0.05)
    yield "127.0.0.1", 8000
    server.should_exit = True
    thread.join(timeout=5)


def test_e2e_gui_manager_against_real_speak_server(speak_server, monkeypatch):
    from transcribe_app.engine_protocol import create_engine_manager
    from transcribe_app.speak_connection import SpeakConnection

    events = queue.Queue()
    mic = MagicMock()
    open_stream = MagicMock(return_value=mic)
    monkeypatch.setattr("transcribe_app.speak_engine_manager.EngineManager.open_input_stream", open_stream)

    manager = create_engine_manager(
        "speak", lambda msg: None, lambda ok: events.put(("ready", ok)),
        lambda committed, partial: events.put(("update", committed, partial)),
        lambda committed: events.put(("finalise", committed)),
        lambda: events.put(("open_mic",)),
        speak=SpeakConnection("127.0.0.1", 8000),
        diarize=True,
        on_session_error=lambda c, m: events.put(("error", c, m)),
    )
    try:
        manager.start("English", "")
        assert _next(events) == ("ready", True)
        manager.start_session()
        assert _next(events) == ("open_mic",)
        manager.open_mic_stream()
        callback = open_stream.call_args.args[0]
        audio = conversation_audio()
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
        for i in range(0, pcm.size, FRAME):
            callback(pcm[i : i + FRAME].reshape(-1, 1), FRAME, None, None)
        manager.stop_session()
        # drain until finalise
        final = None
        updates = []
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            kind, *rest = _next(events)
            if kind == "update":
                updates.append(rest)
            elif kind == "finalise":
                final = rest[0]
                break
            elif kind == "error":
                pytest.fail(f"session error: {rest}")
        assert final is not None, "no finalise event received"
    finally:
        manager.shutdown()

    # the first speaker is labeled live, from the first partial on
    assert any(buffer.startswith("**Speaker 1:**") for _committed, buffer in updates), updates

    labels = [p for p in final.split("**") if p.startswith("Speaker")]
    assert labels == ["Speaker 1:", "Speaker 2:", "Speaker 1:", "Speaker 2:"], final
    assert final.count("heard") == len(TURNS), final  # every turn transcribed: no content loss


def _next(events):
    return events.get(True, 10)
