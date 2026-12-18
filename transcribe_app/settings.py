"""User-editable settings: typed dataclass + JSON persistence."""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from transcribe_app.config import (
    APP_DATA_DIR,
    DEFAULT_LANGUAGE,
    DEFAULT_PROMPTS,
    GPU,
    LANGUAGE_OPTS,
)
from transcribe_app.i18n import UI_LANGUAGES
from transcribe_app.speak_connection import SpeakConnection, normalize_host

_log = logging.getLogger(__name__)

_SETTINGS_FILE = APP_DATA_DIR / "settings.json"


@dataclass(frozen=True)
class Settings:
    language:       str            = DEFAULT_LANGUAGE
    prompts:        dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PROMPTS))
    input_device:   int | None     = None   # sounddevice device index; None = system default
    model_speed:    str            = "fast"    # "fast" or "normal"
    mic_gain:       float          = 1.0       # linear amplitude multiplier applied before transcription
    ui_language:    str            = "en"      # interface language code; see i18n.UI_LANGUAGES
    compute_device:     str            = "cuda" if GPU else "cpu"  # "cuda" or "cpu"
    asr_postprocess:    bool           = False  # re-transcribe recording after session ends
    cleanup_recordings: bool           = False  # delete old session/VAD recordings asynchronously after each recording
    engine_type:        str            = "whisperlive"
    speak:              SpeakConnection = field(default_factory=SpeakConnection)
    speak_diarize:      bool           = False  # conference mode: label speakers (Speak server, opt-in)
    vad_silence_gap:    float          = 0.8    # seconds of silence before a new VAD segment is flushed (faster_whisper only)
    vad_aggressiveness: int            = 2      # webrtcvad aggressiveness 0–3 (faster_whisper only)
    log_level:          str            = "debug"  # "debug", "info", "warning", "error"


def _fill_prompts(raw: object) -> dict[str, str]:
    """Return a prompts dict guaranteed to have a key for every language in LANGUAGE_OPTS.

    A missing key is filled with the DEFAULT_PROMPTS value.  A non-dict value
    (e.g. ``null`` from hand-edited JSON) is treated as empty.
    """
    base = raw if isinstance(raw, dict) else {}
    return {k: str(base.get(k, DEFAULT_PROMPTS[k])) for k in LANGUAGE_OPTS}


def load(path: Path = _SETTINGS_FILE) -> Settings:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Settings()  # expected on first run
    except Exception:
        _log.warning("Could not load settings from %s — using defaults", path, exc_info=True)
        return Settings()

    lang = data.get("language", DEFAULT_LANGUAGE)
    if lang not in LANGUAGE_OPTS:
        lang = DEFAULT_LANGUAGE

    raw_device = data.get("input_device")
    input_device = int(raw_device) if isinstance(raw_device, (int, float)) else None

    raw_speed = data.get("model_speed", "normal")
    model_speed = raw_speed if raw_speed in ("fast", "normal", "best") else "normal"

    raw_gain = data.get("mic_gain", 1.0)
    mic_gain = float(raw_gain) if isinstance(raw_gain, (int, float)) and 0.1 <= raw_gain <= 5.0 else 1.0

    raw_ui_lang = data.get("ui_language", "en")
    ui_language = raw_ui_lang if raw_ui_lang in UI_LANGUAGES else "en"

    raw_compute = data.get("compute_device", "cuda" if GPU else "cpu")
    # "cuda" is only valid when GPU hardware is actually present
    compute_device = raw_compute if raw_compute in ("cuda", "cpu") and (raw_compute != "cuda" or GPU) else ("cuda" if GPU else "cpu")

    from transcribe_app.engine_protocol import ENGINE_TYPES  # noqa: PLC0415
    raw_engine = data.get("engine_type", "whisperlive")
    engine_type = raw_engine if raw_engine in ENGINE_TYPES else "whisperlive"

    raw_silence = data.get("vad_silence_gap", 0.8)
    vad_silence_gap = float(raw_silence) if isinstance(raw_silence, (int, float)) and 0.1 <= raw_silence <= 10.0 else 0.8

    raw_vad_agg = data.get("vad_aggressiveness", 2)
    vad_aggressiveness = int(raw_vad_agg) if isinstance(raw_vad_agg, int) and 0 <= raw_vad_agg <= 3 else 2

    raw_log_level = data.get("log_level", "debug")
    log_level = raw_log_level if raw_log_level in ("debug", "info", "warning", "error") else "debug"

    raw_speak = data.get("speak")
    speak = raw_speak if isinstance(raw_speak, dict) else {}
    defaults = SpeakConnection()
    raw_host = speak.get("host", defaults.host)
    try:
        host = normalize_host(raw_host) if isinstance(raw_host, str) else defaults.host
    except ValueError:
        host = defaults.host
    port = speak.get("port", defaults.port)
    if type(port) is not int or not 1 <= port <= 65535:
        port = defaults.port

    return Settings(
        language=lang,
        prompts=_fill_prompts(data.get("prompts")),
        input_device=input_device,
        model_speed=model_speed,
        mic_gain=mic_gain,
        ui_language=ui_language,
        compute_device=compute_device,
        asr_postprocess=bool(data.get("asr_postprocess", False)),
        cleanup_recordings=bool(data.get("cleanup_recordings", False)),
        engine_type=engine_type,
        speak=SpeakConnection(host, port, speak.get("tls") is True, speak.get("has_key") is True),
        speak_diarize=bool(data.get("speak_diarize", False)),
        vad_silence_gap=vad_silence_gap,
        vad_aggressiveness=vad_aggressiveness,
        log_level=log_level,
    )


def save(s: Settings, path: Path = _SETTINGS_FILE) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "language":           s.language,
                    "prompts":            s.prompts,
                    "input_device":       s.input_device,
                    "model_speed":        s.model_speed,
                    "mic_gain":           s.mic_gain,
                    "ui_language":        s.ui_language,
                    "compute_device":     s.compute_device,
                    "asr_postprocess":    s.asr_postprocess,
                    "cleanup_recordings": s.cleanup_recordings,
                    "engine_type":        s.engine_type,
                    "speak": {
                        "host": s.speak.host,
                        "port": s.speak.port,
                        "tls": s.speak.tls,
                        "has_key": s.speak.has_key,
                    },
                    "speak_diarize":      s.speak_diarize,
                    "vad_silence_gap":    s.vad_silence_gap,
                    "vad_aggressiveness": s.vad_aggressiveness,
                    "log_level":          s.log_level,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        _log.error("Failed to save settings to %s", path, exc_info=True)
