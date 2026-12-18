"""Connection details and credential handling for the Speak STT client."""

import asyncio
import ipaddress
import io
import json
import logging
import re
import ssl
import sys
import uuid
import wave
from dataclasses import dataclass
from urllib.parse import urlencode

from transcribe_app.config import SAMPLE_RATE
from transcribe_app.i18n import t

_CREDENTIAL_SERVICE = "WhisperLiveKit GUI - Speak STT"
_CREDENTIAL_ACCOUNT = "api-key"
OPEN_TIMEOUT = 5
FINAL_TIMEOUT = 10
END_MESSAGE = '{"type":"end"}'

# websockets logs HTTP headers and frames at DEBUG, which the frozen GUI enables.
_ws_log = logging.getLogger("transcribe_app.speak.websocket")
_ws_log.setLevel(logging.WARNING)


def normalize_host(host: str) -> str:
    """Accept a DNS name or IP address, not a URL, path, or host:port pair."""
    host = host.strip()
    bracketed = host.startswith("[") and host.endswith("]")
    address = host[1:-1] if bracketed else host
    if "%" not in address:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            pass
        else:
            if not bracketed or ip.version == 6:
                return str(ip)
    hostname = host.encode("idna").decode("ascii").lower()
    labels = hostname.removesuffix(".").split(".")
    if len(hostname.removesuffix(".")) > 253 or not all(
        re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels
    ):
        raise ValueError("Invalid Speak host")
    return hostname


@dataclass(frozen=True)
class SpeakConnection:
    host: str = "127.0.0.1"
    port: int = 8000
    tls: bool = False
    has_key: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "host", normalize_host(self.host))
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("Invalid Speak port")

    def uri(self, language: str, diarize: bool = False) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        scheme = "wss" if self.tls else "ws"
        params = {"language": language}
        if diarize:
            params["diarize"] = "true"
        return f"{scheme}://{host}:{self.port}/v1/stt/stream?{urlencode(params)}"


class SpeakError(Exception):
    """A failure with a safe, localised message key (no server-supplied text)."""


def _credential_store():
    # Use native stores explicitly rather than allowing a third-party plaintext fallback.
    if sys.platform == "win32":
        from keyring.backends.Windows import WinVaultKeyring
        return WinVaultKeyring()
    if sys.platform == "darwin":
        from keyring.backends.macOS import Keyring
        return Keyring()
    from keyring.backends.SecretService import Keyring
    return Keyring()


def load_api_key() -> str:
    try:
        key = _credential_store().get_password(_CREDENTIAL_SERVICE, _CREDENTIAL_ACCOUNT)
    except Exception:
        raise SpeakError("speak.error.key_store") from None
    if not key:
        raise SpeakError("speak.error.key_missing")
    return key


def save_api_key(key: str) -> None:
    try:
        store = _credential_store()
        if key:
            store.set_password(_CREDENTIAL_SERVICE, _CREDENTIAL_ACCOUNT, key)
        elif store.get_password(_CREDENTIAL_SERVICE, _CREDENTIAL_ACCOUNT) is not None:
            store.delete_password(_CREDENTIAL_SERVICE, _CREDENTIAL_ACCOUNT)
    except Exception:
        raise SpeakError("speak.error.key_store") from None


def valid_api_key(key: str) -> bool:
    return all(33 <= ord(char) <= 126 for char in key)


def connect_speak(connection: SpeakConnection, language: str, api_key: str, diarize: bool = False):
    from websockets.asyncio.client import connect

    if not valid_api_key(api_key):
        raise SpeakError("speak.error.key_format")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    # Speak has a fixed endpoint. Never forward a bearer token on a redirect.
    class DirectConnection(connect):
        def process_redirect(self, exc):
            return exc

    # A direct connection avoids unexpectedly routing microphone audio through a system proxy.
    return DirectConnection(connection.uri(language, diarize), additional_headers=headers,
                            open_timeout=OPEN_TIMEOUT, close_timeout=1, proxy=None, logger=_ws_log)


def parse_event(message: str | bytes) -> dict:
    if not isinstance(message, str):
        raise SpeakError("speak.error.protocol")
    try:
        event = json.loads(message)
    except ValueError:
        raise SpeakError("speak.error.protocol") from None
    if not isinstance(event, dict):
        raise SpeakError("speak.error.protocol")
    kind = event.get("type")
    if kind == "error":
        if event.get("message") == "session too long":
            raise SpeakError("speak.error.limit")
        if event.get("message") == "session too large":
            raise SpeakError("speak.error.audio_limit")
        raise SpeakError("speak.error.server")
    if kind == "speakers":
        speakers = event.get("speakers")
        if not isinstance(speakers, list) or not all(isinstance(s, str) for s in speakers):
            raise SpeakError("speak.error.protocol")
        return event
    if kind not in ("partial", "final", "done") or (
        kind != "done" and not isinstance(event.get("text"), str)
    ):
        raise SpeakError("speak.error.protocol")
    # Optional diarization fields; absent when the server runs without a model.
    speaker = event.get("speaker")
    if speaker is not None and not isinstance(speaker, str):
        raise SpeakError("speak.error.protocol")
    speaker_new = event.get("speaker_new")
    if speaker_new is not None and not isinstance(speaker_new, bool):
        raise SpeakError("speak.error.protocol")
    return event


def error_message(exc: Exception) -> str:
    if isinstance(exc, SpeakError):
        return t(str(exc))
    try:
        from websockets.exceptions import ConnectionClosed, InvalidStatus
    except ImportError:
        return t("speak.error.dependency")
    if isinstance(exc, InvalidStatus) and exc.response.status_code in (401, 403):
        return t("speak.error.auth")
    if isinstance(exc, ssl.SSLError):
        return t("speak.error.tls")
    if isinstance(exc, TimeoutError):
        return t("speak.error.timeout")
    if isinstance(exc, ConnectionClosed):
        return t("speak.error.disconnected")
    return t("speak.error.connect")


async def test_connection(connection: SpeakConnection, language: str, api_key: str, diarize: bool = False) -> None:
    """Verify auth and the STT protocol without capturing or sending microphone audio."""
    async with connect_speak(connection, language, api_key, diarize) as websocket:
        async with asyncio.timeout(OPEN_TIMEOUT):
            await websocket.send(END_MESSAGE)
            while parse_event(await websocket.recv())["type"] != "done":
                pass


def wav_bytes(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode raw PCM16 mono audio as an in-memory WAV file."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def format_labeled_segments(segments: list) -> str:
    """Render diarized batch segments as bold-labeled transcript text.

    Consecutive segments of the same speaker are merged into one labeled block;
    a speaker change starts a new line.
    """
    out = ""
    last_speaker: str | None = None
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        text = seg.get("text")
        speaker = seg.get("speaker")
        if not (isinstance(text, str) and text.strip()):
            continue
        text = text.strip()
        if isinstance(speaker, str) and speaker:
            if speaker == last_speaker and out:
                out += " " + text
            else:
                if out:
                    out += "\n"
                out += f"**{speaker}:** {text}"
            last_speaker = speaker
        else:
            if out:
                out += " "
            out += text
            last_speaker = None
    return out


def post_stt_wav(connection: SpeakConnection, language: str, api_key: str, wav: bytes, timeout: float = 120.0, diarize: bool = False) -> str:
    """Non-streaming fallback: POST a WAV recording to Speak's /v1/stt, return the transcript.

    Uses only the stdlib so the GUI keeps its dependency footprint; runs on the
    caller's thread, so call it from a worker thread, never the UI thread.
    With diarize=True the labeled segments are preferred when the server
    provides them; older servers without diarization just return plain text.
    """
    import urllib.error
    import urllib.request

    scheme = "https" if connection.tls else "http"
    host = f"[{connection.host}]" if ":" in connection.host else connection.host
    query = urlencode({"language": language, **({"diarize": "true"} if diarize else {})})
    url = f"{scheme}://{host}:{connection.port}/v1/stt?{query}"
    boundary = "Boundary" + uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="recording.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + wav + f"\r\n--{boundary}--\r\n".encode()
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise SpeakError("speak.error.auth") from None
        if exc.code == 503:
            raise SpeakError("speak.error.loading") from None
        raise SpeakError("speak.error.upload") from None
    except (urllib.error.URLError, OSError, TimeoutError):
        raise SpeakError("speak.error.connect") from None
    if diarize and isinstance(payload.get("segments"), list):
        labeled = format_labeled_segments(payload["segments"])
        if labeled:
            return labeled
    return str(payload.get("text", ""))
