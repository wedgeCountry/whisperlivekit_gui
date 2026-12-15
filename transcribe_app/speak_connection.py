"""Connection details and credential handling for the Speak STT client."""

import asyncio
import ipaddress
import json
import logging
import re
import ssl
import sys
from dataclasses import dataclass
from urllib.parse import urlencode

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

    def uri(self, language: str) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        scheme = "wss" if self.tls else "ws"
        return f"{scheme}://{host}:{self.port}/v1/stt/stream?{urlencode({'language': language})}"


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


def connect_speak(connection: SpeakConnection, language: str, api_key: str):
    from websockets.asyncio.client import connect

    if not valid_api_key(api_key):
        raise SpeakError("speak.error.key_format")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    # Speak has a fixed endpoint. Never forward a bearer token on a redirect.
    class DirectConnection(connect):
        def process_redirect(self, exc):
            return exc

    # A direct connection avoids unexpectedly routing microphone audio through a system proxy.
    return DirectConnection(connection.uri(language), additional_headers=headers,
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
    if kind not in ("partial", "final", "done") or (
        kind != "done" and not isinstance(event.get("text"), str)
    ):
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


async def test_connection(connection: SpeakConnection, language: str, api_key: str) -> None:
    """Verify auth and the STT protocol without capturing or sending microphone audio."""
    async with connect_speak(connection, language, api_key) as websocket:
        async with asyncio.timeout(OPEN_TIMEOUT):
            await websocket.send(END_MESSAGE)
            while parse_event(await websocket.recv())["type"] != "done":
                pass
