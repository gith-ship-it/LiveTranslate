import logging
import struct

import httpx
import numpy as np

from asr_client import ASRWorkerError, ASRWorkerExited, ASRWorkerTimeout

log = logging.getLogger("LiveTranslate.ASR.Remote")


class RemoteASREngine:
    """Speech-to-text via remote faster-whisper server.

    Sends raw PCM audio to the server, receives transcription back.
    Implements the same interface as ASREngine for drop-in replacement.
    """

    def __init__(self, server_url="http://127.0.0.1:8765", timeout=30.0):
        self._url = server_url.rstrip("/") + "/transcribe"
        self._health_url = server_url.rstrip("/") + "/health"
        self._status = "starting"
        # trust_env=False bypasses the system / HTTP(S)_PROXY: the URL points
        # straight at a LAN/localhost server, and routing localhost through a proxy
        # returns a non-JSON error page instead of connecting. Bound the connect
        # phase so an unreachable host fails fast rather than blocking the load dialog.
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=5.0), trust_env=False
        )
        self.language = None

        # Verify the server is reachable and speaks our protocol.
        try:
            r = self._client.get(self._health_url)
            r.raise_for_status()
            info = r.json()
        except Exception as e:
            self._status = "failed"
            try:
                self._client.close()
            except Exception:
                pass
            raise ConnectionError(
                f"Cannot reach remote ASR server at {server_url}: {e}. "
                f"Make sure asr_server.py is running and the URL is correct."
            ) from e
        self._status = "ready"
        log.info(f"Connected to remote ASR server: {info}")

    # --- ASRClient-compatible shim ----------------------------------------
    # The pipeline drives the active ASR backend through the ASRClient interface
    # (a worker-process proxy). RemoteASREngine runs in-process, so it presents the
    # same surface to slot into _switch_asr_engine / _run_asr / _mem_snapshot etc.

    @property
    def status(self) -> str:
        return self._status

    @property
    def pid(self) -> int | None:
        # No worker process; a None pid makes the memory monitor and worker-recycle
        # logic skip this engine.
        return None

    @property
    def worker_pid(self) -> int | None:
        return None

    def shutdown(self, timeout: float | None = None):
        self.unload()

    def terminate(self, timeout: float | None = None):
        self.unload()

    def set_input_padding(self, pad_seconds):
        pass

    def set_language(self, language: str):
        old = self.language
        self.language = language if language != "auto" else None
        log.info(f"Remote ASR language: {old} -> {self.language}")

    def to_device(self, device: str):
        # Remote server handles device management
        log.info(f"Remote ASR ignores device change (server-side): {device}")
        return True

    def unload(self):
        if self._status == "stopped":
            return
        self._status = "stopped"
        try:
            self._client.close()
        except Exception:
            pass
        log.info("Remote ASR connection closed")

    def transcribe(
        self, audio: np.ndarray, word_timestamps: bool = False, **kwargs
    ) -> dict | None:
        """Send audio to remote server and return transcription."""
        if self._status != "ready":
            raise ASRWorkerExited(f"Remote ASR engine is not ready: {self._status}")

        audio = np.ascontiguousarray(audio, dtype=np.float32)

        # Build request: [lang_len: uint32][language: bytes][audio: float32 bytes]
        lang_str = (self.language or "").encode("utf-8")
        header = struct.pack("<I", len(lang_str)) + lang_str
        payload = header + audio.tobytes()

        try:
            r = self._client.post(self._url, content=payload)
            r.raise_for_status()
            data = r.json()
        except httpx.TimeoutException as e:
            log.error(f"Remote ASR request timed out: {e}")
            raise ASRWorkerTimeout(f"Remote ASR request timed out: {e}") from e
        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code if e.response is not None else "unknown"
            log.error(f"Remote ASR HTTP error ({status_code}): {e}")
            raise ASRWorkerError(
                {"message": f"Remote ASR HTTP {status_code}: {e}", "recoverable": True}
            ) from e
        except (httpx.HTTPError, RuntimeError, ValueError) as e:
            log.error(f"Remote ASR request failed: {e}")
            raise ASRWorkerError(
                {"message": f"Remote ASR request failed: {e}", "recoverable": True}
            ) from e

        if not isinstance(data, dict):
            log.error(f"Remote ASR returned invalid payload type: {type(data).__name__}")
            raise ASRWorkerError(
                {
                    "message": f"Remote ASR returned invalid payload: {type(data).__name__}",
                    "recoverable": True,
                }
            )

        text = data.get("text")
        if not text:
            return None

        elapsed = data.get("elapsed", 0)
        log.debug(f"Remote ASR: {elapsed:.2f}s -> {text[:60]}")

        detected_lang = data.get("language", "unknown")
        return {
            "text": text,
            "language": detected_lang,
            "language_name": detected_lang,
        }
