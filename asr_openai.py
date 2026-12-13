"""Direct OpenAI-format /v1/audio/transcriptions ASR client."""

from __future__ import annotations

import logging
import threading
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
    UnprocessableEntityError,
)

from asr_audio_utils import (
    audio_rms,
    encode_wav_pcm16,
    normalize_iso_language,
    strip_nemotron_lang_tag,
)
from asr_client import ASRWorkerError, ASRWorkerExited, ASRWorkerTimeout
from translator import LANGUAGE_DISPLAY, make_openai_client

log = logging.getLogger("LiveTranslate.ASR.OpenAI")

LANGUAGE_NAMES = {**LANGUAGE_DISPLAY, "auto": "auto"}

OPENAI_ASR_PRESETS: list[dict] = [
    {
        "id": "openai",
        "label": "OpenAI",
        "api_base": "https://api.openai.com/v1",
        "model": "gpt-4o-mini-transcribe",
        "requires_key": True,
        "notes": "Also supports gpt-4o-transcribe, whisper-1",
    },
    {
        "id": "groq",
        "label": "Groq",
        "api_base": "https://api.groq.com/openai/v1",
        "model": "whisper-large-v3-turbo",
        "requires_key": True,
        "notes": "216x realtime; also supports whisper-large-v3",
    },
    {
        "id": "siliconflow",
        "label": "SiliconFlow",
        "api_base": "https://api.siliconflow.cn/v1",
        "model": "FunAudioLLM/SenseVoiceSmall",
        "requires_key": True,
        "notes": "Fast multilingual CJK/EN ASR",
    },
    {
        "id": "nemo-speech",
        "label": "Local NeMo-Speech.cpp",
        "api_base": "http://127.0.0.1:8080/v1",
        "model": "nvidia/nemotron-3.5-asr-streaming-0.6b",
        "requires_key": False,
        "notes": "Local NeMo-Speech.cpp OpenAI-compatible server",
    },
    {
        "id": "local-whisper",
        "label": "Local Whisper",
        "api_base": "http://127.0.0.1:8000/v1",
        "model": "whisper-1",
        "requires_key": False,
        "notes": "Local whisper.cpp / speaches / faster-whisper-server",
    },
    {
        "id": "custom",
        "label": "Custom",
        "api_base": "",
        "model": "",
        "requires_key": False,
        "notes": "Custom OpenAI-compatible /v1/audio/transcriptions endpoint",
    },
]

_NO_SPEECH_HALLUCINATION_THRESHOLD = 0.85


def _is_valid_http_url(url: str) -> bool:
    if not url or not isinstance(url, str):
        return False
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def normalize_openai_api_base(api_base: str) -> str:
    """Normalize an OpenAI-compatible base URL.

    Strips trailing slashes and pasted `/audio/transcriptions` suffixes, and
    appends `/v1` when the URL has an empty path (e.g. `http://127.0.0.1:8080`).
    """
    raw = (api_base or "").strip().rstrip("/")
    if not raw:
        return ""
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return raw
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return raw
    path = parsed.path or ""
    if path.lower().endswith("/audio/transcriptions"):
        path = path[: -len("/audio/transcriptions")].rstrip("/")
    if not path or path == "/":
        path = "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip("/")


def _health_probe_bases(api_base: str) -> list[str]:
    """Derive candidate base URLs for /ready and /health fallback probes."""
    base = normalize_openai_api_base(api_base)
    if not base:
        return []
    try:
        parsed = urlsplit(base)
    except ValueError:
        return []
    origin = f"{parsed.scheme}://{parsed.netloc}"
    path = (parsed.path or "").rstrip("/")
    candidates: list[str] = []
    if path.lower().endswith("/v1"):
        parent = base[:-3].rstrip("/")
        if parent:
            candidates.append(parent)
        if path.lower() == "/v1" and origin not in candidates:
            candidates.append(origin)
    if base not in candidates:
        candidates.append(base)
    return [c for c in candidates if c]


def _make_probe_httpx_client(proxy: str = "none", timeout: float = 8.0) -> httpx.Client:
    http_timeout = httpx.Timeout(timeout, connect=min(float(timeout), 5.0))
    if proxy == "system":
        return httpx.Client(timeout=http_timeout)
    if proxy in ("none", "", None):
        return httpx.Client(timeout=http_timeout, trust_env=False)
    return httpx.Client(timeout=http_timeout, proxy=proxy)


def _get_field(obj, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_model_ids(models_resp) -> list[str]:
    data = _get_field(models_resp, "data", None)
    if data is None and isinstance(models_resp, (list, tuple)):
        data = models_resp
    if data is None:
        try:
            data = list(models_resp)
        except TypeError:
            return []
    ids: list[str] = []
    for item in data:
        model_id = _get_field(item, "id", None)
        if isinstance(model_id, str) and model_id:
            ids.append(model_id)
    return ids


def _segments_all_no_speech(segments) -> bool:
    if not segments:
        return False
    probs: list[float] = []
    for seg in segments:
        prob = _get_field(seg, "no_speech_prob", None)
        if not isinstance(prob, (int, float)):
            return False
        probs.append(float(prob))
    return bool(probs) and all(p > _NO_SPEECH_HALLUCINATION_THRESHOLD for p in probs)


def test_openai_asr_connection(
    api_base: str,
    api_key: str = "",
    model: str = "",
    proxy: str = "none",
    timeout: float = 8.0,
) -> tuple[bool, str, list[str]]:
    """Probe an OpenAI-format ASR endpoint via /models with /ready & /health fallback."""
    if not _is_valid_http_url(api_base):
        return (
            False,
            "Invalid API base URL (must start with http:// or https://)",
            [],
        )

    normalized_base = normalize_openai_api_base(api_base)
    client = None
    list_error: Exception | None = None
    allow_health_fallback = False
    try:
        client = make_openai_client(
            normalized_base,
            api_key,
            proxy=proxy,
            timeout=timeout,
        )
        models_resp = client.models.list()
        model_ids = _extract_model_ids(models_resp)
        if model and model in model_ids:
            msg = f"Connected ({len(model_ids)} models, '{model}' available)"
        elif model_ids:
            msg = f"Connected ({len(model_ids)} models)"
        else:
            msg = "Connected"
        return (True, msg, model_ids)
    except (AuthenticationError, PermissionDeniedError) as exc:
        return (False, f"Authentication failed: {exc}", [])
    except APIStatusError as exc:
        list_error = exc
        allow_health_fallback = getattr(exc, "status_code", None) in (404, 405, 501)
    except Exception as exc:
        list_error = exc
        status_code = getattr(exc, "status_code", None)
        allow_health_fallback = status_code in (404, 405, 501)
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    if not allow_health_fallback:
        return (False, str(list_error or "Connection failed"), [])

    # Fallback only when /models is not implemented (404/405/501), e.g. local whisper.cpp / NeMo-Speech
    probe_client = None
    headers = {"Authorization": f"Bearer {api_key}"} if (api_key or "").strip() else None
    try:
        probe_client = _make_probe_httpx_client(proxy=proxy, timeout=timeout)
        for base in _health_probe_bases(normalized_base):
            for path in ("/ready", "/health"):
                probe_url = f"{base}{path}"
                try:
                    resp = (
                        probe_client.get(probe_url, headers=headers)
                        if headers
                        else probe_client.get(probe_url)
                    )
                    if 200 <= resp.status_code < 300:
                        return (True, f"Connected via {path}", [])
                except Exception:
                    continue
    except Exception as exc:
        if list_error is None:
            list_error = exc
    finally:
        if probe_client is not None:
            try:
                probe_client.close()
            except Exception:
                pass

    return (False, str(list_error or "Connection failed"), [])


class OpenAIASREngine:
    """In-process ASR client for OpenAI-compatible /v1/audio/transcriptions APIs."""

    def __init__(
        self,
        api_base: str,
        api_key: str = "",
        model: str = "whisper-large-v3-turbo",
        language: str = "auto",
        proxy: str = "none",
        prompt: str = "",
        timeout: float = 15.0,
        min_rms: float = 0.002,
    ):
        self.api_base = normalize_openai_api_base(api_base)
        self.api_key = api_key or ""
        self.model = (model or "whisper-large-v3-turbo").strip()
        self.language = str(language).strip() if language else "auto"
        self.proxy = proxy or "none"
        self.prompt = prompt or ""
        self.timeout = float(timeout)
        self.min_rms = float(min_rms)

        self._lock = threading.RLock()
        self._client = None
        self._status = "idle"
        self._supports_verbose_json = True

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._status == "ready" and self._client is not None

    @property
    def pid(self) -> int | None:
        return None

    @property
    def worker_pid(self) -> int | None:
        return None

    def start(self):
        with self._lock:
            if not _is_valid_http_url(self.api_base):
                self._status = "error"
                raise ValueError(
                    f"Invalid OpenAI ASR API base URL: {self.api_base!r} "
                    "(must start with http:// or https://)"
                )
            old_client = self._client
            self._client = make_openai_client(
                self.api_base,
                self.api_key,
                proxy=self.proxy,
                timeout=self.timeout,
            )
            self._supports_verbose_json = True
            self._status = "ready"
        if old_client is not None:
            try:
                old_client.close()
            except Exception:
                pass
        log.info(f"OpenAI ASR ready: {self.api_base} (model={self.model})")

    def set_language(self, language: str):
        with self._lock:
            old = self.language
            self.language = str(language).strip() if language else "auto"
        log.info(f"OpenAI ASR language: {old} -> {self.language}")

    def set_input_padding(self, pad_seconds):
        pass

    def to_device(self, device: str):
        log.info(f"OpenAI ASR ignores device change (remote API): {device}")
        return True

    def shutdown(self, timeout: float = 5.0):
        with self._lock:
            client = self._client
            self._client = None
            self._status = "stopped"
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        log.info("OpenAI ASR client closed")

    def terminate(self, timeout: float | None = None):
        self.shutdown()

    def unload(self):
        self.shutdown()

    def close(self):
        self.shutdown()

    def _compute_rms(self, arr: np.ndarray) -> float:
        if np.issubdtype(arr.dtype, np.integer):
            if arr.dtype == np.uint8:
                norm = (arr.astype(np.float32) - 128.0) / 128.0
            else:
                scale = float(max(abs(np.iinfo(arr.dtype).min), np.iinfo(arr.dtype).max))
                norm = arr.astype(np.float32) / scale
            return audio_rms(norm)
        return audio_rms(arr)

    def _create_transcription(self, client, base_kwargs: dict, use_verbose: bool):
        fmt = "verbose_json" if use_verbose else "json"
        try:
            return client.audio.transcriptions.create(
                **base_kwargs,
                response_format=fmt,
            )
        except (BadRequestError, UnprocessableEntityError):
            if not use_verbose:
                raise
            resp = client.audio.transcriptions.create(
                **base_kwargs,
                response_format="json",
            )
            with self._lock:
                self._supports_verbose_json = False
            log.info(
                f"OpenAI ASR endpoint rejected response_format='verbose_json' "
                f"for model={self.model!r}; downgraded to 'json'"
            )
            return resp

    def transcribe(
        self,
        audio: np.ndarray,
        language: str | None = None,
        word_timestamps: bool = False,
        **kwargs,
    ) -> dict | None:
        """Encode audio as WAV PCM16 and transcribe via /v1/audio/transcriptions."""
        with self._lock:
            status = self._status
            client = self._client
            default_lang = self.language
            use_verbose = self._supports_verbose_json

        if status in ("idle", "stopped") or client is None:
            raise ASRWorkerExited(f"OpenAI ASR engine is not ready: {status}")

        arr = np.asarray(audio)
        if arr.size == 0:
            return None
        if self.min_rms > 0 and self._compute_rms(arr) < self.min_rms:
            return None

        wav_bytes = encode_wav_pcm16(arr, sample_rate=16000)

        effective_lang = language if language is not None else default_lang
        norm_req_lang = normalize_iso_language(effective_lang)

        req_kwargs: dict = {
            "model": self.model,
            "file": ("audio.wav", wav_bytes, "audio/wav"),
        }
        if norm_req_lang != "auto":
            req_kwargs["language"] = norm_req_lang
        if self.prompt:
            req_kwargs["prompt"] = self.prompt

        try:
            resp = self._create_transcription(client, req_kwargs, use_verbose)
        except (APITimeoutError, httpx.TimeoutException, TimeoutError) as exc:
            log.error(f"OpenAI ASR request timed out: {exc}")
            raise ASRWorkerTimeout(f"OpenAI ASR request timed out: {exc}") from exc
        except (AuthenticationError, PermissionDeniedError) as exc:
            with self._lock:
                if self._status != "stopped":
                    self._status = "error"
            log.error(f"OpenAI ASR authentication failed: {exc}")
            raise ASRWorkerError(
                {
                    "message": f"OpenAI ASR authentication failed: {exc}",
                    "recoverable": False,
                }
            ) from exc
        except APIStatusError as exc:
            status_code = getattr(exc, "status_code", "unknown")
            recoverable = status_code not in (401, 403)
            if not recoverable:
                with self._lock:
                    if self._status != "stopped":
                        self._status = "error"
            log.error(f"OpenAI ASR HTTP error ({status_code}): {exc}")
            raise ASRWorkerError(
                {
                    "message": f"OpenAI ASR HTTP {status_code}: {exc}",
                    "recoverable": recoverable,
                }
            ) from exc
        except (APIConnectionError, APIError, httpx.HTTPError, RuntimeError, ValueError) as exc:
            log.error(f"OpenAI ASR request failed: {exc}")
            raise ASRWorkerError(
                {
                    "message": f"OpenAI ASR request failed: {exc}",
                    "recoverable": True,
                }
            ) from exc

        with self._lock:
            if self._status == "error":
                self._status = "ready"

        if isinstance(resp, str):
            raw_text = resp.strip()
            resp_lang = None
            segments = None
        else:
            raw_text = (_get_field(resp, "text", "") or "").strip()
            resp_lang = _get_field(resp, "language", None)
            segments = _get_field(resp, "segments", None)

        if _segments_all_no_speech(segments):
            log.debug("OpenAI ASR suppressed likely silence hallucination (no_speech_prob > 0.85)")
            return None

        clean_text, tag_lang = strip_nemotron_lang_tag(raw_text)
        if not clean_text:
            return None

        if tag_lang:
            detected_lang = tag_lang
        elif resp_lang:
            detected_lang = normalize_iso_language(resp_lang)
        elif norm_req_lang != "auto":
            detected_lang = norm_req_lang
        else:
            detected_lang = "auto"

        return {
            "text": clean_text,
            "language": detected_lang,
            "language_name": LANGUAGE_NAMES.get(detected_lang, detected_lang),
        }
