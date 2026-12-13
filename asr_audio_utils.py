"""Pure numpy + stdlib audio encoding and Nemotron/Qwen3-ASR language/tag helpers."""

from __future__ import annotations

import io
import re
import wave

import numpy as np

NEMOTRON_LOCALE_MAP: dict[str, str] = {
    "en": "en-US",
    "ja": "ja-JP",
    "zh": "zh-CN",
    "ko": "ko-KR",
    "es": "es-US",
    "fr": "fr-FR",
    "de": "de-DE",
    "it": "it-IT",
    "pt": "pt-BR",
    "ru": "ru-RU",
    "nl": "nl-NL",
    "tr": "tr-TR",
    "ar": "ar-AR",
    "hi": "hi-IN",
    "vi": "vi-VN",
    "uk": "uk-UA",
    "pl": "pl-PL",
    "sv": "sv-SE",
    "cs": "cs-CZ",
    "da": "da-DK",
    "fi": "fi-FI",
    "hu": "hu-HU",
    "ro": "ro-RO",
}

_ZH_ALIASES = frozenset(
    {
        "zh",
        "zh-cn",
        "zh-tw",
        "zh-hk",
        "zh-sg",
        "zh-hans",
        "zh-hant",
        "zh-hans-cn",
        "zh-hant-tw",
        "zh-hant-hk",
        "cmn",
    }
)

_LANGUAGE_NAME_TO_ISO: dict[str, str] = {
    "english": "en",
    "japanese": "ja",
    "chinese": "zh",
    "mandarin": "zh",
    "cantonese": "yue",
    "korean": "ko",
    "french": "fr",
    "german": "de",
    "spanish": "es",
    "russian": "ru",
    "portuguese": "pt",
    "italian": "it",
    "dutch": "nl",
    "polish": "pl",
    "turkish": "tr",
    "arabic": "ar",
    "thai": "th",
    "vietnamese": "vi",
    "indonesian": "id",
    "malay": "ms",
    "hindi": "hi",
    "ukrainian": "uk",
    "czech": "cs",
    "romanian": "ro",
    "greek": "el",
    "hungarian": "hu",
    "swedish": "sv",
    "danish": "da",
    "finnish": "fi",
    "norwegian": "no",
    "hebrew": "he",
    "filipino": "fil",
    "tagalog": "tl",
    "persian": "fa",
    "farsi": "fa",
    "macedonian": "mk",
}

QWEN3_LANGUAGE_MAP: dict[str, str] = {
    "zh": "Chinese",
    "zh-tw": "Chinese",
    "zh-cn": "Chinese",
    "zh-hant": "Chinese",
    "zh-hans": "Chinese",
    "yue": "Cantonese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "ru": "Russian",
    "pt": "Portuguese",
    "it": "Italian",
    "nl": "Dutch",
    "pl": "Polish",
    "tr": "Turkish",
    "ar": "Arabic",
    "th": "Thai",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "ms": "Malay",
    "hi": "Hindi",
    "cs": "Czech",
    "ro": "Romanian",
    "el": "Greek",
    "hu": "Hungarian",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "fil": "Filipino",
    "tl": "Filipino",
    "fa": "Persian",
    "mk": "Macedonian",
}

_QWEN3_CANONICAL_NAMES: dict[str, str] = {
    name.lower(): name for name in QWEN3_LANGUAGE_MAP.values()
}
_UNKNOWN_LANG_MARKERS = frozenset(
    {"", "none", "unknown", "auto", "null", "n/a", "other"}
)
_KNOWN_ISO_CODES = frozenset(
    set(_LANGUAGE_NAME_TO_ISO.values())
    | set(NEMOTRON_LOCALE_MAP.keys())
    | {k.split("-", 1)[0] for k in QWEN3_LANGUAGE_MAP}
)

_REGIONAL_TAG_RE = re.compile(r"^([a-zA-Z]{2,3})-([a-zA-Z]{2}|\d{3})$")
_NEMOTRON_LANG_TAG_RE = re.compile(r"<([a-zA-Z]{2,3})[-_]([a-zA-Z]{2}|\d{3})>")
_QWEN3_ASR_SPLIT_RE = re.compile(r"<asr_text>|<\|asr_text\|>", re.IGNORECASE)
_QWEN3_ASR_TAG_RE = re.compile(r"</?asr_text>|<\|asr_text\|>", re.IGNORECASE)
_QWEN3_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]*\|>")
_QWEN3_HEADER_LANG_RE = re.compile(
    r"(?:^|[\s\n])language\s+([A-Za-z][A-Za-z0-9_-]*)",
    re.IGNORECASE,
)
_QWEN3_LEADING_LANG_RE = re.compile(
    r"^\s*language\s+([A-Za-z][A-Za-z0-9_-]*)(?:[\s:,\-\u3000]+|$)",
    re.IGNORECASE,
)


def _downmix_to_mono(arr: np.ndarray) -> np.ndarray:
    """Downmix a 2D+ numpy array to 1D mono float64."""
    if arr.ndim <= 1:
        return arr.reshape(-1)
    if arr.ndim == 2:
        # Handle both (samples, channels) and channel-first (channels, samples).
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            return arr.mean(axis=0)
        return arr.mean(axis=1)
    return arr.reshape(arr.shape[0], -1).mean(axis=1)


def encode_wav_pcm16(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode a float or integer numpy audio array to mono 16-bit PCM WAV bytes."""
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")

    arr = np.asarray(audio)
    if arr.size == 0:
        pcm = np.empty(0, dtype="<i2")
    elif arr.dtype == np.int16:
        if arr.ndim <= 1:
            pcm = np.ascontiguousarray(arr.reshape(-1), dtype="<i2")
        else:
            mono = _downmix_to_mono(arr.astype(np.float64))
            pcm = np.rint(np.clip(mono, -32768.0, 32767.0)).astype("<i2")
    elif np.issubdtype(arr.dtype, np.integer):
        if arr.dtype == np.uint8:
            normalized = (arr.astype(np.float64) - 128.0) / 128.0
        elif np.issubdtype(arr.dtype, np.unsignedinteger):
            max_val = float(np.iinfo(arr.dtype).max)
            half = max_val / 2.0
            normalized = (arr.astype(np.float64) - half) / half
        else:
            scale = float(abs(np.iinfo(arr.dtype).min))
            normalized = arr.astype(np.float64) / scale
        mono = _downmix_to_mono(normalized)
        pcm = np.rint(np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
    else:
        floats = np.nan_to_num(
            arr.astype(np.float64, copy=False),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )
        mono = _downmix_to_mono(floats)
        pcm = np.rint(np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def audio_rms(audio: np.ndarray) -> float:
    """Return float RMS amplitude of an audio array (0.0 for empty input)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.sqrt(np.mean(np.square(arr))))


def normalize_iso_language(lang: str | None) -> str:
    """Normalize a language name or BCP-47 tag into a base ISO-639 code (or 'auto')."""
    if lang is None:
        return "auto"
    raw = str(lang).strip().replace("_", "-")
    if not raw:
        return "auto"
    low = raw.lower()
    if low == "auto":
        return "auto"
    if low in _ZH_ALIASES:
        return "zh"
    if low in _LANGUAGE_NAME_TO_ISO:
        return _LANGUAGE_NAME_TO_ISO[low]
    if "-" in low:
        primary = low.split("-", 1)[0]
        if primary in _ZH_ALIASES:
            return "zh"
        return _LANGUAGE_NAME_TO_ISO.get(primary, primary)
    return low


def iso_to_nemotron_locale(lang: str | None) -> str:
    """Map an ISO-639-1 code or regional tag to a Nemotron 3.5 locale or 'auto'."""
    if lang is None:
        return "auto"
    raw = str(lang).strip().replace("_", "-")
    if not raw:
        return "auto"
    low = raw.lower()
    if low == "auto":
        return "auto"
    if low in _ZH_ALIASES:
        return "zh-CN"
    match = _REGIONAL_TAG_RE.match(raw)
    if match:
        return f"{match.group(1).lower()}-{match.group(2).upper()}"
    return NEMOTRON_LOCALE_MAP.get(low, "auto")


def strip_nemotron_lang_tag(text: str) -> tuple[str, str]:
    """Extract and strip Nemotron 3.5 <xx-XX> language-ID tags from transcript text."""
    if not text:
        return ("", "")
    match = _NEMOTRON_LANG_TAG_RE.search(text)
    iso_code = match.group(1).lower() if match else ""
    cleaned = _NEMOTRON_LANG_TAG_RE.sub("", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return (cleaned, iso_code)


def iso_to_qwen3_language(lang: str | None) -> str | None:
    """Map an ISO-639 code, BCP-47 tag, or English name to a Qwen3-ASR canonical language name."""
    if lang is None:
        return None
    raw = str(lang).strip().replace("_", "-")
    if not raw:
        return None
    low = raw.lower()
    if low == "auto":
        return None
    if low in QWEN3_LANGUAGE_MAP:
        return QWEN3_LANGUAGE_MAP[low]
    if low in _QWEN3_CANONICAL_NAMES:
        return _QWEN3_CANONICAL_NAMES[low]
    if low in _ZH_ALIASES:
        return "Chinese"
    norm = normalize_iso_language(raw)
    if norm and norm != "auto" and norm in QWEN3_LANGUAGE_MAP:
        return QWEN3_LANGUAGE_MAP[norm]
    return None


def _qwen3_token_to_iso(token: str) -> str:
    """Normalize a Qwen3-ASR language token to a known ISO-639 code or ''."""
    low = (token or "").strip().lower()
    if low in _UNKNOWN_LANG_MARKERS:
        return ""
    if (
        low in _LANGUAGE_NAME_TO_ISO
        or low in _ZH_ALIASES
        or low in QWEN3_LANGUAGE_MAP
        or low in _KNOWN_ISO_CODES
    ):
        norm = normalize_iso_language(token)
        return "" if norm == "auto" else norm
    return ""


def parse_qwen3_asr_output(
    raw_text: str, reasoning_content: str = ""
) -> tuple[str, str]:
    """Parse native Qwen3-ASR or llama.cpp separated reasoning/content output.

    Handles both ``language Japanese<asr_text>こんにちは`` and llama.cpp PR #32571
    ``reasoning_content="language Japanese"`` + ``content="こんにちは"``.
    Returns ``(clean_text, iso_lang)`` where ``iso_lang`` is ``""`` when absent or unknown.
    """
    raw = str(raw_text or "")
    reasoning = str(reasoning_content or "")
    detected_iso = ""

    tag_match = _QWEN3_ASR_SPLIT_RE.search(raw)
    if tag_match:
        header = _QWEN3_SPECIAL_TOKEN_RE.sub(" ", raw[: tag_match.start()])
        body = raw[tag_match.end() :]
        m_lang = _QWEN3_HEADER_LANG_RE.search(header)
        if m_lang:
            detected_iso = _qwen3_token_to_iso(m_lang.group(1))
    else:
        body = raw

    cleaned = _QWEN3_ASR_TAG_RE.sub(" ", body)
    cleaned = _QWEN3_SPECIAL_TOKEN_RE.sub("", cleaned)

    if tag_match is None and not reasoning:
        lead = _QWEN3_LEADING_LANG_RE.match(cleaned)
        if lead:
            token = lead.group(1)
            token_low = token.lower()
            if token_low in _QWEN3_CANONICAL_NAMES or token_low in ("none", "unknown"):
                iso_candidate = _qwen3_token_to_iso(token)
                if not detected_iso and iso_candidate:
                    detected_iso = iso_candidate
                cleaned = cleaned[lead.end() :]

    if not detected_iso and reasoning:
        cleaned_reasoning = _QWEN3_SPECIAL_TOKEN_RE.sub(" ", reasoning)
        cleaned_reasoning = _QWEN3_ASR_TAG_RE.sub(" ", cleaned_reasoning)
        m_reason = _QWEN3_HEADER_LANG_RE.search(cleaned_reasoning)
        if m_reason:
            detected_iso = _qwen3_token_to_iso(m_reason.group(1))
        else:
            stripped_r = cleaned_reasoning.strip()
            if stripped_r and " " not in stripped_r:
                detected_iso = _qwen3_token_to_iso(stripped_r)

    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return (cleaned, detected_iso)
