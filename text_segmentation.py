"""Pure sentence segmentation, echo overlap stripping, and ASR noise filtering.

Extracted from main.py with zero PyQt6/torch dependencies so segmentation and
filtering logic can be tested and reused in isolation.
"""

import logging

log = logging.getLogger("LiveTranslate.Segmentation")

_segmenter_cache: dict = {}  # lang -> yasbd pysbd_adapter.Segmenter


def infer_segmenter_lang(text: str) -> str:
    """Infer segmenter language for 'auto'/'unknown' from script characters."""
    has_cjk = False
    for ch in text:
        code = ord(ch)
        if 0x3040 <= code <= 0x30FF:  # Hiragana / Katakana
            return "ja"
        if 0xAC00 <= code <= 0xD7AF:  # Hangul
            return "ko"
        if (0x4E00 <= code <= 0x9FFF) or ch in "。！？、，；":
            has_cjk = True
    return "zh" if has_cjk else "en"


def normalize_yasbd_lang(lang: str | None, text: str = "") -> str:
    """Normalize an ASR language code to a yasbd-supported language key."""
    from yasbd import get_supported_langs

    norm = (lang or "").strip().lower().replace("_", "-")
    if norm in ("yue", "zh") or norm.startswith("zh-"):
        resolved = "zh"
    elif norm in ("", "auto", "unknown"):
        resolved = infer_segmenter_lang(text) if text else "en"
    else:
        resolved = norm

    supported = get_supported_langs()
    if resolved in supported:
        return resolved
    if "-" in resolved:
        base = resolved.split("-", 1)[0]
        if base in supported:
            return base
    return "en"


def get_segmenter(lang: str | None, text: str = "", cache: dict | None = None):
    """Return a cached yasbd Segmenter for the normalized language."""
    from yasbd import pysbd_adapter

    seg_lang = normalize_yasbd_lang(lang, text)
    target_cache = _segmenter_cache if cache is None else cache
    if seg_lang not in target_cache:
        target_cache[seg_lang] = pysbd_adapter.Segmenter(
            language=seg_lang, clean=False
        )
    return target_cache[seg_lang]


def split_sentences(
    text: str, lang: str = "en", cache: dict | None = None
) -> list[str]:
    """Split text into sentences using yasbd, with comma fallback for long text."""
    if not text or not text.strip():
        return []
    seg = get_segmenter(lang, text, cache=cache)
    parts = [p for p in seg.segment(text) if p.strip()]
    if len(parts) > 1:
        return parts

    # Comma fallback for long unsplit text — split at last balanced comma.
    # CJK 「、」「，」at 25 chars; all commas at 60 chars (long sentence, reduce latency).
    min_len = 25 if any(c in "、，" for c in text) else 60
    if len(text) > min_len:
        for i in range(len(text) - 8, 5, -1):
            if text[i] in ",，;；、":
                before = text[: i + 1].strip()
                after = text[i + 1 :].strip()
                if before and after and len(before) > 15 and len(after) > 3:
                    return [before, after]

    return parts


def is_short_utterance(text: str) -> bool:
    """Check if text is a short filler/fragment worth merging with the next sentence.

    Uses a tighter threshold for CJK (<=2 CJK chars) since 3-4 CJK chars are
    often complete sentences (e.g. '真的假的？', 'すごい！').
    """
    cjk = sum(
        1
        for c in text
        if (0x4E00 <= ord(c) <= 0x9FFF)
        or (0x3040 <= ord(c) <= 0x30FF)
        or (0xAC00 <= ord(c) <= 0xD7AF)
    )
    if cjk > 0:
        return cjk <= 2
    alnum = sum(1 for c in text if c.isalnum())
    return alnum <= 8


def strip_committed_overlap(
    text: str, committed_tail: str = "", min_overlap: int = 3
) -> str:
    """Remove leading text that overlaps with previously committed content."""
    if not text or not committed_tail:
        return text
    tail = committed_tail.lower().rstrip()
    text_lower = text.lower()
    max_check = min(len(tail), len(text_lower))
    floor = max(1, int(min_overlap)) - 1
    for overlap_len in range(max_check, floor, -1):
        if text_lower[:overlap_len] == tail[-overlap_len:]:
            stripped = text[overlap_len:].strip()
            if stripped:
                log.debug(
                    f"Stripped echo overlap ({overlap_len} chars): '{text[:overlap_len]}...'"
                )
                return stripped
            return ""
    return text


def is_noise_text(
    text: str | None,
    duration_sec: float = 0.0,
    *,
    min_duration_sec: float = 2.0,
    max_noise_alnum: int = 3,
) -> bool:
    """Return True if ASR text is empty, punctuation-only, or too sparse for its duration."""
    if not text:
        return True
    stripped = text.strip()
    if not stripped:
        return True
    alnum_chars = sum(1 for c in stripped if c.isalnum())
    if alnum_chars == 0:
        return True
    if duration_sec >= min_duration_sec and alnum_chars <= max_noise_alnum:
        return True
    return False


# Leading-underscore aliases for compatibility with main.py callers/tests
_infer_segmenter_lang = infer_segmenter_lang
_normalize_yasbd_lang = normalize_yasbd_lang
_get_segmenter = get_segmenter
_split_sentences = split_sentences
_is_short_utterance = is_short_utterance
_strip_committed_overlap = strip_committed_overlap
_is_noise_text = is_noise_text

__all__ = [
    "_segmenter_cache",
    "infer_segmenter_lang",
    "normalize_yasbd_lang",
    "get_segmenter",
    "split_sentences",
    "is_short_utterance",
    "strip_committed_overlap",
    "is_noise_text",
    "_infer_segmenter_lang",
    "_normalize_yasbd_lang",
    "_get_segmenter",
    "_split_sentences",
    "_is_short_utterance",
    "_strip_committed_overlap",
    "_is_noise_text",
]
