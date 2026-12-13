import locale
import sys
from pathlib import Path

import yaml

_strings: dict = {}
_lang = "en"
_dir = Path(__file__).parent / "i18n"

# Windows LANGIDs for Chinese variants (used only if locale.getlocale() is empty/C)
_WIN_CHINESE_LANGIDS = {
    0x0404: "zh_TW",
    0x0C04: "zh_HK",
    0x1404: "zh_MO",
    0x7C04: "zh_Hant",
    0x0804: "zh_CN",
    0x1004: "zh_SG",
    0x0004: "zh_Hans",
}

_ZH_SIMPLIFIED_ALIASES = {
    "zh-cn",
    "zh-hans",
    "zh-sg",
    "zh-hans-cn",
    "zh-hans-sg",
}

_ZH_TRADITIONAL_ALIASES = {
    "zh-tw",
    "zh-hant",
    "zh-hk",
    "zh-mo",
    "zh-hant-tw",
    "zh-hant-hk",
    "zh-hant-mo",
}


def _get_system_locale_name() -> str:
    """Return active system locale name via locale.getlocale() (with Win32 fallback)."""
    try:
        loc = locale.getlocale()[0]
        if loc and loc.upper() not in ("C", "POSIX"):
            return loc
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            import ctypes

            lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            mapped = _WIN_CHINESE_LANGIDS.get(lang_id)
            if mapped:
                return mapped
            win_loc = locale.windows_locale.get(lang_id)
            if win_loc:
                return win_loc
        except Exception:
            pass

    return ""


def _parse_locale_base(loc: str) -> str:
    """Strip encoding/modifier suffixes (e.g. '.UTF-8', '.950', '@euro') and lowercase."""
    if not loc:
        return ""
    return loc.split(".", 1)[0].split("@", 1)[0].strip().lower()


def _is_chinese_locale(loc: str) -> bool:
    """Return True for POSIX or Windows MSVC Chinese locale names."""
    base = _parse_locale_base(loc)
    if not base:
        return False
    norm = base.replace("_", "-")
    return norm == "zh" or norm.startswith("zh-") or base.startswith("chinese")


def is_china_mainland_locale() -> bool:
    """Return True only for Simplified Mainland/SG Chinese locales.

    Returns False for Traditional Chinese locales (zh_TW, zh_HK, zh_MO,
    Chinese (Traditional)_*) and all non-Chinese locales.
    """
    base = _parse_locale_base(_get_system_locale_name())
    if not base:
        return False
    norm = base.replace("_", "-")

    # Exclude Traditional Chinese regions/scripts explicitly first
    if any(
        tok in norm
        for tok in (
            "zh-tw",
            "zh-hk",
            "zh-mo",
            "zh-hant",
            "traditional",
            "taiwan",
            "hong kong",
            "macao",
            "macau",
        )
    ):
        return False

    if norm in ("zh-cn", "zh-sg", "zh-hans") or norm.startswith(
        ("zh-cn-", "zh-sg-", "zh-hans-")
    ):
        return True

    if base.startswith("chinese") and any(
        tok in base
        for tok in (
            "simplified",
            "_china",
            "_prc",
            "people's republic of china",
            "_singapore",
        )
    ):
        return True

    return False


def _detect_system_lang() -> str:
    """Return 'zh' if system locale is Chinese, else 'en'."""
    try:
        if _is_chinese_locale(_get_system_locale_name()):
            return "zh"
    except Exception:
        pass
    return "en"


def set_lang(lang: str):
    global _lang, _strings
    _lang = lang
    f = _dir / f"{lang}.yaml"
    if not f.exists():
        f = _dir / "en.yaml"
    _strings = yaml.safe_load(f.read_text("utf-8")) or {}


def get_lang() -> str:
    return _lang


def t(key: str) -> str:
    return _strings.get(key, key)


def normalize_lang_code(code: str) -> str:
    """Normalize language codes while keeping Simplified ('zh') and Traditional ('zh-tw') distinct."""
    if not code:
        return ""
    norm = str(code).strip().lower().replace("_", "-")
    if norm in _ZH_SIMPLIFIED_ALIASES:
        return "zh"
    if norm in _ZH_TRADITIONAL_ALIASES:
        return "zh-tw"
    return norm


def is_same_language(source_lang: str, target_lang: str) -> bool:
    """Return True if source and target normalize to the same concrete language.

    Note: is_same_language('zh', 'zh-TW') returns False so Mandarin/Simplified
    ASR output still translates/converts into Traditional Chinese.
    """
    src = normalize_lang_code(source_lang)
    tgt = normalize_lang_code(target_lang)
    if not src or not tgt or src == "auto" or tgt == "auto":
        return False
    return src == tgt


# Detect system language on import
set_lang(_detect_system_lang())

# Shared language list for ASR source languages (ISO-639-1 codes): (code, native_name)
LANGUAGES = [
    ("auto", None),  # display name comes from t("asr_lang_auto")
    ("ja", "日本語"),
    ("en", "English"),
    ("zh", "中文"),
    ("ko", "한국어"),
    ("fr", "Français"),
    ("de", "Deutsch"),
    ("es", "Español"),
    ("ru", "Русский"),
    ("pt", "Português"),
    ("it", "Italiano"),
    ("nl", "Nederlands"),
    ("pl", "Polski"),
    ("tr", "Türkçe"),
    ("ar", "العربية"),
    ("th", "ไทย"),
    ("vi", "Tiếng Việt"),
    ("id", "Bahasa Indonesia"),
    ("ms", "Bahasa Melayu"),
    ("hi", "हिन्दी"),
    ("uk", "Українська"),
    ("cs", "Čeština"),
    ("ro", "Română"),
    ("el", "Ελληνικά"),
    ("hu", "Magyar"),
    ("sv", "Svenska"),
    ("da", "Dansk"),
    ("fi", "Suomi"),
    ("no", "Norsk"),
    ("he", "עברית"),
]

_PRIMARY_TARGET_LANGUAGES = [
    ("zh-TW", "繁體中文"),
    ("zh", "简体中文"),
    ("en", "English"),
    ("ja", "日本語"),
]
_PRIMARY_TARGET_CODES = {code for code, _ in _PRIMARY_TARGET_LANGUAGES}

# Target languages for translation UI (distinguishes Traditional zh-TW from Simplified zh)
TARGET_LANGUAGES = _PRIMARY_TARGET_LANGUAGES + [
    (code, name)
    for code, name in LANGUAGES
    if code != "auto" and code not in _PRIMARY_TARGET_CODES
]

# Common languages shown directly in tray menu (no submenu)
COMMON_LANG_CODES = {"auto", "ja", "en", "zh", "zh-TW", "ko", "fr", "de", "es", "ru"}
COMMON_TARGET_LANG_CODES = {"zh-TW", "zh", "en", "ja", "ko", "fr", "de", "es", "ru"}
