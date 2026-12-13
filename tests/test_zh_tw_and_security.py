import ast
import importlib.util
import locale
import re
import sys
import types
from pathlib import Path

import pytest
import yaml

import i18n
import translator as translator_module
from translator import LANGUAGE_DISPLAY, Translator, make_openai_client

ROOT = Path(__file__).resolve().parent.parent


def _load_main_module_stubbed(monkeypatch):
    """Import main.py in isolation with lightweight stubs for GUI/torch/audio deps."""

    class _DummySignal:
        def __init__(self, *args, **kwargs):
            pass

        def connect(self, *args, **kwargs):
            pass

        def emit(self, *args, **kwargs):
            pass

    class _DummyQObject:
        def __init__(self, *args, **kwargs):
            pass

    class _DummyModule(types.ModuleType):
        def __getattr__(self, name):
            if name == "QObject":
                return _DummyQObject
            if name == "pyqtSignal":
                return lambda *a, **kw: _DummySignal()
            if name == "pyqtSlot":
                return lambda *a, **kw: (lambda fn: fn)
            return type(name, (), {"__init__": lambda self, *a, **kw: None})

    stub_names = [
        "torch",
        "pyaudiowpatch",
        "audio_capture",
        "vad_processor",
        "PyQt6",
        "PyQt6.QtWidgets",
        "PyQt6.QtGui",
        "PyQt6.QtCore",
        "subtitle_overlay",
        "subtitle_window",
        "log_window",
        "control_panel",
        "dialogs",
    ]
    for name in stub_names:
        monkeypatch.setitem(sys.modules, name, _DummyModule(name))

    spec = importlib.util.spec_from_file_location("_test_main_stubbed", ROOT / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Security / secret hygiene (BUG-01) ──


def test_no_hardcoded_api_keys_in_config_or_source():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["translation"]["api_key"] == ""

    secret_re = re.compile(r"sk-[A-Za-z0-9_-]{10,}")
    for path in list(ROOT.glob("*.py")) + list(ROOT.glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        assert not secret_re.search(text), f"Hardcoded API key found in {path.name}"

    main_src = (ROOT / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(main_src)
    found_dialog_call = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "ModelEditDialog"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Dict)
        ):
            found_dialog_call = True
            kv = {
                k.value: v.value
                for k, v in zip(node.args[1].keys, node.args[1].values)
                if isinstance(k, ast.Constant) and isinstance(v, ast.Constant)
            }
            assert kv.get("api_key") == ""
    assert found_dialog_call


def test_make_openai_client_allows_keyless_local_models(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = make_openai_client("http://127.0.0.1:1234/v1", "")
    try:
        assert client.api_key == "not-needed"
    finally:
        client.close()


# ── Traditional Chinese (zh-TW) & locale detection (BUG-02, BUG-53) ──


def test_target_languages_include_zh_tw_and_keep_asr_list_clean():
    target_codes = [code for code, _ in i18n.TARGET_LANGUAGES]
    target_map = dict(i18n.TARGET_LANGUAGES)

    assert "zh-TW" in target_map
    assert target_map["zh-TW"] == "繁體中文"
    assert "zh" in target_map
    assert "auto" not in target_codes
    assert target_codes[:4] == ["zh-TW", "zh", "en", "ja"]
    assert "zh-TW" in i18n.COMMON_TARGET_LANG_CODES
    assert "zh" in i18n.COMMON_TARGET_LANG_CODES

    asr_codes = [code for code, _ in i18n.LANGUAGES]
    assert asr_codes[0] == "auto"
    assert "zh" in asr_codes
    assert "zh-TW" not in asr_codes


def test_normalize_and_same_language_distinguish_zh_and_zh_tw():
    assert i18n.normalize_lang_code("zh-TW") == "zh-tw"
    assert i18n.normalize_lang_code("zh_TW") == "zh-tw"
    assert i18n.normalize_lang_code("zh-Hant") == "zh-tw"
    assert i18n.normalize_lang_code("zh-HK") == "zh-tw"
    assert i18n.normalize_lang_code("zh-CN") == "zh"
    assert i18n.normalize_lang_code("zh_Hans") == "zh"

    assert i18n.is_same_language("zh", "zh-TW") is False
    assert i18n.is_same_language("zh-CN", "zh-TW") is False
    assert i18n.is_same_language("zh", "zh") is True
    assert i18n.is_same_language("zh", "zh-CN") is True
    assert i18n.is_same_language("zh-TW", "zh-TW") is True
    assert i18n.is_same_language("zh_TW", "zh-Hant") is True
    assert i18n.is_same_language("auto", "zh") is False
    assert i18n.is_same_language("", "zh") is False


@pytest.mark.parametrize(
    ("loc_name", "expected"),
    [
        ("zh_CN", True),
        ("zh_CN.UTF-8", True),
        ("zh_SG", True),
        ("zh_Hans_CN", True),
        ("Chinese (Simplified)_China", True),
        ("Chinese (Simplified)_People's Republic of China", True),
        ("Chinese (Simplified)_Singapore", True),
        ("zh_TW", False),
        ("zh_TW.UTF-8", False),
        ("zh_HK", False),
        ("zh_MO", False),
        ("zh_Hant_TW", False),
        ("Chinese (Traditional)_Taiwan", False),
        ("Chinese (Traditional)_Hong Kong SAR", False),
        ("Chinese (Traditional)_Macao SAR", False),
        ("en_US", False),
        ("ja_JP", False),
        ("C", False),
        ("", False),
    ],
)
def test_is_china_mainland_locale(monkeypatch, loc_name, expected):
    monkeypatch.setattr(locale, "getlocale", lambda: (loc_name, "UTF-8"))
    monkeypatch.setattr(sys, "platform", "linux")
    assert i18n.is_china_mainland_locale() is expected


def test_language_display_and_prompt_specify_traditional_chinese(monkeypatch):
    assert "Traditional Chinese" in LANGUAGE_DISPLAY["zh-TW"]
    assert "繁體中文" in LANGUAGE_DISPLAY["zh-TW"]

    monkeypatch.setattr(
        translator_module, "make_openai_client", lambda *a, **kw: object()
    )
    tr = Translator(
        api_base="https://example.com/v1",
        api_key="test",
        model="test-model",
        target_language="zh-TW",
    )
    prompt = tr._build_system_prompt("zh")
    assert "Traditional Chinese (繁體中文)" in prompt
    assert "Chinese" in prompt

    prompt_alias = tr._build_system_prompt("ja", target_lang="zh_tw")
    assert "Traditional Chinese (繁體中文)" in prompt_alias


# ── yasbd segmentation & CJK heuristics (BUG-16, BUG-45) ──


def test_yasbd_segmenter_normalization_and_fullwidth_comma_fallback(monkeypatch):
    main_mod = _load_main_module_stubbed(monkeypatch)
    app_cls = main_mod.LiveTranslateApp
    app_cls._segmenter_cache.clear()

    # yue / zh-TW / zh_CN normalize to Chinese segmenter
    for code in ("yue", "zh-TW", "zh_CN", "zh"):
        seg = app_cls._get_segmenter(code)
        parts = [p.strip() for p in seg.segment("今天天氣很好。我們去散步吧！")]
        assert parts == ["今天天氣很好。", "我們去散步吧！"]

    # Script inference when lang is auto/unknown
    assert app_cls._infer_segmenter_lang("今日はいい天気ですね。") == "ja"
    assert app_cls._infer_segmenter_lang("안녕하세요 반갑습니다") == "ko"
    assert app_cls._infer_segmenter_lang("繁體中文測試句子") == "zh"
    assert app_cls._infer_segmenter_lang("Hello world.") == "en"

    # Full-width Chinese comma fallback splits >25 char CJK clause cleanly
    dummy_app = app_cls.__new__(app_cls)
    long_zh = "這是一段很長而且沒有句號的繁體中文測試語句，後面還有補充說明內容"
    assert len(long_zh) > 25
    parts = dummy_app._split_sentences(long_zh, lang="zh-TW")
    assert len(parts) == 2
    assert parts[0].endswith("，")
    assert parts[1] == "後面還有補充說明內容"

    # Script-aware short utterance detection
    assert app_cls._is_short_utterance("好") is True
    assert app_cls._is_short_utterance("好的") is True
    assert app_cls._is_short_utterance("真的假的？") is False
    assert app_cls._is_short_utterance("すごい！") is False
    assert app_cls._is_short_utterance("ok") is True
    assert app_cls._is_short_utterance("hello world today") is False
