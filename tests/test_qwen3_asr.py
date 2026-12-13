"""Deterministic unit and integration tests for Qwen3-ASR (0.6B / 1.7B),
asr_process_utils, asr_audio_utils, asr_qwen3, asr_worker, model_manager,
main, control_panel, dialogs, config.yaml, requirements.txt, and i18n parity.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import importlib.util
import io
import logging
import os
import re
import stat
import subprocess
import sys
import threading
import types
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

import asr_audio_utils
import asr_nemotron
import asr_process_utils
import asr_qwen3
import asr_worker
import model_manager
from translator import LANGUAGE_DISPLAY

ROOT = Path(__file__).resolve().parent.parent


def _speech_signal(
    seconds: float = 1.0, sample_rate: int = 16000, amp: float = 0.25
) -> np.ndarray:
    n = int(round(sample_rate * seconds))
    t = np.linspace(0.0, seconds, n, endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def _make_stub_qt_modules(monkeypatch):
    """Install lightweight PyQt6 + GUI dependency stubs so dialogs/control_panel/main
    can be imported and executed deterministically without PyQt6 installed."""

    class _DummySignal:
        def __init__(self, *args, **kwargs):
            self._callbacks = []

        def connect(self, cb, *args, **kwargs):
            self._callbacks.append(cb)

        def disconnect(self, cb=None, *args, **kwargs):
            if cb in self._callbacks:
                self._callbacks.remove(cb)

        def emit(self, *args, **kwargs):
            for cb in list(self._callbacks):
                cb(*args, **kwargs)

    class _DummyQObject:
        def __init__(self, *args, **kwargs):
            pass

    class _DummyDialog(_DummyQObject):
        class DialogCode:
            Accepted = 1
            Rejected = 0

    class _DummyQt:
        class WindowType:
            Dialog = 1
            WindowTitleHint = 2
            CustomizeWindowHint = 4
            MSWindowsFixedSizeDialogHint = 8

        class ConnectionType:
            QueuedConnection = 2

        class ScrollBarPolicy:
            ScrollBarAlwaysOff = 1

        class Key:
            Key_Escape = 27

        class ItemDataRole:
            ToolTipRole = 3

    class _DummyModule(types.ModuleType):
        def __getattr__(self, name):
            if name == "QObject":
                return _DummyQObject
            if name == "QDialog":
                return _DummyDialog
            if name == "Qt":
                return _DummyQt
            if name == "pyqtSignal":
                return lambda *a, **kw: _DummySignal()
            if name == "pyqtSlot":
                return lambda *a, **kw: (lambda fn: fn)
            return type(name, (_DummyQObject,), {"__init__": lambda self, *a, **kw: None})

    for mod_name in (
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
        "subtitle_settings",
        "log_window",
    ):
        monkeypatch.setitem(sys.modules, mod_name, _DummyModule(mod_name))
    return _DummyModule, _DummyDialog


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_main_stubbed(monkeypatch):
    _DummyModule, _ = _make_stub_qt_modules(monkeypatch)
    monkeypatch.setitem(sys.modules, "control_panel", _DummyModule("control_panel"))
    monkeypatch.setitem(sys.modules, "dialogs", _DummyModule("dialogs"))
    return _load_module_from_path("_test_qwen3_main_stubbed", ROOT / "main.py")


def _load_dialogs_stubbed(monkeypatch):
    _make_stub_qt_modules(monkeypatch)
    return _load_module_from_path("_test_qwen3_dialogs_stubbed", ROOT / "dialogs.py")


def _load_control_panel_stubbed(monkeypatch):
    _DummyModule, _ = _make_stub_qt_modules(monkeypatch)
    dialogs_mod = _load_module_from_path("_test_qwen3_dialogs_for_panel", ROOT / "dialogs.py")
    monkeypatch.setitem(sys.modules, "dialogs", dialogs_mod)
    monkeypatch.setitem(sys.modules, "benchmark", _DummyModule("benchmark"))
    return _load_module_from_path("_test_qwen3_control_panel_stubbed", ROOT / "control_panel.py")


def _build_zip_bytes(entries: list[tuple[str, bytes, int | None]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content, mode in entries:
            info = zipfile.ZipInfo(name)
            if mode is not None:
                info.external_attr = (mode & 0xFFFF) << 16
            zf.writestr(info, content)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. asr_audio_utils: Qwen3-ASR language map and dual-format output parser
# ---------------------------------------------------------------------------


class TestQwen3AudioUtils:
    def test_qwen3_language_map_covers_30_canonical_languages(self):
        canonical = set(asr_audio_utils.QWEN3_LANGUAGE_MAP.values())
        assert len(canonical) == 30
        assert {"Chinese", "Cantonese", "Japanese", "English", "Filipino", "Persian", "Macedonian"} <= canonical

    @pytest.mark.parametrize(
        ("lang", "expected"),
        [
            ("zh-TW", "Chinese"),
            ("zh_TW", "Chinese"),
            ("zh-Hant", "Chinese"),
            ("zh-CN", "Chinese"),
            ("zh-HK", "Chinese"),
            ("zh", "Chinese"),
            ("yue", "Cantonese"),
            ("Cantonese", "Cantonese"),
            ("ja", "Japanese"),
            ("ja-JP", "Japanese"),
            ("en", "English"),
            ("en-US", "English"),
            ("ko", "Korean"),
            ("fil", "Filipino"),
            ("tl", "Filipino"),
            ("Tagalog", "Filipino"),
            ("fa", "Persian"),
            ("Farsi", "Persian"),
            ("mk", "Macedonian"),
            ("auto", None),
            ("", None),
            (None, None),
            ("xx-invalid", None),
        ],
    )
    def test_iso_to_qwen3_language(self, lang, expected):
        assert asr_audio_utils.iso_to_qwen3_language(lang) == expected

    @pytest.mark.parametrize(
        ("raw_text", "reasoning", "expected_text", "expected_lang"),
        [
            # Native Qwen3-ASR <asr_text> output
            ("language Japanese<asr_text>こんにちは", "", "こんにちは", "ja"),
            ("language Chinese<asr_text>你好世界", "", "你好世界", "zh"),
            ("language Cantonese<asr_text>今日天氣好好", "", "今日天氣好好", "yue"),
            # llama.cpp PR #32571 separated reasoning_content + content
            ("你好", "language Chinese", "你好", "zh"),
            ("おはようございます", "language Japanese", "おはようございます", "ja"),
            ("Hello there", "English", "Hello there", "en"),
            # Plain text without tags
            ("Plain transcript without tags", "", "Plain transcript without tags", ""),
            # Special token stripping & whitespace collapse
            (
                "<|im_start|>language Japanese<|asr_text|>  こんにちは   世界<|im_end|><|endoftext|>",
                "",
                "こんにちは 世界",
                "ja",
            ),
            (
                "language Filipino<asr_text>Kamusta ka</asr_text><|im_end|>",
                "",
                "Kamusta ka",
                "fil",
            ),
            # Leading language header without <asr_text>
            ("language Korean 안녕하세요", "", "안녕하세요", "ko"),
            # Normal sentence starting with "language" must NOT be falsely stripped
            ("language is fascinating", "", "language is fascinating", ""),
            # Unknown / None header yields empty ISO code
            ("language None<asr_text>", "", "", ""),
            ("language unknown<asr_text>Test", "", "Test", ""),
            ("", "language Persian", "", "fa"),
        ],
    )
    def test_parse_qwen3_asr_output(
        self, raw_text, reasoning, expected_text, expected_lang
    ):
        assert asr_audio_utils.parse_qwen3_asr_output(raw_text, reasoning) == (
            expected_text,
            expected_lang,
        )


# ---------------------------------------------------------------------------
# 2. asr_process_utils: loopback, URL normalization, health bases, subprocesses
# ---------------------------------------------------------------------------


class TestAsrProcessUtils:
    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("", True),
            ("http://127.0.0.1:8081/v1", True),
            ("http://localhost:8081/v1", True),
            ("http://LOCALHOST:8080", True),
            ("http://[::1]:8081/v1", True),
            ("http://192.168.1.50:8081/v1", False),
            ("https://api.example.com/v1", False),
            ("http://[::1", False),
        ],
    )
    def test_is_loopback_url(self, url, expected):
        assert asr_process_utils.is_loopback_url(url) is expected

    @pytest.mark.parametrize(
        ("raw", "default_url", "expected"),
        [
            ("", "http://127.0.0.1:8081/v1", "http://127.0.0.1:8081/v1"),
            ("http://127.0.0.1:8081", "http://127.0.0.1:8081/v1", "http://127.0.0.1:8081/v1"),
            ("http://127.0.0.1:8081/", "http://127.0.0.1:8081/v1", "http://127.0.0.1:8081/v1"),
            (
                "http://127.0.0.1:8081/v1/audio/transcriptions",
                "http://127.0.0.1:8081/v1",
                "http://127.0.0.1:8081/v1",
            ),
            (
                "http://127.0.0.1:8081/v1/chat/completions/",
                "http://127.0.0.1:8081/v1",
                "http://127.0.0.1:8081/v1",
            ),
            (
                "https://asr.example.com/api/v1/chat/completions",
                "http://127.0.0.1:8081/v1",
                "https://asr.example.com/api/v1",
            ),
            (
                "http://127.0.0.1:8081/chat/completions",
                "http://127.0.0.1:8081/v1",
                "http://127.0.0.1:8081/v1",
            ),
            ("not-a-url", "http://127.0.0.1:8081/v1", "not-a-url"),
        ],
    )
    def test_normalize_openai_server_url(self, raw, default_url, expected):
        assert (
            asr_process_utils.normalize_openai_server_url(raw, default_url=default_url)
            == expected
        )

    def test_server_health_bases(self):
        assert asr_process_utils.server_health_bases("http://127.0.0.1:8081/v1") == [
            "http://127.0.0.1:8081",
            "http://127.0.0.1:8081/v1",
        ]
        assert asr_process_utils.server_health_bases(
            "https://host.example.com/prefix/v1/chat/completions"
        ) == [
            "https://host.example.com/prefix",
            "https://host.example.com",
            "https://host.example.com/prefix/v1/chat/completions",
        ]
        assert asr_process_utils.server_health_bases(
            "http://127.0.0.1:8080/v1/audio/transcriptions"
        ) == [
            "http://127.0.0.1:8080",
            "http://127.0.0.1:8080/v1/audio/transcriptions",
        ]
        assert asr_process_utils.server_health_bases("") == []
        assert asr_process_utils.server_health_bases("http://[::1") == []

    def test_probe_server_health_bypasses_proxy_on_loopback(self, monkeypatch):
        seen: list[tuple[str, float]] = []
        get_urls: list[str] = []

        fake_client = MagicMock()

        def fake_get(url):
            get_urls.append(url)
            return SimpleNamespace(status_code=200 if url.endswith("/health") else 404)

        fake_client.get.side_effect = fake_get

        def fake_make_client(proxy="none", timeout=2.0):
            seen.append((proxy, timeout))
            return fake_client

        monkeypatch.setattr(asr_process_utils, "make_probe_client", fake_make_client)

        ok = asr_process_utils.probe_server_health(
            "http://127.0.0.1:8081/v1",
            proxy="http://proxy.corp:8080",
            timeout=0.5,
            paths=("/health", "/ready"),
        )
        assert ok is True
        assert seen == [("none", 0.5)]
        assert get_urls == ["http://127.0.0.1:8081/health"]
        fake_client.close.assert_called_once()

    def test_terminate_process_graceful_and_timeout_escalation(self):
        # None and already-exited are no-ops
        asr_process_utils.terminate_process(None)
        exited = MagicMock()
        exited.poll.return_value = 0
        asr_process_utils.terminate_process(exited)
        exited.terminate.assert_not_called()

        # Graceful terminate succeeds within wait()
        graceful = MagicMock()
        graceful.poll.return_value = None
        asr_process_utils.terminate_process(graceful)
        graceful.terminate.assert_called_once()
        graceful.wait.assert_called_once_with(timeout=3.0)
        graceful.kill.assert_not_called()

        # Hung process escalates to kill() after TimeoutExpired
        hung = MagicMock()
        hung.poll.return_value = None
        hung.wait.side_effect = [subprocess.TimeoutExpired(cmd="llama-server", timeout=3.0), 0]
        asr_process_utils.terminate_process(hung)
        hung.terminate.assert_called_once()
        hung.kill.assert_called_once()
        assert hung.wait.call_count == 2

    def test_allocate_free_port_and_nemotron_delegation(self):
        port = asr_process_utils.allocate_free_port()
        assert 1024 <= port <= 65535
        # Verify asr_nemotron preserves shared helper aliases
        assert asr_nemotron._is_loopback_url is asr_process_utils.is_loopback_url
        assert asr_nemotron._terminate_process is asr_process_utils.terminate_process


# ---------------------------------------------------------------------------
# 3. asr_qwen3.Qwen3ASREngine & asr_worker integration
# ---------------------------------------------------------------------------


class TestQwen3ASREngine:
    def test_model_size_normalization_and_invalid_runtime(self):
        assert asr_qwen3.normalize_qwen3_model_size("0.6b") == "0.6b"
        assert asr_qwen3.normalize_qwen3_model_size("1.7B") == "1.7b"
        assert asr_qwen3.normalize_qwen3_model_size("Qwen/Qwen3-ASR-1.7B-hf") == "1.7b"
        assert asr_qwen3.normalize_qwen3_model_size("qwen3_1_7b") == "1.7b"
        assert asr_qwen3.normalize_qwen3_model_size(None) == "0.6b"

        with pytest.raises(ValueError, match="Unsupported Qwen3-ASR runtime"):
            asr_qwen3.Qwen3ASREngine(runtime="unsupported-backend")

    def test_auto_priority_order_attached_managed_transformers_sherpa_error(
        self, monkeypatch, tmp_path
    ):
        # 1. Attached llama-server wins when reachable
        fake_oai = MagicMock()
        monkeypatch.setattr(asr_qwen3, "_probe_qwen3_server", lambda *a, **kw: True)
        monkeypatch.setattr(asr_qwen3, "make_openai_client", lambda *a, **kw: fake_oai)
        spawn_called = []
        monkeypatch.setattr(
            asr_qwen3.Qwen3ASREngine,
            "_spawn_llama_server",
            lambda self, *a: spawn_called.append(a),
        )
        eng1 = asr_qwen3.Qwen3ASREngine(runtime="auto")
        assert eng1.active_runtime == "llama-server"
        assert spawn_called == []
        eng1.close()

        # 2. Managed llama-server chosen when probe fails and exe + GGUF pair exist
        monkeypatch.setattr(asr_qwen3, "_probe_qwen3_server", lambda *a, **kw: False)
        monkeypatch.setattr(asr_qwen3, "_find_llama_server_executable", lambda: "/bin/llama-server")
        monkeypatch.setattr(
            asr_qwen3,
            "_find_gguf_paths",
            lambda size="0.6b", mp=None: ("/m/model.gguf", "/m/mmproj.gguf"),
        )
        order_log: list[str] = []

        def fake_spawn(self, exe, dec, mm):
            order_log.append("managed-llama-server")
            self.active_runtime = "llama-server"

        monkeypatch.setattr(asr_qwen3.Qwen3ASREngine, "_spawn_llama_server", fake_spawn)
        eng2 = asr_qwen3.Qwen3ASREngine(runtime="auto")
        assert eng2.active_runtime == "llama-server"
        assert order_log == ["managed-llama-server"]

        # 3. Transformers chosen when llama-server unavailable and HF dir + class exist
        monkeypatch.setattr(asr_qwen3, "_find_llama_server_executable", lambda: None)
        monkeypatch.setattr(asr_qwen3, "_find_gguf_paths", lambda size="0.6b", mp=None: None)
        monkeypatch.setattr(asr_qwen3, "_find_hf_dir", lambda *a, **kw: str(tmp_path))
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.Qwen3ASRForConditionalGeneration = object()
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setattr(
            asr_qwen3.Qwen3ASREngine,
            "_init_transformers",
            lambda self, src: (
                order_log.append(f"transformers:{src}"),
                setattr(self, "active_runtime", "transformers"),
            ),
        )
        eng3 = asr_qwen3.Qwen3ASREngine(runtime="auto")
        assert eng3.active_runtime == "transformers"
        assert order_log[-1] == f"transformers:{tmp_path}"

        # 4. sherpa-onnx chosen when transformers dir missing and sherpa dir + factory exist
        monkeypatch.setattr(asr_qwen3, "_find_hf_dir", lambda *a, **kw: None)
        monkeypatch.setattr(asr_qwen3, "_find_sherpa_dir", lambda *a, **kw: str(tmp_path))
        fake_sherpa = types.ModuleType("sherpa_onnx")
        fake_sherpa.OfflineRecognizer = SimpleNamespace(from_qwen3_asr=lambda **kw: MagicMock())
        monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)
        monkeypatch.setattr(
            asr_qwen3.Qwen3ASREngine,
            "_init_sherpa_onnx",
            lambda self, src: (
                order_log.append(f"sherpa:{src}"),
                setattr(self, "active_runtime", "sherpa-onnx"),
            ),
        )
        eng4 = asr_qwen3.Qwen3ASREngine(runtime="auto")
        assert eng4.active_runtime == "sherpa-onnx"
        assert order_log[-1] == f"sherpa:{tmp_path}"

        # 5. Actionable RuntimeError when all 4 fail
        monkeypatch.setattr(asr_qwen3, "_find_sherpa_dir", lambda *a, **kw: None)
        with pytest.raises(RuntimeError) as exc_info:
            asr_qwen3.Qwen3ASREngine(model_size="1.7b", runtime="auto")
        err = str(exc_info.value)
        assert "llama-server" in err
        assert "transformers>=5.13.0" in err
        assert "sherpa-onnx" in err
        assert "Qwen3-ASR-1.7B-Q8_0.gguf" in err

    def test_attached_llama_server_chat_completions_input_audio_padding_and_no_truncation(
        self, monkeypatch
    ):
        probe_proxies: list[str] = []
        client_proxies: list[str] = []
        fake_oai = MagicMock()

        def fake_probe(url, proxy="none", timeout=2.0):
            probe_proxies.append(proxy)
            return True

        def fake_make_client(api_base, api_key="", proxy="none", timeout=None, max_retries=0):
            client_proxies.append(proxy)
            return fake_oai

        monkeypatch.setattr(asr_qwen3, "_probe_qwen3_server", fake_probe)
        monkeypatch.setattr(asr_qwen3, "make_openai_client", fake_make_client)

        eng = asr_qwen3.Qwen3ASREngine(
            model_size="0.6b",
            runtime="auto",
            language="auto",
            server_url="http://127.0.0.1:8081/v1/chat/completions",
            proxy="system",
        )
        assert eng.active_runtime == "llama-server"
        assert eng._active_server_url == "http://127.0.0.1:8081/v1"
        # Loopback bypasses proxy
        assert probe_proxies == ["none"]
        assert client_proxies == ["none"]

        # Case A: Short <0.5s audio is tail-padded to 0.5s (8000 samples); auto omits prefill; native tag parsed
        fake_oai.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="language Japanese<asr_text>こんにちは",
                        reasoning_content=None,
                    )
                )
            ]
        )
        short_audio = _speech_signal(seconds=0.1)  # 1600 samples (< 8000)
        res_a = eng.transcribe(short_audio)
        assert res_a == {
            "text": "こんにちは",
            "language": "ja",
            "language_name": LANGUAGE_DISPLAY["ja"],
        }
        # Must use /v1/chat/completions, NEVER /v1/audio/transcriptions
        fake_oai.audio.transcriptions.create.assert_not_called()
        call_a = fake_oai.chat.completions.create.call_args.kwargs
        assert call_a["model"] == "Qwen/Qwen3-ASR-0.6B-hf"
        assert call_a["temperature"] == 0.0
        assert len(call_a["messages"]) == 1  # No assistant prefill on auto!
        part_a = call_a["messages"][0]["content"][0]
        assert part_a["type"] == "input_audio"
        assert part_a["input_audio"]["format"] == "wav"
        wav_a = base64.b64decode(part_a["input_audio"]["data"])
        with wave.open(io.BytesIO(wav_a), "rb") as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1
            assert wf.getnframes() == 8000  # Tail-padded to 0.5s!

        # Case B: llama.cpp PR #32571 reasoning_content + explicit language prefill + >10s audio NOT truncated!
        fake_oai.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="你好世界",
                        reasoning_content="language Chinese",
                    )
                )
            ]
        )
        long_audio = _speech_signal(seconds=12.5)  # 200,000 samples (> 10s!)
        res_b = eng.transcribe(long_audio, language="zh-TW")
        assert res_b == {
            "text": "你好世界",
            "language": "zh",
            "language_name": LANGUAGE_DISPLAY["zh"],
        }
        call_b = fake_oai.chat.completions.create.call_args.kwargs
        assert len(call_b["messages"]) == 2
        assert call_b["messages"][1] == {
            "role": "assistant",
            "content": "language Chinese<asr_text>",
        }
        wav_b = base64.b64decode(call_b["messages"][0]["content"][0]["input_audio"]["data"])
        with wave.open(io.BytesIO(wav_b), "rb") as wf:
            assert wf.getnframes() == len(long_audio) == 200_000

        # Case C: Cantonese mapped via LANGUAGE_DISPLAY, empty audio returns None
        fake_oai.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="多謝晒",
                        model_extra={"reasoning_content": "language Cantonese"},
                    )
                )
            ]
        )
        res_c = eng.transcribe(_speech_signal(0.6))
        assert res_c == {
            "text": "多謝晒",
            "language": "yue",
            "language_name": LANGUAGE_DISPLAY["yue"],
        }
        assert eng.transcribe(np.array([], dtype=np.float32)) is None

        eng.close()
        fake_oai.close.assert_called_once()
        with pytest.raises(RuntimeError, match="closed"):
            eng.transcribe(_speech_signal(0.6))

    def test_managed_llama_server_spawn_args_startup_failure_cleanup_and_close(
        self, monkeypatch, tmp_path
    ):
        dec = tmp_path / "Qwen3-ASR-0.6B-Q8_0.gguf"
        mm = tmp_path / "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"
        dec.write_bytes(b"dec")
        mm.write_bytes(b"mm")

        spawned_cmds: list[list[str]] = []
        fake_proc = MagicMock()
        fake_proc.pid = 51515
        fake_proc.poll.return_value = None
        fake_oai = MagicMock()

        probe_calls = {"n": 0}

        def fake_probe(url, proxy="none", timeout=2.0):
            probe_calls["n"] += 1
            return probe_calls["n"] >= 2

        def fake_popen(cmd, **kwargs):
            spawned_cmds.append(cmd)
            return fake_proc

        terminated: list[object] = []
        closed_jobs: list[object] = []
        monkeypatch.setattr(asr_qwen3, "_probe_qwen3_server", fake_probe)
        monkeypatch.setattr(asr_qwen3, "_find_llama_server_executable", lambda: "/opt/llama-server")
        monkeypatch.setattr(asr_qwen3, "_find_gguf_paths", lambda s="0.6b", p=None: (str(dec), str(mm)))
        monkeypatch.setattr(asr_qwen3, "_allocate_free_port", lambda: 18088)
        monkeypatch.setattr(asr_qwen3.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(asr_qwen3, "_attach_windows_kill_on_close_job", lambda p: "fake-job")
        monkeypatch.setattr(asr_qwen3, "_terminate_process", lambda p: terminated.append(p) if p else None)
        monkeypatch.setattr(asr_qwen3, "_close_windows_handle", lambda j: closed_jobs.append(j) if j else None)
        monkeypatch.setattr(asr_qwen3, "make_openai_client", lambda *a, **kw: fake_oai)

        eng = asr_qwen3.Qwen3ASREngine(model_size="0.6b", device="cuda:0", runtime="auto")
        assert eng.active_runtime == "llama-server"
        assert eng._active_server_url == "http://127.0.0.1:18088/v1"
        cmd = spawned_cmds[0]
        assert cmd[0] == "/opt/llama-server"
        assert "-m" in cmd and cmd[cmd.index("-m") + 1] == str(dec)
        assert "--mmproj" in cmd and cmd[cmd.index("--mmproj") + 1] == str(mm)
        assert "-ngl" in cmd and cmd[cmd.index("-ngl") + 1] == "99"
        assert "--no-webui" in cmd
        assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "18088"

        # close() terminates process, closes job handle, closes client; unload() is idempotent
        eng.close()
        eng.unload()
        assert terminated == [fake_proc]
        assert closed_jobs == ["fake-job"]
        fake_oai.close.assert_called_once()

        # Startup failure cleanup (e.g. premature exit or client init error on CPU -> -ngl 0)
        terminated.clear()
        closed_jobs.clear()
        spawned_cmds.clear()
        failing_proc = MagicMock()
        failing_proc.pid = 61616
        failing_proc.poll.return_value = None
        monkeypatch.setattr(asr_qwen3.subprocess, "Popen", lambda cmd, **kw: spawned_cmds.append(cmd) or failing_proc)
        monkeypatch.setattr(asr_qwen3, "_probe_qwen3_server", lambda *a, **kw: True)
        monkeypatch.setattr(
            asr_qwen3,
            "make_openai_client",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom during client init")),
        )

        eng_fail = asr_qwen3.Qwen3ASREngine.__new__(asr_qwen3.Qwen3ASREngine)
        eng_fail.model_size = "0.6b"
        eng_fail.device = "cpu"
        eng_fail.timeout = 5.0
        eng_fail._server_proc = None
        eng_fail._job_handle = None
        with pytest.raises(RuntimeError, match="boom during client init"):
            eng_fail._spawn_llama_server("/opt/llama-server", str(dec), str(mm))
        assert spawned_cmds[0][spawned_cmds[0].index("-ngl") + 1] == "0"
        assert terminated == [failing_proc]
        assert closed_jobs == ["fake-job"]
        assert eng_fail._server_proc is None

        # Premature process exit during readiness poll also cleans up
        terminated.clear()
        closed_jobs.clear()
        dead_proc = MagicMock()
        dead_proc.pid = 71717
        dead_proc.poll.return_value = 1
        dead_proc.returncode = 1
        monkeypatch.setattr(asr_qwen3.subprocess, "Popen", lambda cmd, **kw: dead_proc)
        with pytest.raises(RuntimeError, match="exited prematurely with code 1"):
            eng_fail._spawn_llama_server("/opt/llama-server", str(dec), str(mm))
        assert terminated == [dead_proc]
        assert closed_jobs == ["fake-job"]

    def test_transformers_runtime_bf16_sdpa_apply_transcription_request_and_decode(
        self, monkeypatch, tmp_path
    ):
        hf_dir = tmp_path / "qwen3_hf"
        hf_dir.mkdir()
        (hf_dir / "config.json").write_text("{}", encoding="utf-8")
        (hf_dir / "model.safetensors").write_bytes(b"weights")

        from_pretrained_kwargs: dict = {}
        apply_calls: list[dict] = []
        decode_calls: list[dict] = []
        moved_calls: list[tuple] = []
        cuda_emptied = []

        class FakeTensor:
            def __init__(self, shape, floating=True):
                self.shape = shape
                self._floating = floating

            def is_floating_point(self):
                return self._floating

            def to(self, device=None, dtype=None):
                moved_calls.append((device, dtype, self._floating))
                return self

        class FakeSeq:
            def __init__(self, arr):
                self._arr = np.asarray(arr)
                self.shape = self._arr.shape

            def __getitem__(self, item):
                return self._arr[item]

        class FakeProcessor:
            def apply_transcription_request(self, audio, language=None):
                apply_calls.append({"len": len(audio), "language": language})
                return {
                    "input_ids": FakeTensor((1, 4), floating=False),
                    "input_features": FakeTensor((1, 80, 100), floating=True),
                }

            def decode(self, ids, return_format=None):
                decode_calls.append({"ids": np.asarray(ids).tolist(), "return_format": return_format})
                return [{"language": "Japanese", "transcription": "今日はいい天気ですね"}]

        class FakeModel:
            def to(self, device):
                self.device = device
                return self

            def eval(self):
                self.eval_called = True
                return self

            def generate(self, **kwargs):
                assert kwargs["max_new_tokens"] == 256
                return SimpleNamespace(sequences=FakeSeq([[10, 11, 12, 13, 20, 21]]))

        class _NoOpCtx:
            def __enter__(self):
                return None

            def __exit__(self, *a):
                return False

        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = "torch.bfloat16"
        fake_torch.float16 = "torch.float16"
        fake_torch.float32 = "torch.float32"
        fake_torch.inference_mode = lambda: _NoOpCtx()
        fake_torch.cuda = SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
            empty_cache=lambda: cuda_emptied.append(True),
        )

        def fake_model_from_pretrained(src, **kwargs):
            from_pretrained_kwargs.update(kwargs)
            return FakeModel()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.__version__ = "5.13.0"
        fake_transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda src: FakeProcessor())
        fake_transformers.Qwen3ASRForConditionalGeneration = SimpleNamespace(
            from_pretrained=fake_model_from_pretrained
        )

        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

        eng = asr_qwen3.Qwen3ASREngine(
            model_size="1.7b",
            model_path=str(hf_dir),
            device="cuda:0",
            language="auto",
            runtime="transformers",
        )
        assert eng.active_runtime == "transformers"
        assert from_pretrained_kwargs["dtype"] == "torch.bfloat16"
        assert from_pretrained_kwargs["attn_implementation"] == "sdpa"

        res = eng.transcribe(_speech_signal(0.6))
        assert apply_calls == [{"len": 9600, "language": None}]
        assert ("cuda:0", "torch.bfloat16", True) in moved_calls
        assert ("cuda:0", None, False) in moved_calls
        # Prompt tokens [10,11,12,13] stripped -> only generated [20,21] decoded
        assert decode_calls == [{"ids": [[20, 21]], "return_format": "parsed"}]
        assert res == {
            "text": "今日はいい天気ですね",
            "language": "ja",
            "language_name": "Japanese",
        }
        eng.close()
        assert cuda_emptied == [True]

    def test_transformers_missing_qwen3_class_raises_actionable_error(
        self, monkeypatch, tmp_path
    ):
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.__version__ = "4.49.0"

        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

        with pytest.raises(
            RuntimeError,
            match=r"Qwen3ASRForConditionalGeneration.*transformers>=5\.13\.0",
        ):
            asr_qwen3.Qwen3ASREngine(model_path=str(tmp_path), runtime="transformers")

    def test_sherpa_onnx_runtime_mocked_and_cuda_fallback(self, monkeypatch, tmp_path):
        sherpa_dir = tmp_path / "0.6b-sherpa"
        (sherpa_dir / "tokenizer").mkdir(parents=True)
        (sherpa_dir / "conv_frontend.onnx").write_bytes(b"conv")
        (sherpa_dir / "encoder.int8.onnx").write_bytes(b"enc")
        (sherpa_dir / "decoder.int8.onnx").write_bytes(b"dec")

        providers_tried: list[str] = []
        accepted: list[tuple[int, int]] = []

        class FakeStream:
            def __init__(self):
                self.result = SimpleNamespace(text="language Chinese<asr_text>你好呀", lang="")

            def accept_waveform(self, sr, samples):
                accepted.append((sr, len(samples)))

        class FakeRecognizer:
            def create_stream(self):
                return FakeStream()

            def decode_stream(self, stream):
                self.decoded = True

        def fake_from_qwen3_asr(
            conv_frontend, encoder, decoder, tokenizer, provider="cpu", num_threads=4, max_new_tokens=256
        ):
            providers_tried.append(provider)
            assert Path(conv_frontend).name == "conv_frontend.onnx"
            assert Path(encoder).name == "encoder.int8.onnx"
            assert Path(decoder).name == "decoder.int8.onnx"
            assert Path(tokenizer).name == "tokenizer"
            if provider == "cuda":
                raise RuntimeError("CUDA provider missing")
            return FakeRecognizer()

        fake_sherpa = types.ModuleType("sherpa_onnx")
        fake_sherpa.OfflineRecognizer = SimpleNamespace(from_qwen3_asr=fake_from_qwen3_asr)
        monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)

        eng = asr_qwen3.Qwen3ASREngine(
            model_size="0.6b",
            model_path=str(sherpa_dir),
            device="cuda:0",
            runtime="sherpa-onnx",
        )
        assert eng.active_runtime == "sherpa-onnx"
        assert providers_tried == ["cuda", "cpu"]

        # Short audio gets tail-padded to 0.5s (8000 samples) before accept_waveform
        res = eng.transcribe(_speech_signal(0.2))
        assert accepted == [(16000, 8000)]
        assert res == {
            "text": "你好呀",
            "language": "zh",
            "language_name": "Chinese",
        }
        eng.close()

    def test_asr_worker_dispatches_qwen3_asr_and_cleanup_calls_close(self, monkeypatch):
        captured: dict = {}

        class FakeQwen3:
            def __init__(self, **kwargs):
                captured["init"] = kwargs
                self.closed = False
                self.unloaded = False

            def set_language(self, lang):
                captured["set_language"] = lang

            def close(self):
                self.closed = True

            def unload(self):
                self.unloaded = True

        dll_reg_called = []
        monkeypatch.setattr(asr_qwen3, "Qwen3ASREngine", FakeQwen3)
        monkeypatch.setattr(
            asr_worker, "_register_windows_cuda_dll_dirs", lambda: dll_reg_called.append(True) or []
        )

        engine = asr_worker._load_engine(
            {
                "engine_type": "qwen3-asr",
                "qwen3_model": "1.7b",
                "model_size": ("1.7b", "llama-server"),
                "device": "cuda:0 (RTX 5060 Ti)",
                "language": "ja",
                "hub": "hf",
                "qwen3_runtime": "llama-server",
                "qwen3_server_url": "http://127.0.0.1:8081/v1",
                "qwen3_api_key": "tok-secret",
                "proxy": "none",
            }
        )
        assert isinstance(engine, FakeQwen3)
        assert dll_reg_called == [True]
        assert captured["init"] == {
            "model_size": "1.7b",
            "model_path": None,
            "device": "cuda:0",
            "language": "ja",
            "runtime": "llama-server",
            "hub": "hf",
            "server_url": "http://127.0.0.1:8081/v1",
            "api_key": "tok-secret",
            "proxy": "none",
        }
        assert captured["set_language"] == "ja"

        asr_worker._cleanup_engine(engine)
        assert engine.closed is True
        assert engine.unloaded is True


# ---------------------------------------------------------------------------
# 4. model_manager: Qwen3-ASR profiles, pinned llama.cpp SHA-256 & zip-slip,
#    cache detection, require_qwen=False, downloads, and deletion
# ---------------------------------------------------------------------------


class TestModelManagerQwen3:
    def test_profiles_and_pinned_llama_cpp_constants(self):
        assert set(model_manager.QWEN3_MODEL_PROFILES.keys()) == {"0.6b", "1.7b"}
        p06 = model_manager.QWEN3_MODEL_PROFILES["0.6b"]
        p17 = model_manager.QWEN3_MODEL_PROFILES["1.7b"]

        assert p06["gguf_repo"] == "ggml-org/Qwen3-ASR-0.6B-GGUF"
        assert p06["gguf_model"] == "Qwen3-ASR-0.6B-Q8_0.gguf"
        assert p06["gguf_mmproj"] == "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"
        assert p06["hf_id"] == "Qwen/Qwen3-ASR-0.6B-hf"

        assert p17["gguf_repo"] == "ggml-org/Qwen3-ASR-1.7B-GGUF"
        assert p17["gguf_model"] == "Qwen3-ASR-1.7B-Q8_0.gguf"
        assert p17["gguf_mmproj"] == "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf"
        assert p17["hf_id"] == "Qwen/Qwen3-ASR-1.7B-hf"

        assert model_manager.LLAMA_CPP_RELEASE_TAG == "b11985"
        assert (
            model_manager.LLAMA_CPP_WIN_VULKAN_URL
            == "https://github.com/ggml-org/llama.cpp/releases/download/b11985/"
            "llama-b11985-bin-win-vulkan-x64.zip"
        )
        assert (
            model_manager.LLAMA_CPP_WIN_VULKAN_SHA256
            == "3aebe02c5c8f0ed7bd8a32b967413b76c8b9a6127319c4dc46103511835c08f5"
        )
        assert len(model_manager.LLAMA_CPP_WIN_VULKAN_SHA256) == 64

    def test_download_llama_server_sha256_mismatch_zip_slip_and_clean_extract(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)

        # 1. Tampered zip rejected by SHA-256 check
        tampered_zip = _build_zip_bytes([("llama-server.exe", b"tampered", None)])
        monkeypatch.setattr(
            model_manager,
            "_download_url_to_file",
            lambda url, dest, **kw: Path(dest).write_bytes(tampered_zip),
        )
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            model_manager.download_llama_server(proxy="none")
        assert model_manager.get_llama_server_path() is None
        assert not list(tmp_path.rglob("*.tmp"))

        # 2. Zip-slip traversal (../evil.exe) blocked even with matching SHA-256
        evil_zip = _build_zip_bytes(
            [
                ("../evil.exe", b"pwned", None),
                ("llama-server.exe", b"exe", None),
            ]
        )
        evil_sha = hashlib.sha256(evil_zip).hexdigest()
        monkeypatch.setattr(model_manager, "LLAMA_CPP_WIN_VULKAN_SHA256", evil_sha)
        monkeypatch.setattr(
            model_manager,
            "_download_url_to_file",
            lambda url, dest, **kw: Path(dest).write_bytes(evil_zip),
        )
        with pytest.raises(RuntimeError, match="Zip-slip blocked"):
            model_manager.download_llama_server(proxy="none")
        assert not (tmp_path / "evil.exe").exists()
        assert not (tmp_path.parent / "evil.exe").exists()

        # 3. Symlink entry blocked
        symlink_zip = _build_zip_bytes(
            [
                ("link.dll", b"/etc/passwd", stat.S_IFLNK | 0o777),
                ("llama-server.exe", b"exe", None),
            ]
        )
        monkeypatch.setattr(
            model_manager,
            "LLAMA_CPP_WIN_VULKAN_SHA256",
            hashlib.sha256(symlink_zip).hexdigest(),
        )
        monkeypatch.setattr(
            model_manager,
            "_download_url_to_file",
            lambda url, dest, **kw: Path(dest).write_bytes(symlink_zip),
        )
        with pytest.raises(RuntimeError, match="symlink"):
            model_manager.download_llama_server(proxy="none")

        # 4. Clean zip extracts cleanly into MODELS_DIR/llama-cpp
        good_zip = _build_zip_bytes(
            [
                ("llama-b11985/llama-server.exe", b"MZ-valid-exe", 0o100755),
                ("llama-b11985/ggml-vulkan.dll", b"vulkan-dll", 0o100644),
            ]
        )
        good_sha = hashlib.sha256(good_zip).hexdigest()
        monkeypatch.setattr(model_manager, "LLAMA_CPP_WIN_VULKAN_SHA256", good_sha)
        monkeypatch.setattr(
            model_manager,
            "_download_url_to_file",
            lambda url, dest, **kw: Path(dest).write_bytes(good_zip),
        )
        progress: list[tuple] = []
        exe = model_manager.download_llama_server(
            proxy="none", progress_cb=lambda msg, frac: progress.append((msg, frac))
        )
        assert Path(exe).is_file()
        assert Path(exe).parent == tmp_path / "llama-cpp"
        assert (tmp_path / "llama-cpp" / "ggml-vulkan.dll").is_file()
        assert model_manager.get_llama_server_path() == exe
        assert progress[0][1] == 0.0 and progress[-1][1] == 1.0
        assert not list(tmp_path.glob(".llama-cpp-*"))

    def test_qwen3_cache_detection_require_qwen_false_and_deletion(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
        monkeypatch.setattr(model_manager, "is_silero_cached", lambda: True)

        assert model_manager.is_asr_cached("qwen3-asr", ("0.6b", "auto"), "hf") is False
        assert model_manager.get_qwen3_gguf_paths("0.6b") is None
        assert model_manager.get_qwen3_hf_dir("0.6b") is None

        # Missing models report exact types for GGUF and HF variants
        m_gguf = model_manager.get_missing_models("qwen3-asr", ("0.6b", "auto"), "hf")
        assert len(m_gguf) == 1
        assert m_gguf[0]["type"] == "qwen3-asr-0.6b-gguf"
        assert m_gguf[0]["model_size"] == "0.6b"
        assert m_gguf[0]["variant"] == "gguf"

        m_hf = model_manager.get_missing_models("qwen3-asr", ("1.7b", "transformers"), "hf")
        assert len(m_hf) == 1
        assert m_hf[0]["type"] == "qwen3-asr-1.7b-hf"
        assert m_hf[0]["model_size"] == "1.7b"
        assert m_hf[0]["variant"] == "transformers"

        # 1. GGUF pair requires BOTH model and mmproj
        gguf_dir = tmp_path / "qwen3-asr" / "0.6b-gguf"
        gguf_dir.mkdir(parents=True)
        dec = gguf_dir / "Qwen3-ASR-0.6B-Q8_0.gguf"
        mm = gguf_dir / "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"
        dec.write_bytes(b"decoder-bytes")
        assert model_manager.get_qwen3_gguf_paths("0.6b") is None  # missing mmproj!
        mm.write_bytes(b"mmproj-bytes")
        assert model_manager.get_qwen3_gguf_paths("0.6b") == (str(dec), str(mm))
        assert model_manager.is_asr_cached("qwen3-asr", ("0.6b", "llama-server"), "hf") is True
        assert model_manager.is_asr_cached("qwen3-asr", ("0.6b", "transformers"), "hf") is False
        assert model_manager.is_asr_cached("qwen3-asr", ("1.7b", "auto"), "hf") is False

        # 2. HF -hf checkpoint WITHOUT embedded Qwen3-0.6B/ subdir MUST be accepted (require_qwen=False)
        hf_snap = (
            tmp_path
            / "huggingface"
            / "hub"
            / "models--Qwen--Qwen3-ASR-0.6B-hf"
            / "snapshots"
            / "rev1"
        )
        hf_snap.mkdir(parents=True)
        (hf_snap / "config.json").write_text('{"model_type": "qwen3_asr"}', encoding="utf-8")
        (hf_snap / "model.safetensors").write_bytes(b"safetensors-data")
        assert not (hf_snap / "Qwen3-0.6B").exists()

        # Spy on _hf_valid_snapshot to prove require_qwen=False is explicitly passed
        orig_hf_valid = model_manager._hf_valid_snapshot
        seen_require_qwen: list[object] = []

        def spy_hf_valid(*args, **kwargs):
            seen_require_qwen.append(kwargs.get("require_qwen"))
            return orig_hf_valid(*args, **kwargs)

        monkeypatch.setattr(model_manager, "_hf_valid_snapshot", spy_hf_valid)
        assert model_manager.get_qwen3_hf_dir("0.6b", hub="hf") == str(hf_snap)
        assert seen_require_qwen == [False]
        assert model_manager.is_asr_cached("qwen3-asr", ("0.6b", "transformers"), "hf") is True

        # 3. 1.7B ModelScope checkpoint & sherpa-onnx dir
        ms_dir = tmp_path / "modelscope" / "Qwen" / "Qwen3-ASR-1.7B-hf"
        ms_dir.mkdir(parents=True)
        (ms_dir / "config.json").write_text("{}", encoding="utf-8")
        (ms_dir / "model.safetensors").write_bytes(b"ms-weights")
        assert model_manager.get_qwen3_hf_dir("1.7b", hub="ms") == str(ms_dir)
        assert model_manager.is_asr_cached("qwen3-asr", ("1.7b", "transformers"), "ms") is True

        sherpa_dir = tmp_path / "qwen3-asr" / "0.6b-sherpa"
        (sherpa_dir / "tokenizer").mkdir(parents=True)
        (sherpa_dir / "conv_frontend.onnx").write_bytes(b"c")
        (sherpa_dir / "encoder.int8.onnx").write_bytes(b"e")
        (sherpa_dir / "decoder.int8.onnx").write_bytes(b"d")
        assert model_manager.get_qwen3_sherpa_dir("0.6b") == str(sherpa_dir)
        assert model_manager.get_qwen3_sherpa_dir("1.7b") is None

        # 4. get_cached_models & delete_cached_model("qwen3-asr")
        names = {item["name"] for item in model_manager.get_cached_models()}
        assert "Qwen3-ASR 0.6B (GGUF)" in names
        assert "Qwen3-ASR 0.6B (HuggingFace)" in names
        assert "Qwen3-ASR 1.7B (ModelScope)" in names
        assert "Qwen3-ASR 0.6B (sherpa-onnx)" in names

        assert model_manager.delete_cached_model("qwen3-asr") is True
        assert model_manager.is_asr_cached("qwen3-asr", ("0.6b", "auto"), "hf") is False
        assert model_manager.is_asr_cached("qwen3-asr", ("1.7b", "auto"), "ms") is False
        assert not (tmp_path / "qwen3-asr").exists()

    def test_download_qwen3_mocked_gguf_hf_and_modelscope(self, monkeypatch, tmp_path):
        monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
        calls: list[tuple] = []
        progress: list[tuple] = []

        fake_hf = types.ModuleType("huggingface_hub")

        def fake_hf_hub_download(**kwargs):
            calls.append(("hf_hub_download", kwargs))
            p = Path(kwargs["local_dir"]) / kwargs["filename"]
            p.write_bytes(b"gguf")
            return str(p)

        def fake_hf_snapshot(**kwargs):
            calls.append(("hf_snapshot", kwargs))
            return str(Path(kwargs["cache_dir"]) / "hf_snap")

        fake_hf.hf_hub_download = fake_hf_hub_download
        fake_hf.snapshot_download = fake_hf_snapshot

        fake_ms = types.ModuleType("modelscope")

        def fake_ms_snapshot(**kwargs):
            calls.append(("ms_snapshot", kwargs))
            return str(Path(kwargs["cache_dir"]) / "ms_snap")

        fake_ms.snapshot_download = fake_ms_snapshot

        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
        monkeypatch.setitem(sys.modules, "modelscope", fake_ms)

        # 1. GGUF download fetches both decoder + mmproj and auto-downloads llama-server on Windows
        llama_dl_called = []

        class _FakeNtOs:
            name = "nt"

            def __getattr__(self, item):
                return getattr(os, item)

        monkeypatch.setattr(model_manager, "os", _FakeNtOs())
        monkeypatch.setattr(
            model_manager,
            "download_llama_server",
            lambda **kw: llama_dl_called.append(kw) or str(tmp_path / "llama-cpp" / "llama-server.exe"),
        )
        gguf_dir = model_manager.download_qwen3(
            model_size="0.6b",
            variant="gguf",
            hub="hf",
            proxy="none",
            progress_cb=lambda msg, frac: progress.append((msg, frac)),
        )
        assert Path(gguf_dir) == tmp_path / "qwen3-asr" / "0.6b-gguf"
        assert [c[1]["filename"] for c in calls if c[0] == "hf_hub_download"] == [
            "Qwen3-ASR-0.6B-Q8_0.gguf",
            "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf",
        ]
        assert len(llama_dl_called) == 1
        assert progress[0][1] == 0.0 and progress[-1][1] == 1.0
        monkeypatch.setattr(model_manager, "os", os)

        # 2. HF transformers download
        hf_out = model_manager.download_qwen3(
            model_size="1.7b", variant="transformers", hub="hf", proxy="none"
        )
        assert hf_out.endswith("hf_snap")
        assert calls[-1][0] == "hf_snapshot"
        assert calls[-1][1]["repo_id"] == "Qwen/Qwen3-ASR-1.7B-hf"
        assert calls[-1][1]["ignore_patterns"] == ["*.gguf"]

        # 3. ModelScope transformers download
        ms_out = model_manager.download_qwen3(
            model_size="1.7b", variant="hf", hub="ms", proxy="none"
        )
        assert ms_out.endswith("ms_snap")
        assert calls[-1][0] == "ms_snapshot"
        assert calls[-1][1]["model_id"] == "Qwen/Qwen3-ASR-1.7B-hf"

        # 4. Invalid model size / variant rejected
        with pytest.raises(ValueError):
            model_manager.download_qwen3(model_size="99b", variant="gguf")
        with pytest.raises(ValueError):
            model_manager.download_qwen3(model_size="0.6b", variant="bad-variant")


# ---------------------------------------------------------------------------
# 5. main.py, control_panel.py, dialogs.py, requirements.txt, config.yaml, i18n
# ---------------------------------------------------------------------------


class TestQwen3IntegrationAndHygiene:
    def test_requirements_and_source_hygiene(self):
        req_text = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        assert "qwen-asr" not in req_text
        assert "onnxruntime-directml" not in req_text

        py_files = list(ROOT.glob("*.py")) + list((ROOT / "funasr_nano").glob("*.py"))
        for py in py_files:
            text = py.read_text(encoding="utf-8")
            assert "KMP_DUPLICATE_LIB_OK" not in text, (
                f"Forbidden KMP_DUPLICATE_LIB_OK found in {py.name}"
            )

    def test_config_yaml_and_i18n_qwen3_parity(self):
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        assert cfg["asr"]["qwen3_model"] == "0.6b"
        assert cfg["asr"]["qwen3_runtime"] == "auto"
        assert cfg["asr"]["qwen3_server_url"] == "http://127.0.0.1:8081/v1"
        assert cfg["asr"]["qwen3_api_key"] == ""

        en = yaml.safe_load((ROOT / "i18n" / "en.yaml").read_text(encoding="utf-8"))
        zh = yaml.safe_load((ROOT / "i18n" / "zh.yaml").read_text(encoding="utf-8"))
        assert set(en.keys()) == set(zh.keys())

        expected_qwen3_keys = {
            "asr_engine_qwen3",
            "qwen3_group",
            "qwen3_model",
            "qwen3_model_06b",
            "qwen3_model_17b",
            "qwen3_runtime",
            "qwen3_runtime_auto",
            "qwen3_server_url",
            "qwen3_api_key",
            "qwen3_download_gguf",
            "qwen3_download_hf",
            "qwen3_hint",
            "qwen3_cache_ready",
            "qwen3_cache_missing",
        }
        assert expected_qwen3_keys <= set(en.keys())
        assert expected_qwen3_keys <= set(zh.keys())

        placeholder_re = re.compile(r"\{([a-zA-Z0-9_]+)(?:[^}]*)\}")
        for key in expected_qwen3_keys:
            assert set(placeholder_re.findall(str(en[key]))) == set(
                placeholder_re.findall(str(zh[key]))
            )
        assert "{variants}" in en["qwen3_cache_ready"]
        assert "{variants}" in zh["qwen3_cache_ready"]

    def test_dialogs_download_worker_explicit_qwen3_branches(self, monkeypatch):
        dialogs_mod = _load_dialogs_stubbed(monkeypatch)
        dl_calls: list[dict] = []

        def fake_download_qwen3(**kwargs):
            dl_calls.append(kwargs)
            cb = kwargs.get("progress_cb")
            if callable(cb):
                cb("Downloading test...", 0.5)
            return "/tmp/fake"

        monkeypatch.setattr(model_manager, "download_qwen3", fake_download_qwen3)

        cases = [
            ({"type": "qwen3-gguf", "model_size": "0.6b"}, "0.6b", "gguf"),
            ({"type": "qwen3-gguf", "model_size": "1.7b"}, "1.7b", "gguf"),
            ({"type": "qwen3-hf", "model_size": "0.6b"}, "0.6b", "transformers"),
            ({"type": "qwen3-transformers", "model_size": "1.7b"}, "1.7b", "transformers"),
            ({"type": "qwen3-asr", "model_size": "0.6b", "variant": "gguf"}, "0.6b", "gguf"),
            ({"type": "qwen3-asr-0.6b-gguf", "model_size": "0.6b", "variant": "gguf"}, "0.6b", "gguf"),
            ({"type": "qwen3-asr-1.7b-hf", "model_size": "1.7b", "variant": "transformers"}, "1.7b", "transformers"),
            ({"type": "qwen3-asr-1.7b-hf"}, "1.7b", "transformers"),
            ({"type": "qwen3-asr-1.7b-gguf"}, "1.7b", "gguf"),
        ]

        for item, expected_size, expected_variant in cases:
            dl_calls.clear()
            emitted: list[str] = []
            dlg = dialogs_mod.ModelDownloadDialog.__new__(dialogs_mod.ModelDownloadDialog)
            dlg._missing = [item]
            dlg._hub = "hf"
            dlg._proxy = "none"
            dlg._error = None
            dlg._log_signal = SimpleNamespace(emit=emitted.append)

            dlg._download_worker()
            assert dlg._error is None
            assert len(dl_calls) == 1, f"Silent no-op for item={item!r}"
            assert dl_calls[0]["model_size"] == expected_size
            assert dl_calls[0]["variant"] == expected_variant
            assert dl_calls[0]["hub"] == "hf"
            assert dl_calls[0]["proxy"] == "none"
            assert callable(dl_calls[0]["progress_cb"])
            assert any("50%" in line for line in emitted)

    def test_control_panel_modal_download_and_qwen3_api_key_redaction(
        self, monkeypatch, caplog
    ):
        panel_mod = _load_control_panel_stubbed(monkeypatch)
        panel_src = (ROOT / "control_panel.py").read_text(encoding="utf-8")

        # Verify _download_qwen3 opens ModelDownloadDialog modally (dlg.exec()) and redacts qwen3_api_key
        tree = ast.parse(panel_src)
        dl_fn = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_download_qwen3"
        )
        dl_src = ast.get_source_segment(panel_src, dl_fn)
        assert "dlg.exec()" in dl_src
        assert "dlg.show(" not in dl_src

        # Execute _download_qwen3 directly with stubbed widgets to prove modal exec(),
        # button enable/disable lifecycle, and re-entrancy guard.
        exec_calls: list[dict] = []

        class FakeButton:
            def __init__(self):
                self.enabled_history: list[bool] = []

            def setEnabled(self, val: bool):
                self.enabled_history.append(val)

        class FakeDownloadDialog:
            def __init__(self, missing, hub="ms", proxy="system", parent=None):
                self.missing = missing
                self.hub = hub
                self.proxy = proxy
                self._visible = False

            def isVisible(self):
                return self._visible

            def exec(self):
                exec_calls.append({"missing": self.missing, "hub": self.hub, "proxy": self.proxy})
                return panel_mod.QDialog.DialogCode.Accepted

        monkeypatch.setattr(panel_mod, "ModelDownloadDialog", FakeDownloadDialog)

        panel = panel_mod.ControlPanel.__new__(panel_mod.ControlPanel)
        panel._settings_lock = threading.RLock()
        panel._qwen3_dl_dlg = None
        panel._current_settings = {"hub": "hf", "download_proxy": "none"}
        panel._qwen3_dl_gguf_btn = FakeButton()
        panel._qwen3_dl_hf_btn = FakeButton()
        panel._selected_qwen3_model = lambda: "1.7b"
        panel._selected_asr_engine = lambda: "qwen3-asr"
        status_updates = []
        auto_saves = []
        panel._update_qwen3_cache_status = lambda: status_updates.append(True)
        panel._auto_save = lambda: auto_saves.append(True)

        panel._download_qwen3("gguf")
        assert len(exec_calls) == 1
        assert exec_calls[0]["missing"][0]["type"] == "qwen3-gguf"
        assert exec_calls[0]["missing"][0]["model_size"] == "1.7b"
        assert panel._qwen3_dl_gguf_btn.enabled_history == [False, True]
        assert panel._qwen3_dl_hf_btn.enabled_history == [False, True]
        assert panel._qwen3_dl_dlg is None
        assert status_updates == [True]
        assert auto_saves == [True]

        # Execute _apply_settings and verify qwen3_api_key is saved internally but scrubbed from log
        secret_key = "sk-qwen3-super-secret-value"
        emitted_settings: list[dict] = []
        panel2 = panel_mod.ControlPanel.__new__(panel_mod.ControlPanel)
        panel2._settings_lock = threading.RLock()
        panel2._current_settings = {}
        panel2.settings_changed = SimpleNamespace(emit=emitted_settings.append)
        panel2._get_asr_lang_code = lambda: "auto"
        panel2._selected_asr_engine = lambda: "qwen3-asr"
        panel2._selected_funasr_model = lambda: "sensevoice-small"
        panel2._selected_qwen3_model = lambda: "1.7b"
        panel2._selected_whisper_model = lambda: "medium"
        panel2._get_openai_asr_proxy = lambda: "none"
        panel2._qwen3_runtime_combo = SimpleNamespace(currentData=lambda: "llama-server")
        panel2._qwen3_server_url_edit = SimpleNamespace(text=lambda: "http://127.0.0.1:8081/v1")
        panel2._qwen3_api_key_edit = SimpleNamespace(text=lambda: secret_key)
        panel2._asr_device = SimpleNamespace(currentText=lambda: "cuda:0 (RTX 5060 Ti)")
        panel2._audio_device = SimpleNamespace(currentIndex=lambda: 1, currentText=lambda: "Default")
        panel2._mic_device = SimpleNamespace(currentIndex=lambda: 0, currentText=lambda: "Disabled")
        panel2._hub_combo = SimpleNamespace(currentIndex=lambda: 1)
        panel2._sensevoice_pad_seconds = SimpleNamespace(value=lambda: 0.5)
        panel2._whisper_pad_seconds = SimpleNamespace(value=lambda: 0.5)
        panel2._prompt_edit = SimpleNamespace(toPlainText=lambda: "")
        panel2._timeout_spin = SimpleNamespace(value=lambda: 10)

        with caplog.at_level(logging.INFO, logger="LiveTranslate.Panel"):
            panel2._apply_settings()

        assert panel2._current_settings["qwen3_api_key"] == secret_key
        assert panel2._current_settings["qwen3_model"] == "1.7b"
        assert panel2._current_settings["qwen3_runtime"] == "llama-server"
        assert emitted_settings and emitted_settings[0]["qwen3_api_key"] == secret_key
        logged_text = "\n".join(r.getMessage() for r in caplog.records)
        assert secret_key not in logged_text
        assert "qwen3_api_key" not in logged_text

    def test_main_loopback_probe_skip_download_config_and_redaction(self, monkeypatch):
        main_mod = _load_main_stubbed(monkeypatch)

        # 1. _is_qwen3_server_reachable bypasses proxy on loopback at 0.5s timeout
        probe_calls: list[dict] = []

        def fake_probe(url, proxy="none", timeout=2.0, paths=("/ready", "/health")):
            probe_calls.append(
                {"url": url, "proxy": proxy, "timeout": timeout, "paths": paths}
            )
            return True

        monkeypatch.setattr(asr_process_utils, "probe_server_health", fake_probe)

        assert (
            main_mod._is_qwen3_server_reachable(
                "http://127.0.0.1:8081/v1", proxy="http://127.0.0.1:7890"
            )
            is True
        )
        assert probe_calls[-1] == {
            "url": "http://127.0.0.1:8081/v1",
            "proxy": "none",
            "timeout": 0.5,
            "paths": ("/health", "/ready"),
        }

        # Non-loopback forwards proxy and uses 1.5s timeout
        assert (
            main_mod._is_qwen3_server_reachable(
                "http://192.168.1.9:8081/v1", proxy="http://proxy:8080"
            )
            is True
        )
        assert probe_calls[-1] == {
            "url": "http://192.168.1.9:8081/v1",
            "proxy": "http://proxy:8080",
            "timeout": 1.5,
            "paths": ("/health", "/ready"),
        }
        assert main_mod._is_qwen3_server_reachable("") is False

        # 2. _should_skip_qwen3_download logic
        assert main_mod._should_skip_qwen3_download("sherpa-onnx", "") is True
        assert (
            main_mod._should_skip_qwen3_download(
                "llama-server", "http://192.168.1.9:8081/v1"
            )
            is True
        )
        monkeypatch.setattr(main_mod, "_is_qwen3_server_reachable", lambda url, proxy="none": False)
        assert (
            main_mod._should_skip_qwen3_download("llama-server", "http://127.0.0.1:8081/v1")
            is False
        )
        assert (
            main_mod._should_skip_qwen3_download("auto", "http://127.0.0.1:8081/v1")
            is False
        )
        assert (
            main_mod._should_skip_qwen3_download("transformers", "http://127.0.0.1:8081/v1")
            is False
        )
        monkeypatch.setattr(main_mod, "_is_qwen3_server_reachable", lambda url, proxy="none": True)
        assert (
            main_mod._should_skip_qwen3_download("auto", "http://127.0.0.1:8081/v1")
            is True
        )

        # 3. _redact_settings_for_log redacts qwen3_api_key and all other API key fields
        redacted = main_mod._redact_settings_for_log(
            {
                "asr_engine": "qwen3-asr",
                "qwen3_api_key": "qwen3-secret-token",
                "nemotron_api_key": "nemo-secret",
                "openai_asr_api_key": "oai-secret",
                "api_key": "",
                "models": [{"name": "m1", "api_key": "llm-secret"}],
            }
        )
        assert redacted["qwen3_api_key"] == "***"
        assert redacted["nemotron_api_key"] == "***"
        assert redacted["openai_asr_api_key"] == "***"
        assert redacted["api_key"] == ""
        assert redacted["models"][0]["api_key"] == "***"

        # 4. LiveTranslateApp qwen3-asr config, signature, and device label
        app = main_mod.LiveTranslateApp.__new__(main_mod.LiveTranslateApp)
        app._config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        app._panel = None
        app._settings_snapshot = {}
        app._snapshot_lock = threading.Lock()
        cfg_06 = app._build_asr_config(
            "qwen3-asr",
            settings={
                "asr_engine": "qwen3-asr",
                "qwen3_model": "0.6b",
                "qwen3_runtime": "llama-server",
                "qwen3_server_url": "http://127.0.0.1:8081/v1",
                "qwen3_api_key": "sec",
                "asr_device": "cuda:0",
                "hub": "hf",
                "download_proxy": "none",
            },
        )
        cfg_17 = app._build_asr_config(
            "qwen3-asr",
            settings={
                "asr_engine": "qwen3-asr",
                "qwen3_model": "1.7b",
                "qwen3_runtime": "llama-server",
                "qwen3_server_url": "http://127.0.0.1:8081/v1",
                "qwen3_api_key": "sec",
                "asr_device": "cuda:0",
                "hub": "hf",
                "download_proxy": "none",
            },
        )
        assert cfg_06["model_size"] == ("0.6b", "llama-server")
        assert cfg_06["display_name"] == "Qwen3-ASR 0.6B"
        assert cfg_17["model_size"] == ("1.7b", "llama-server")
        assert cfg_17["display_name"] == "Qwen3-ASR 1.7B"
        assert main_mod.LiveTranslateApp._asr_config_changed(cfg_06, cfg_17) is True
        assert (
            main_mod.LiveTranslateApp._format_asr_device_label("qwen3-asr", cfg_06)
            == "cuda:0 / llama-server"
        )
        assert {"qwen3_model", "qwen3_runtime", "qwen3_server_url", "qwen3_api_key"} <= set(
            main_mod._ASR_RELOAD_KEYS
        )



# ---------------------------------------------------------------------------
# 6. Qwen3-ASR adversarial pre-release review regression tests
# ---------------------------------------------------------------------------


class TestQwen3AdversarialRegressions:
    def test_spawn_llama_server_bounds_ctx_parallel_and_cpu_mmproj_offload(
        self, monkeypatch, tmp_path
    ):
        exe = tmp_path / "llama-server"
        dec = tmp_path / "Qwen3-ASR-1.7B-Q8_0.gguf"
        mmp = tmp_path / "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf"
        for p in (exe, dec, mmp):
            p.write_bytes(b"stub")

        launched_cmds: list[list[str]] = []

        def fake_popen(cmd, **kw):
            launched_cmds.append(list(cmd))
            proc = MagicMock()
            proc.pid = 55555
            proc.poll.return_value = None
            return proc

        monkeypatch.setattr(asr_qwen3.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(asr_qwen3, "_probe_qwen3_server", lambda *a, **kw: True)
        monkeypatch.setattr(asr_qwen3, "make_openai_client", lambda *a, **kw: MagicMock())
        monkeypatch.setattr(asr_qwen3, "_terminate_process", lambda p: None)

        # GPU mode: bounded single-slot KV cache (-c 4096 -np 1 -ngl 99), no --no-mmproj-offload
        eng_gpu = asr_qwen3.Qwen3ASREngine.__new__(asr_qwen3.Qwen3ASREngine)
        eng_gpu.model_size = "1.7b"
        eng_gpu.device = "cuda:0"
        eng_gpu.timeout = 5.0
        eng_gpu._server_proc = None
        eng_gpu._job_handle = None
        eng_gpu._spawn_llama_server(str(exe), str(dec), str(mmp))
        gpu_cmd = launched_cmds[-1]
        assert "-c" in gpu_cmd and gpu_cmd[gpu_cmd.index("-c") + 1] == "4096"
        assert "-np" in gpu_cmd and gpu_cmd[gpu_cmd.index("-np") + 1] == "1"
        assert "-ngl" in gpu_cmd and gpu_cmd[gpu_cmd.index("-ngl") + 1] == "99"
        assert "--no-mmproj-offload" not in gpu_cmd

        # CPU mode: -ngl 0 AND --no-mmproj-offload so audio encoder stays off GPU
        eng_cpu = asr_qwen3.Qwen3ASREngine.__new__(asr_qwen3.Qwen3ASREngine)
        eng_cpu.model_size = "0.6b"
        eng_cpu.device = "cpu"
        eng_cpu.timeout = 5.0
        eng_cpu._server_proc = None
        eng_cpu._job_handle = None
        eng_cpu._spawn_llama_server(str(exe), str(dec), str(mmp))
        cpu_cmd = launched_cmds[-1]
        assert "-c" in cpu_cmd and cpu_cmd[cpu_cmd.index("-c") + 1] == "4096"
        assert "-np" in cpu_cmd and cpu_cmd[cpu_cmd.index("-np") + 1] == "1"
        assert "-ngl" in cpu_cmd and cpu_cmd[cpu_cmd.index("-ngl") + 1] == "0"
        assert "--no-mmproj-offload" in cpu_cmd

    def test_spawn_llama_server_recovers_from_vulkan_crash_via_coopmat_and_cpu_fallback(
        self, monkeypatch, tmp_path
    ):
        import io

        exe = tmp_path / "llama-server"
        dec = tmp_path / "Qwen3-ASR-0.6B-Q8_0.gguf"
        mmp = tmp_path / "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"
        exe.write_text("", encoding="utf-8")
        dec.write_bytes(b"d")
        mmp.write_bytes(b"m")

        attempts: list[tuple[list[str], dict[str, str]]] = []

        class _CrashProc:
            pid = 8081
            returncode = 3221226505

            def __init__(self):
                self.stderr = io.BytesIO(b"ggml_vulkan: crash\n")

            def poll(self):
                return self.returncode

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return self.returncode

        class _LiveProc:
            pid = 8082
            returncode = None

            def __init__(self):
                self.stderr = io.BytesIO(b"server listening\n")

            def poll(self):
                return None

            def terminate(self):
                self.returncode = 0

            def wait(self, timeout=None):
                return 0

        def fake_popen(cmd, **kw):
            attempts.append((list(cmd), dict(kw.get("env") or {})))
            if len(attempts) <= 2:
                return _CrashProc()
            return _LiveProc()

        monkeypatch.setattr(asr_qwen3.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(asr_qwen3, "_probe_qwen3_server", lambda *a, **kw: True)
        monkeypatch.setattr(asr_qwen3, "make_openai_client", lambda *a, **kw: MagicMock())
        monkeypatch.setattr(asr_qwen3, "_terminate_process", lambda p: None)

        eng = asr_qwen3.Qwen3ASREngine.__new__(asr_qwen3.Qwen3ASREngine)
        eng.model_size = "0.6b"
        eng.device = "cuda:0"
        eng.timeout = 5.0
        eng._server_proc = None
        eng._job_handle = None
        eng._spawn_llama_server(str(exe), str(dec), str(mmp))

        assert len(attempts) == 3
        assert attempts[1][1].get("GGML_VK_DISABLE_COOPMAT") == "1"
        assert attempts[1][1].get("GGML_VK_DISABLE_COOPMAT2") == "1"
        assert attempts[2][0][attempts[2][0].index("-ngl") + 1] == "0"
        assert "--no-mmproj-offload" in attempts[2][0]
        assert eng.device == "cpu"

    def test_parse_qwen3_output_preserves_english_sentences_starting_with_language(self):
        assert asr_audio_utils.parse_qwen3_asr_output(
            "Language it is amazing", "language English"
        ) == ("Language it is amazing", "en")
        assert asr_audio_utils.parse_qwen3_asr_output(
            "Language no longer matters", "language English"
        ) == ("Language no longer matters", "en")
        assert asr_audio_utils.parse_qwen3_asr_output(
            "language English<asr_text>Language he spoke", ""
        ) == ("Language he spoke", "en")
        assert asr_audio_utils.parse_qwen3_asr_output(
            "Language it works without reasoning", ""
        ) == ("Language it works without reasoning", "")
        # Canonical fallback still works when neither <asr_text> nor reasoning exists
        assert asr_audio_utils.parse_qwen3_asr_output("language Japanese こんにちは", "") == (
            "こんにちは",
            "ja",
        )

    def test_find_sherpa_dir_does_not_cross_fallback_between_06b_and_17b(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
        monkeypatch.setattr(asr_qwen3, "_get_cache_dir", lambda: tmp_path)

        d06 = tmp_path / "qwen3-asr" / "0.6b-sherpa"
        (d06 / "tokenizer").mkdir(parents=True)
        for fname in ("conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx"):
            (d06 / fname).write_bytes(b"onnx")

        assert asr_qwen3._find_sherpa_dir("0.6b") == str(d06)
        assert asr_qwen3._find_sherpa_dir("1.7b") is None

    def test_windows_is_asr_cached_qwen3_gguf_requires_llama_server_binary(
        self, monkeypatch, tmp_path
    ):
        import shutil

        monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
        monkeypatch.setattr(model_manager.os, "name", "nt")
        monkeypatch.setattr(shutil, "which", lambda name: None)

        gguf_dir = tmp_path / "qwen3-asr" / "0.6b-gguf"
        gguf_dir.mkdir(parents=True)
        (gguf_dir / "Qwen3-ASR-0.6B-Q8_0.gguf").write_bytes(b"a" * 2048)
        (gguf_dir / "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf").write_bytes(b"b" * 2048)

        # Missing llama-server.exe on Windows -> NOT cached
        assert model_manager.is_asr_cached("qwen3-asr", ("0.6b", "llama-server"), "hf") is False
        assert model_manager.is_asr_cached("qwen3-asr", ("0.6b", "auto"), "hf") is False

        # Once llama-server.exe exists in MODELS_DIR/llama-cpp -> cached
        llama_dir = tmp_path / "llama-cpp"
        llama_dir.mkdir(parents=True)
        (llama_dir / "llama-server.exe").write_bytes(b"MZ")
        assert model_manager.is_asr_cached("qwen3-asr", ("0.6b", "llama-server"), "hf") is True
        assert model_manager.is_asr_cached("qwen3-asr", ("0.6b", "auto"), "hf") is True

    def test_control_panel_download_stops_save_timer_and_uses_live_hub(self):
        panel_src = (ROOT / "control_panel.py").read_text(encoding="utf-8")
        assert "def _live_download_hub_and_proxy(" in panel_src
        assert "self._save_timer.stop()" in panel_src
        assert 'if is_asr_cached("qwen3-asr", (size, runtime), hub):' in panel_src
