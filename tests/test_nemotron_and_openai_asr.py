"""Comprehensive unit tests for Nemotron 3.5 ASR, OpenAI-format ASR/LLM APIs,
Whisper large-v3-turbo, model_manager extensions, workflows, and i18n parity.
"""

from __future__ import annotations

import ast
import io
import re
import sys
import types
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest
import yaml
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
)

import asr_audio_utils
import asr_nemotron
import asr_openai
import asr_worker
import model_manager
import translator
from asr_client import ASRWorkerError, ASRWorkerExited, ASRWorkerTimeout

ROOT = Path(__file__).resolve().parent.parent


def _make_httpx_response(status_code: int, url: str = "https://api.example.com/v1/audio/transcriptions"):
    req = httpx.Request("POST", url)
    return httpx.Response(status_code, request=req)


def _speech_signal(seconds: float = 0.5, sample_rate: int = 16000, amp: float = 0.25) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(sample_rate * seconds), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. asr_audio_utils
# ---------------------------------------------------------------------------


class TestAsrAudioUtils:
    def test_encode_wav_pcm16_mono_header_and_samples(self):
        audio = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
        wav_bytes = asr_audio_utils.encode_wav_pcm16(audio, sample_rate=16000)

        assert wav_bytes[:4] == b"RIFF"
        assert wav_bytes[8:12] == b"WAVE"
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000
            assert wf.getnframes() == len(audio)
            pcm = np.frombuffer(wf.readframes(len(audio)), dtype="<i2")

        assert pcm[0] == 0
        assert abs(int(pcm[1]) - 16384) <= 1
        assert abs(int(pcm[2]) + 16384) <= 1
        assert pcm[3] == 32767
        assert pcm[4] == -32767

    def test_encode_wav_pcm16_stereo_downmix_both_layouts(self):
        # (samples, channels): left=1.0, right=0.0 -> mono=0.5
        stereo_last = np.column_stack(
            [np.ones(160, dtype=np.float32), np.zeros(160, dtype=np.float32)]
        )
        wav_last = asr_audio_utils.encode_wav_pcm16(stereo_last, sample_rate=16000)
        with wave.open(io.BytesIO(wav_last), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getnframes() == 160
            pcm_last = np.frombuffer(wf.readframes(160), dtype="<i2")
        assert abs(int(pcm_last[0]) - 16384) <= 1

        # (channels, samples): channel-first
        stereo_first = stereo_last.T
        wav_first = asr_audio_utils.encode_wav_pcm16(stereo_first, sample_rate=16000)
        with wave.open(io.BytesIO(wav_first), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getnframes() == 160
            pcm_first = np.frombuffer(wf.readframes(160), dtype="<i2")
        assert np.array_equal(pcm_last, pcm_first)

    def test_encode_wav_pcm16_clips_out_of_range_and_non_finite(self):
        audio = np.array([2.5, -3.0, np.nan, np.inf, -np.inf], dtype=np.float32)
        wav_bytes = asr_audio_utils.encode_wav_pcm16(audio, sample_rate=16000)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(5), dtype="<i2")
        assert list(pcm) == [32767, -32767, 0, 32767, -32767]

    def test_encode_wav_pcm16_int16_empty_and_invalid_sr(self):
        int16_in = np.array([-32768, 0, 32767], dtype=np.int16)
        with wave.open(io.BytesIO(asr_audio_utils.encode_wav_pcm16(int16_in)), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(3), dtype="<i2")
        assert list(pcm) == [-32768, 0, 32767]

        empty_wav = asr_audio_utils.encode_wav_pcm16(np.array([], dtype=np.float32))
        with wave.open(io.BytesIO(empty_wav), "rb") as wf:
            assert wf.getnframes() == 0

        with pytest.raises(ValueError):
            asr_audio_utils.encode_wav_pcm16(np.zeros(10, dtype=np.float32), sample_rate=0)

    def test_audio_rms(self):
        assert asr_audio_utils.audio_rms(np.array([], dtype=np.float32)) == 0.0
        assert asr_audio_utils.audio_rms(np.zeros(100, dtype=np.float32)) == 0.0
        assert asr_audio_utils.audio_rms(np.full(100, 0.5, dtype=np.float32)) == pytest.approx(0.5)
        assert asr_audio_utils.audio_rms(np.array([np.nan, np.inf], dtype=np.float32)) == 0.0

    @pytest.mark.parametrize(
        ("lang", "expected"),
        [
            ("zh-TW", "zh-CN"),
            ("zh-Hant", "zh-CN"),
            ("zh_HK", "zh-CN"),
            ("zh", "zh-CN"),
            ("ja", "ja-JP"),
            ("en", "en-US"),
            ("ko", "ko-KR"),
            ("pt-br", "pt-BR"),
            ("auto", "auto"),
            ("", "auto"),
            (None, "auto"),
            ("unknown-xyz", "auto"),
        ],
    )
    def test_iso_to_nemotron_locale(self, lang, expected):
        assert asr_audio_utils.iso_to_nemotron_locale(lang) == expected

    @pytest.mark.parametrize(
        ("lang", "expected"),
        [
            ("zh-TW", "zh"),
            ("zh-Hant", "zh"),
            ("cmn", "zh"),
            ("Japanese", "ja"),
            ("English", "en"),
            ("en-US", "en"),
            ("auto", "auto"),
            (None, "auto"),
        ],
    )
    def test_normalize_iso_language(self, lang, expected):
        assert asr_audio_utils.normalize_iso_language(lang) == expected

    @pytest.mark.parametrize(
        ("raw", "expected_text", "expected_lang"),
        [
            ("Hello <en-US>", "Hello", "en"),
            ("こんにちは <ja-JP>", "こんにちは", "ja"),
            ("<zh-CN> 今天天气不错", "今天天气不错", "zh"),
            ("Hello  <en-US>  world", "Hello world", "en"),
            ("No tag here", "No tag here", ""),
            ("", "", ""),
        ],
    )
    def test_strip_nemotron_lang_tag(self, raw, expected_text, expected_lang):
        assert asr_audio_utils.strip_nemotron_lang_tag(raw) == (expected_text, expected_lang)


# ---------------------------------------------------------------------------
# 2. asr_openai
# ---------------------------------------------------------------------------


class TestOpenAIASREngine:
    def test_presets_cover_expected_providers(self):
        preset_ids = {p["id"] for p in asr_openai.OPENAI_ASR_PRESETS}
        assert {
            "openai",
            "groq",
            "siliconflow",
            "nemo-speech",
            "local-whisper",
            "custom",
        } <= preset_ids
        for p in asr_openai.OPENAI_ASR_PRESETS:
            assert {"id", "label", "api_base", "model", "requires_key", "notes"} <= set(p)

    def test_silence_rms_skips_http_call(self, monkeypatch):
        fake_client = MagicMock()
        monkeypatch.setattr(asr_openai, "make_openai_client", lambda *a, **kw: fake_client)

        eng = asr_openai.OpenAIASREngine(
            api_base="https://api.groq.com/openai/v1",
            api_key="gsk-test",
            min_rms=0.01,
        )
        eng.start()
        assert eng.is_ready is True

        # Pure silence & below threshold
        assert eng.transcribe(np.zeros(1600, dtype=np.float32)) is None
        assert eng.transcribe(np.full(1600, 0.001, dtype=np.float32)) is None
        fake_client.audio.transcriptions.create.assert_not_called()

    def test_verbose_json_language_and_no_speech_hallucination_filter(self, monkeypatch):
        fake_client = MagicMock()
        monkeypatch.setattr(asr_openai, "make_openai_client", lambda *a, **kw: fake_client)

        eng = asr_openai.OpenAIASREngine(
            api_base="https://api.groq.com/openai/v1",
            api_key="gsk-test",
            model="whisper-large-v3-turbo",
        )
        eng.start()

        # Hallucination: all segments no_speech_prob > 0.85 -> suppressed
        fake_client.audio.transcriptions.create.return_value = SimpleNamespace(
            text="Thank you for watching.",
            language="english",
            segments=[
                SimpleNamespace(no_speech_prob=0.91),
                SimpleNamespace(no_speech_prob=0.95),
            ],
        )
        assert eng.transcribe(_speech_signal()) is None

        # Real speech: at least one segment <= 0.85 -> kept with normalized language
        fake_client.audio.transcriptions.create.return_value = SimpleNamespace(
            text="おはようございます",
            language="japanese",
            segments=[SimpleNamespace(no_speech_prob=0.12)],
        )
        res = eng.transcribe(_speech_signal())
        assert res == {
            "text": "おはようございます",
            "language": "ja",
            "language_name": "Japanese",
        }

    def test_verbose_json_auto_downgrades_to_json_on_bad_request(self, monkeypatch):
        """Simulates OpenAI gpt-4o-mini-transcribe rejecting verbose_json."""
        calls: list[str] = []

        def fake_create(**kwargs):
            fmt = kwargs["response_format"]
            calls.append(fmt)
            if fmt == "verbose_json":
                raise BadRequestError(
                    "response_format 'verbose_json' is not compatible with model gpt-4o-mini-transcribe",
                    response=_make_httpx_response(400),
                    body=None,
                )
            return SimpleNamespace(text="Hello from gpt-4o-mini-transcribe")

        fake_client = MagicMock()
        fake_client.audio.transcriptions.create.side_effect = fake_create
        monkeypatch.setattr(asr_openai, "make_openai_client", lambda *a, **kw: fake_client)

        eng = asr_openai.OpenAIASREngine(
            api_base="https://api.openai.com/v1",
            api_key="sk-test",
            model="gpt-4o-mini-transcribe",
            language="en",
        )
        eng.start()

        res1 = eng.transcribe(_speech_signal())
        assert res1["text"] == "Hello from gpt-4o-mini-transcribe"
        assert res1["language"] == "en"
        assert calls == ["verbose_json", "json"]

        # Second call goes directly to 'json' without retrying verbose_json
        res2 = eng.transcribe(_speech_signal())
        assert res2["text"] == "Hello from gpt-4o-mini-transcribe"
        assert calls == ["verbose_json", "json", "json"]

    def test_nemotron_lang_tag_stripped_from_nemo_speech_endpoint(self, monkeypatch):
        fake_client = MagicMock()
        fake_client.audio.transcriptions.create.return_value = SimpleNamespace(
            text="こんにちは <ja-JP>",
            language=None,
            segments=None,
        )
        monkeypatch.setattr(asr_openai, "make_openai_client", lambda *a, **kw: fake_client)

        eng = asr_openai.OpenAIASREngine(
            api_base="http://127.0.0.1:8080/v1",
            model="nvidia/nemotron-3.5-asr-streaming-0.6b",
        )
        eng.start()
        res = eng.transcribe(_speech_signal())
        assert res == {
            "text": "こんにちは",
            "language": "ja",
            "language_name": "Japanese",
        }

    def test_error_propagation_and_shutdown_lifecycle(self, monkeypatch):
        fake_client = MagicMock()
        monkeypatch.setattr(asr_openai, "make_openai_client", lambda *a, **kw: fake_client)

        eng = asr_openai.OpenAIASREngine(api_base="https://api.openai.com/v1", api_key="bad")

        # Not started -> ASRWorkerExited
        with pytest.raises(ASRWorkerExited):
            eng.transcribe(_speech_signal())

        eng.start()

        # AuthenticationError -> non-recoverable ASRWorkerError
        fake_client.audio.transcriptions.create.side_effect = AuthenticationError(
            "Invalid API key", response=_make_httpx_response(401), body=None
        )
        with pytest.raises(ASRWorkerError) as exc_auth:
            eng.transcribe(_speech_signal())
        assert exc_auth.value.recoverable is False
        assert eng.status == "error"

        # APITimeoutError -> ASRWorkerTimeout
        fake_client.audio.transcriptions.create.side_effect = APITimeoutError(
            request=httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions")
        )
        with pytest.raises(ASRWorkerTimeout):
            eng.transcribe(_speech_signal())

        # Transient network error -> recoverable ASRWorkerError
        fake_client.audio.transcriptions.create.side_effect = APIConnectionError(
            request=httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions")
        )
        with pytest.raises(ASRWorkerError) as exc_net:
            eng.transcribe(_speech_signal())
        assert exc_net.value.recoverable is True

        # Recovery on next success restores status == "ready"
        fake_client.audio.transcriptions.create.side_effect = None
        fake_client.audio.transcriptions.create.return_value = SimpleNamespace(
            text="Recovered", language="en", segments=None
        )
        res = eng.transcribe(_speech_signal())
        assert res["text"] == "Recovered"
        assert eng.status == "ready"

        # Shutdown closes client and marks stopped
        eng.shutdown()
        assert eng.status == "stopped"
        assert eng.is_ready is False
        fake_client.close.assert_called_once()
        with pytest.raises(ASRWorkerExited):
            eng.transcribe(_speech_signal())

    def test_start_rejects_invalid_url(self):
        eng = asr_openai.OpenAIASREngine(api_base="not-a-url")
        with pytest.raises(ValueError):
            eng.start()
        assert eng.status == "error"

    def test_connection_probe_models_success_ready_fallback_and_failure(self, monkeypatch):
        # 1. Invalid URL
        ok, msg, models = asr_openai.test_openai_asr_connection("ftp://invalid")
        assert not ok and models == [] and "Invalid" in msg

        # 2. /models success
        fake_client = MagicMock()
        fake_client.models.list.return_value = SimpleNamespace(
            data=[SimpleNamespace(id="whisper-large-v3-turbo"), SimpleNamespace(id="whisper-1")]
        )
        monkeypatch.setattr(asr_openai, "make_openai_client", lambda *a, **kw: fake_client)

        ok, msg, models = asr_openai.test_openai_asr_connection(
            "https://api.groq.com/openai/v1",
            api_key="gsk-test",
            model="whisper-large-v3-turbo",
        )
        assert ok is True
        assert "whisper-large-v3-turbo" in models
        assert "available" in msg
        fake_client.close.assert_called_once()

        # 3. /models fails, falls back to /ready 200
        failing_client = MagicMock()
        failing_client.models.list.side_effect = APIStatusError(
            "Not Found", response=_make_httpx_response(404), body=None
        )
        monkeypatch.setattr(asr_openai, "make_openai_client", lambda *a, **kw: failing_client)

        probe_client = MagicMock()
        probe_client.get.side_effect = lambda url: SimpleNamespace(
            status_code=200 if url.endswith("/ready") else 404
        )
        monkeypatch.setattr(asr_openai, "_make_probe_httpx_client", lambda **kw: probe_client)

        ok, msg, models = asr_openai.test_openai_asr_connection("http://127.0.0.1:8080/v1")
        assert ok is True
        assert "/ready" in msg
        assert models == []
        probe_client.close.assert_called_once()

        # 4. /models fails and /ready + /health both fail
        dead_probe = MagicMock()
        dead_probe.get.side_effect = httpx.ConnectError("refused")
        monkeypatch.setattr(asr_openai, "_make_probe_httpx_client", lambda **kw: dead_probe)

        ok, msg, models = asr_openai.test_openai_asr_connection("http://127.0.0.1:9999/v1")
        assert ok is False
        assert models == []
        assert msg


# ---------------------------------------------------------------------------
# 3. asr_nemotron, asr_worker, asr_engine
# ---------------------------------------------------------------------------


class TestNemotronASREngine:
    def test_auto_prefers_attached_nemo_speech_and_bypasses_loopback_proxy(self, monkeypatch):
        probed_proxies: list[str] = []
        client_proxies: list[str] = []
        fake_oai = MagicMock()
        fake_oai.audio.transcriptions.create.return_value = SimpleNamespace(
            text="おはようございます <ja-JP>", language=None
        )

        def fake_probe(url, proxy="none", timeout=2.0):
            probed_proxies.append(proxy)
            return True

        def fake_make_client(api_base, api_key="", proxy="none", timeout=None, max_retries=0):
            client_proxies.append(proxy)
            return fake_oai

        monkeypatch.setattr(asr_nemotron, "_probe_nemo_speech_server", fake_probe)
        monkeypatch.setattr(asr_nemotron, "make_openai_client", fake_make_client)

        engine = asr_nemotron.NemotronASREngine(
            runtime="auto",
            language="ja",
            server_url="http://127.0.0.1:8080/v1",
            proxy="system",
        )
        assert engine.active_runtime == "nemo-speech"
        # Loopback URL bypasses ambient system proxy
        assert probed_proxies == ["none"]
        assert client_proxies == ["none"]

        res = engine.transcribe(_speech_signal())
        assert res == {
            "text": "おはようございます",
            "language": "ja",
            "language_name": "Japanese",
        }
        create_kwargs = fake_oai.audio.transcriptions.create.call_args.kwargs
        assert create_kwargs["language"] == "ja-JP"
        assert create_kwargs["model"] == asr_nemotron.NEMOTRON_MODEL_ID

        engine.close()
        fake_oai.close.assert_called_once()
        with pytest.raises(RuntimeError):
            engine.transcribe(_speech_signal())

    def test_auto_spawns_managed_nemo_speech_and_close_terminates_process(self, monkeypatch, tmp_path):
        gguf = tmp_path / asr_nemotron.NEMOTRON_GGUF_FILENAME
        gguf.write_bytes(b"gguf-data")

        probe_calls = {"n": 0}

        def fake_probe(url, proxy="none", timeout=2.0):
            probe_calls["n"] += 1
            # First call checks external server -> unreachable; second checks spawned server -> ready
            return probe_calls["n"] >= 2

        fake_proc = MagicMock()
        fake_proc.pid = 42424
        fake_proc.poll.return_value = None
        fake_oai = MagicMock()

        monkeypatch.setattr(asr_nemotron, "_probe_nemo_speech_server", fake_probe)
        monkeypatch.setattr(asr_nemotron, "_find_nemo_speech_executable", lambda: "/usr/bin/nemo-speech")
        monkeypatch.setattr(asr_nemotron, "_find_gguf_path", lambda p=None: str(gguf))
        monkeypatch.setattr(asr_nemotron, "_allocate_free_port", lambda: 18089)
        monkeypatch.setattr(asr_nemotron.subprocess, "Popen", lambda cmd, **kw: fake_proc)
        monkeypatch.setattr(asr_nemotron, "make_openai_client", lambda *a, **kw: fake_oai)

        engine = asr_nemotron.NemotronASREngine(runtime="auto")
        assert engine.active_runtime == "nemo-speech"
        assert engine._active_server_url == "http://127.0.0.1:18089/v1"

        engine.close()
        fake_proc.terminate.assert_called_once()
        fake_oai.close.assert_called_once()

    def test_transformers_runtime_lookahead_160_to_3_and_tag_extraction(self, monkeypatch, tmp_path):
        hf_dir = tmp_path / "hf_model"
        hf_dir.mkdir()
        (hf_dir / "config.json").write_text("{}", encoding="utf-8")
        (hf_dir / "model.safetensors").write_bytes(b"weights")

        lookahead_calls: list[int] = []
        processor_calls: list[dict] = []

        class FakeTensor:
            def __init__(self, data):
                self.data = data

            def is_floating_point(self):
                return True

            def to(self, device=None, dtype=None):
                return self

        class FakeProcessor:
            def set_num_lookahead_tokens(self, n):
                lookahead_calls.append(n)

            def __call__(self, audio, sampling_rate=16000, language="auto", return_tensors="pt"):
                processor_calls.append({"sampling_rate": sampling_rate, "language": language})
                return {"input_features": FakeTensor(audio)}

            def batch_decode(self, sequences, skip_special_tokens=False):
                return ["<bos> こんにちは <ja-JP>"]

        class FakeModel:
            def to(self, device):
                self.device = device
                return self

            def eval(self):
                return self

            def generate(self, **kwargs):
                return SimpleNamespace(sequences=[[1, 2, 3]])

        fake_torch = types.ModuleType("torch")
        fake_torch.float16 = "float16"
        fake_torch.float32 = "float32"
        fake_torch.cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)

        class _NoOpCtx:
            def __enter__(self):
                return None

            def __exit__(self, *a):
                return False

        fake_torch.inference_mode = lambda: _NoOpCtx()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.__version__ = "5.13.0"
        fake_transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda src: FakeProcessor())
        fake_transformers.AutoModelForRNNT = SimpleNamespace(
            from_pretrained=lambda src, **kw: FakeModel()
        )

        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

        engine = asr_nemotron.NemotronASREngine(
            model_path=str(hf_dir),
            device="cpu",
            language="auto",
            runtime="transformers",
            chunk_ms=160,
        )
        assert engine.active_runtime == "transformers"
        # 160ms maps to 3 lookahead tokens in Transformers
        assert lookahead_calls == [3]

        res = engine.transcribe(_speech_signal())
        assert processor_calls[0]["language"] == "auto"
        assert res == {
            "text": "こんにちは",
            "language": "ja",
            "language_name": "Japanese",
        }
        engine.close()

    def test_transformers_missing_automodelforrnnt_gives_actionable_error(self, monkeypatch, tmp_path):
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.__version__ = "4.49.0"

        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

        with pytest.raises(RuntimeError, match=r"transformers>=5\.13\.0"):
            asr_nemotron.NemotronASREngine(model_path=str(tmp_path), runtime="transformers")

    def test_sherpa_onnx_runtime_cuda_fallback_and_tail_padding(self, monkeypatch, tmp_path):
        sherpa_dir = tmp_path / "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms"
        sherpa_dir.mkdir()
        for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
            (sherpa_dir / fname).write_bytes(b"ok")

        accepted_lengths: list[int] = []
        providers_tried: list[str] = []

        class FakeStream:
            def __init__(self):
                self.ready_calls = 0

            def accept_waveform(self, sr, samples):
                assert sr == 16000
                accepted_lengths.append(len(samples))

            def input_finished(self):
                pass

        class FakeRecognizer:
            def create_stream(self):
                return FakeStream()

            def is_ready(self, stream):
                stream.ready_calls += 1
                return stream.ready_calls == 1

            def decode_stream(self, stream):
                pass

            def get_result(self, stream):
                return SimpleNamespace(text="Hello from sherpa <en-US>")

        def fake_from_transducer(**kwargs):
            providers_tried.append(kwargs["provider"])
            if kwargs["provider"] == "cuda":
                raise RuntimeError("CUDAExecutionProvider unavailable")
            return FakeRecognizer()

        fake_sherpa = types.ModuleType("sherpa_onnx")
        fake_sherpa.OnlineRecognizer = SimpleNamespace(from_transducer=fake_from_transducer)
        monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)

        engine = asr_nemotron.NemotronASREngine(
            model_path=str(sherpa_dir),
            device="cuda:0",
            runtime="sherpa-onnx",
        )
        assert engine.active_runtime == "sherpa-onnx"
        assert providers_tried == ["cuda", "cpu"]

        sig = _speech_signal(seconds=0.5)
        res = engine.transcribe(sig)
        assert res == {
            "text": "Hello from sherpa",
            "language": "en",
            "language_name": "English",
        }
        # Main waveform (8000) + 0.6s tail padding (9600)
        assert accepted_lengths == [len(sig), int(round(16000 * 0.6))]
        engine.close()

    def test_auto_raises_actionable_error_when_all_backends_unavailable(self, monkeypatch):
        monkeypatch.setattr(asr_nemotron, "_probe_nemo_speech_server", lambda *a, **kw: False)
        monkeypatch.setattr(asr_nemotron, "_find_nemo_speech_executable", lambda: None)
        monkeypatch.setattr(asr_nemotron, "_find_gguf_path", lambda p=None: None)
        monkeypatch.setattr(asr_nemotron, "_find_hf_dir", lambda p=None: None)
        monkeypatch.setattr(asr_nemotron, "_find_sherpa_dir", lambda p=None, chunk_ms=560: None)

        with pytest.raises(RuntimeError) as exc:
            asr_nemotron.NemotronASREngine(runtime="auto")
        msg = str(exc.value)
        assert "NeMo-Speech.cpp" in msg
        assert "sherpa-onnx" in msg
        assert "transformers>=5.13.0" in msg

    def test_asr_worker_dispatches_nemotron_and_calls_close(self, monkeypatch):
        captured: dict = {}

        class FakeNemotron:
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

        monkeypatch.setattr(asr_nemotron, "NemotronASREngine", FakeNemotron)
        monkeypatch.setattr(asr_worker, "_register_windows_cuda_dll_dirs", lambda: [])

        engine = asr_worker._load_engine(
            {
                "engine_type": "nemotron",
                "device": "cuda:0 (RTX 5060 Ti)",
                "language": "ja",
                "nemotron_runtime": "nemo-speech",
                "nemotron_chunk_ms": 320,
                "nemotron_server_url": "http://127.0.0.1:8080/v1",
                "nemotron_api_key": "secret-key",
                "proxy": "none",
            }
        )
        assert isinstance(engine, FakeNemotron)
        assert captured["init"] == {
            "model_path": None,
            "device": "cuda:0",
            "language": "ja",
            "runtime": "nemo-speech",
            "chunk_ms": 320,
            "server_url": "http://127.0.0.1:8080/v1",
            "api_key": "secret-key",
            "proxy": "none",
        }
        assert captured["set_language"] == "ja"

        asr_worker._cleanup_engine(engine)
        assert engine.closed is True
        assert engine.unloaded is True

    def test_whisper_large_v3_turbo_repo_resolution(self, monkeypatch, tmp_path):
        fake_fw = types.ModuleType("faster_whisper")
        fake_fw.WhisperModel = MagicMock()
        monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
        sys.modules.pop("asr_engine", None)
        import asr_engine

        assert (
            asr_engine.resolve_whisper_model_id("large-v3-turbo")
            == "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
        )
        assert (
            asr_engine.resolve_whisper_model_id("turbo")
            == "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
        )
        assert asr_engine.resolve_whisper_model_id("medium") == "medium"
        assert asr_engine.resolve_whisper_model_id(str(tmp_path)) == str(tmp_path)


# ---------------------------------------------------------------------------
# 4. model_manager: large-v3-turbo & Nemotron cache + downloads + cleanup
# ---------------------------------------------------------------------------


class TestModelManagerExtensions:
    def test_whisper_large_v3_turbo_mapping_and_cache(self, monkeypatch, tmp_path):
        monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
        assert "large-v3-turbo" in model_manager.WHISPER_SIZES
        assert (
            model_manager.whisper_repo_id("large-v3-turbo")
            == "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
        )
        assert not model_manager.is_asr_cached("whisper", "large-v3-turbo", "hf")

        snap = (
            tmp_path
            / "huggingface"
            / "hub"
            / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo"
            / "snapshots"
            / "abc123"
        )
        snap.mkdir(parents=True)
        (snap / "config.json").write_text("{}", encoding="utf-8")
        # Sparse file of ~900MB (> 50% of 1.62GB) so test is instant with zero disk bloat
        with open(snap / "model.bin", "wb") as fh:
            fh.truncate(900_000_000)

        assert model_manager._is_builtin_whisper_cache(snap) is True
        assert model_manager.is_asr_cached("whisper", "large-v3-turbo", "hf") is True
        assert model_manager.list_local_faster_whisper_models() == []
        entry_names = [name for name, _ in model_manager.get_cache_entries()]
        assert "Whisper large-v3-turbo" in entry_names

    def test_nemotron_cache_detection_gguf_hf_sherpa_and_cleanup(self, monkeypatch, tmp_path):
        monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
        assert model_manager.is_asr_cached("nemotron") is False
        assert model_manager.get_local_model_path("nemotron") is None

        # Missing models for transformers runtime returns nemotron-hf
        monkeypatch.setattr(model_manager, "is_silero_cached", lambda: True)
        missing_hf = model_manager.get_missing_models("nemotron", "transformers", "hf")
        assert missing_hf[0]["type"] == "nemotron-hf"

        # 1. GGUF cache
        gguf_path = tmp_path / "nemotron" / model_manager.NEMOTRON_GGUF_FILENAME
        gguf_path.parent.mkdir(parents=True)
        gguf_path.write_bytes(b"gguf-bytes-12345")
        assert model_manager.get_nemotron_gguf_path() == str(gguf_path)
        assert model_manager.is_asr_cached("nemotron") is True
        assert model_manager.is_asr_cached("nemotron", "nemo-speech") is True
        assert model_manager.is_asr_cached("nemotron", "transformers") is False
        assert model_manager.dir_size(gguf_path) == 16

        # 2. HF cache
        hf_snap = (
            tmp_path
            / "huggingface"
            / "hub"
            / "models--nvidia--nemotron-3.5-asr-streaming-0.6b"
            / "snapshots"
            / "rev1"
        )
        hf_snap.mkdir(parents=True)
        (hf_snap / "config.json").write_text("{}", encoding="utf-8")
        (hf_snap / "model.safetensors").write_bytes(b"safetensors-weights")
        assert model_manager.get_nemotron_hf_dir() == str(hf_snap)
        assert model_manager.is_asr_cached("nemotron", "transformers") is True

        # 3. sherpa-onnx cache with chunk_ms preference
        s560 = tmp_path / "nemotron" / "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms"
        s320 = tmp_path / "nemotron" / "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-320ms"
        for d in (s560, s320):
            d.mkdir(parents=True)
            for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
                (d / fname).write_bytes(b"onnx")
        assert model_manager.get_nemotron_sherpa_dir(chunk_ms=320) == str(s320)
        assert model_manager.is_asr_cached("nemotron", "sherpa-onnx") is True

        # Listing & deletion
        cached = model_manager.get_cached_models()
        names = {item["name"] for item in cached}
        assert "Nemotron 3.5 ASR (GGUF)" in names
        assert "Nemotron 3.5 ASR (HuggingFace)" in names
        assert any("sherpa-onnx" in n for n in names)

        # Refuse deleting outside MODELS_DIR
        outside = tmp_path.parent / "outside_file.txt"
        outside.write_text("keep", encoding="utf-8")
        try:
            with pytest.raises(ValueError):
                model_manager.delete_cached_model(outside)
        finally:
            outside.unlink(missing_ok=True)

        assert model_manager.delete_cached_model("nemotron") is True
        assert model_manager.is_asr_cached("nemotron") is False
        assert not (tmp_path / "nemotron").exists()

    def test_download_nemotron_mocked_hf(self, monkeypatch, tmp_path):
        monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
        calls: list[tuple] = []
        progress_events: list[tuple] = []

        fake_hf = types.ModuleType("huggingface_hub")

        def fake_hf_hub_download(**kwargs):
            calls.append(("hf_hub_download", kwargs))
            target = Path(kwargs["local_dir"]) / kwargs["filename"]
            target.write_bytes(b"gguf")
            return str(target)

        def fake_snapshot_download(**kwargs):
            calls.append(("snapshot_download", kwargs))
            return str(Path(kwargs["cache_dir"]) / "snap")

        fake_hf.hf_hub_download = fake_hf_hub_download
        fake_hf.snapshot_download = fake_snapshot_download
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

        gguf_out = model_manager.download_nemotron(
            variant="gguf",
            proxy="none",
            progress_cb=lambda msg, frac: progress_events.append((msg, frac)),
        )
        assert gguf_out.endswith(model_manager.NEMOTRON_GGUF_FILENAME)
        assert calls[0][0] == "hf_hub_download"
        assert calls[0][1]["repo_id"] == model_manager.NEMOTRON_MODEL_ID
        assert progress_events[0][1] == 0.0 and progress_events[-1][1] == 1.0

        hf_out = model_manager.download_nemotron(variant="transformers", proxy="none")
        assert hf_out.endswith("snap")
        assert calls[1][0] == "snapshot_download"
        assert calls[1][1]["ignore_patterns"] == ["*.gguf"]

        with pytest.raises(ValueError):
            model_manager.download_nemotron(variant="invalid-variant")


# ---------------------------------------------------------------------------
# 5. translator: OPENAI_LLM_PRESETS & test_openai_chat_connection
# ---------------------------------------------------------------------------


class TestTranslatorPresetsAndConnection:
    def test_llm_presets_include_major_providers(self):
        ids = {p["id"] for p in translator.OPENAI_LLM_PRESETS}
        assert {
            "openai",
            "gemini",
            "deepseek",
            "groq",
            "openrouter",
            "lmstudio",
            "ollama",
            "custom",
        } <= ids
        for p in translator.OPENAI_LLM_PRESETS:
            assert {"id", "label", "api_base", "model", "thinking_style", "requires_key"} <= set(p)
            assert p["thinking_style"] in translator.THINKING_STYLES

    def test_openai_chat_connection_models_success_fallback_and_errors(self, monkeypatch):
        # 1. Missing / invalid URL
        ok, msg, models = translator.test_openai_chat_connection("")
        assert not ok and models == [] and "required" in msg.lower()
        ok, msg, models = translator.test_openai_chat_connection("not-http://x")
        assert not ok and models == [] and "Invalid" in msg

        # 2. /models success
        fake_client = MagicMock()
        fake_client.models.list.return_value = SimpleNamespace(
            data=[SimpleNamespace(id="gpt-4.1-mini"), SimpleNamespace(id="gpt-4.1-mini"), SimpleNamespace(id="gpt-4o")]
        )
        monkeypatch.setattr(translator, "make_openai_client", lambda *a, **kw: fake_client)

        ok, msg, models = translator.test_openai_chat_connection(
            "https://api.openai.com/v1", api_key="sk-test"
        )
        assert ok is True
        assert models == ["gpt-4.1-mini", "gpt-4o"]
        assert "2 models" in msg
        fake_client.close.assert_called_once()

        # 3. 404 fallback -> 1-token chat ping
        fallback_client = MagicMock()
        fallback_client.models.list.side_effect = APIStatusError(
            "Not found", response=_make_httpx_response(404), body=None
        )
        fallback_client.chat.completions.create.return_value = SimpleNamespace(choices=[])
        monkeypatch.setattr(translator, "make_openai_client", lambda *a, **kw: fallback_client)

        ok, msg, models = translator.test_openai_chat_connection(
            "https://custom.example.com/v1", api_key="sk-test", model="my-model"
        )
        assert ok is True
        assert "my-model" in msg
        assert models == []
        ping_kwargs = fallback_client.chat.completions.create.call_args.kwargs
        assert ping_kwargs["model"] == "my-model"
        assert ping_kwargs["max_tokens"] == 1
        fallback_client.close.assert_called_once()

        # 4. Non-fallback error (401) propagates as (False, msg, [])
        err_client = MagicMock()
        err_client.models.list.side_effect = AuthenticationError(
            "Unauthorized", response=_make_httpx_response(401), body=None
        )
        monkeypatch.setattr(translator, "make_openai_client", lambda *a, **kw: err_client)

        ok, msg, models = translator.test_openai_chat_connection(
            "https://api.openai.com/v1", api_key="bad", model="gpt-4.1-mini"
        )
        assert ok is False
        assert models == []
        assert "Unauthorized" in msg
        err_client.chat.completions.create.assert_not_called()
        err_client.close.assert_called_once()


# ---------------------------------------------------------------------------
# 6. Workflows, config hygiene, i18n parity & docs
# ---------------------------------------------------------------------------


class TestWorkflowsConfigAndI18nParity:
    def test_ci_and_release_workflows_are_valid_and_gated(self):
        ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
        rel = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))

        assert "test" in ci["jobs"]
        ci_runs = "\n".join(s.get("run", "") for s in ci["jobs"]["test"]["steps"])
        assert "ruff check" in ci_runs
        assert "pytest tests" in ci_runs

        assert "test" in rel["jobs"]
        assert "build" in rel["jobs"]
        assert rel["jobs"]["build"]["needs"] == "test"
        release_steps = [
            s for s in rel["jobs"]["build"]["steps"] if "action-gh-release" in s.get("uses", "")
        ]
        assert len(release_steps) == 1
        assert release_steps[0]["with"]["generate_release_notes"] is True
        assert "github.ref_name" in release_steps[0]["with"]["name"]

    def test_config_yaml_defaults_and_secret_hygiene(self):
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        assert cfg["asr"]["nemotron_runtime"] == "auto"
        assert cfg["asr"]["nemotron_chunk_ms"] == 560
        assert cfg["asr"]["nemotron_api_key"] == ""
        assert cfg["asr"]["openai_asr_api_key"] == ""
        assert cfg["translation"]["api_key"] == ""
        assert cfg["translation"]["context_window"] == 0

    def test_i18n_en_zh_key_and_placeholder_parity_and_no_missing_refs(self):
        en = yaml.safe_load((ROOT / "i18n" / "en.yaml").read_text(encoding="utf-8"))
        zh = yaml.safe_load((ROOT / "i18n" / "zh.yaml").read_text(encoding="utf-8"))

        assert set(en.keys()) == set(zh.keys())

        placeholder_re = re.compile(r"\{([a-zA-Z0-9_]+)(?:[^}]*)\}")
        for key in en:
            assert set(placeholder_re.findall(str(en[key]))) == set(
                placeholder_re.findall(str(zh[key]))
            ), f"Placeholder mismatch for i18n key {key!r}"

        py_files = list(ROOT.glob("*.py")) + list((ROOT / "funasr_nano").glob("*.py"))
        missing: list[tuple[str, str, int]] = []
        for py in py_files:
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and node.args:
                    func = node.func
                    is_t = (isinstance(func, ast.Name) and func.id == "t") or (
                        isinstance(func, ast.Attribute) and func.attr == "t"
                    )
                    if is_t and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        k = node.args[0].value
                        if k not in en or k not in zh:
                            missing.append((k, py.name, node.lineno))
        assert missing == []


# ---------------------------------------------------------------------------
# 7. Adversarial pre-release review regression tests
# ---------------------------------------------------------------------------


class TestPreReleaseAdversarialRegressions:
    def test_openai_asr_url_normalization_and_malformed_ipv6(self):
        assert asr_openai.normalize_openai_api_base("http://127.0.0.1:8080") == "http://127.0.0.1:8080/v1"
        assert (
            asr_openai.normalize_openai_api_base("http://127.0.0.1:8080/v1/audio/transcriptions/")
            == "http://127.0.0.1:8080/v1"
        )
        assert (
            asr_openai.normalize_openai_api_base("https://api.groq.com/openai/v1/audio/transcriptions")
            == "https://api.groq.com/openai/v1"
        )
        assert (
            asr_nemotron._normalize_openai_server_url("http://127.0.0.1:8080/v1/audio/transcriptions")
            == "http://127.0.0.1:8080/v1"
        )
        ok, msg, models = asr_openai.test_openai_asr_connection("http://[::1")
        assert ok is False and models == [] and "Invalid" in msg

    def test_openai_asr_fallback_restricted_to_404_405_501_and_forwards_auth(self, monkeypatch):
        # 500 from /models must NOT fall back to /ready
        err_client = MagicMock()
        err_client.models.list.side_effect = APIStatusError(
            "Internal Error", response=_make_httpx_response(500), body=None
        )
        monkeypatch.setattr(asr_openai, "make_openai_client", lambda *a, **kw: err_client)
        probe_called = []
        monkeypatch.setattr(
            asr_openai,
            "_make_probe_httpx_client",
            lambda **kw: probe_called.append(kw) or MagicMock(),
        )
        ok, _, _ = asr_openai.test_openai_asr_connection("http://127.0.0.1:8080/v1", api_key="secret")
        assert ok is False
        assert probe_called == []

        # 404 from /models falls back to /ready and sends Authorization header when api_key set
        not_found_client = MagicMock()
        not_found_client.models.list.side_effect = APIStatusError(
            "Not Found", response=_make_httpx_response(404), body=None
        )
        monkeypatch.setattr(asr_openai, "make_openai_client", lambda *a, **kw: not_found_client)

        seen_headers: list[dict | None] = []
        probe_client = MagicMock()

        def fake_get(url, headers=None):
            seen_headers.append(headers)
            return SimpleNamespace(status_code=200 if url.endswith("/ready") else 404)

        probe_client.get.side_effect = fake_get
        monkeypatch.setattr(asr_openai, "_make_probe_httpx_client", lambda **kw: probe_client)
        ok, msg, _ = asr_openai.test_openai_asr_connection("http://127.0.0.1:8080/v1", api_key="tok-123")
        assert ok is True and "/ready" in msg
        assert seen_headers[0] == {"Authorization": "Bearer tok-123"}

    def test_openai_asr_keeps_ready_status_on_recoverable_errors(self, monkeypatch):
        fake_client = MagicMock()
        fake_client.audio.transcriptions.create.side_effect = APIStatusError(
            "Rate limited", response=_make_httpx_response(429), body=None
        )
        monkeypatch.setattr(asr_openai, "make_openai_client", lambda *a, **kw: fake_client)

        eng = asr_openai.OpenAIASREngine("https://api.groq.com/openai/v1", api_key="k")
        eng.start()
        assert eng.status == "ready"

        loud = np.full(1600, 0.2, dtype=np.float32)
        with pytest.raises(asr_openai.ASRWorkerError) as exc_info:
            eng.transcribe(loud)
        assert exc_info.value.recoverable is True
        assert eng.status == "ready"

        # Non-recoverable 401 DOES mark status == "error"
        fake_client.audio.transcriptions.create.side_effect = AuthenticationError(
            "Unauthorized", response=_make_httpx_response(401), body=None
        )
        with pytest.raises(asr_openai.ASRWorkerError) as auth_exc:
            eng.transcribe(loud)
        assert auth_exc.value.recoverable is False
        assert eng.status == "error"

    def test_nemotron_spawn_cleans_up_subprocess_on_startup_exception(self, monkeypatch, tmp_path):
        exe = tmp_path / "nemo-speech"
        gguf = tmp_path / asr_nemotron.NEMOTRON_GGUF_FILENAME
        exe.write_text("", encoding="utf-8")
        gguf.write_bytes(b"gguf")

        fake_proc = MagicMock()
        fake_proc.pid = 43210
        fake_proc.poll.return_value = None
        terminated: list[object] = []

        monkeypatch.setattr(asr_nemotron.subprocess, "Popen", lambda *a, **kw: fake_proc)
        monkeypatch.setattr(asr_nemotron, "_probe_nemo_speech_server", lambda *a, **kw: True)
        monkeypatch.setattr(
            asr_nemotron,
            "make_openai_client",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("client init failed")),
        )
        monkeypatch.setattr(asr_nemotron, "_terminate_process", lambda p: terminated.append(p))

        eng = asr_nemotron.NemotronASREngine.__new__(asr_nemotron.NemotronASREngine)
        eng.timeout = 5.0
        eng._server_proc = None
        eng._job_handle = None
        with pytest.raises(RuntimeError, match="client init failed"):
            eng._spawn_nemo_speech(str(exe), str(gguf))
        assert terminated == [fake_proc]
        assert eng._server_proc is None

    def test_translator_presets_gemini_and_dashscope_work_out_of_box(self):
        presets = {p["id"]: p for p in translator.OPENAI_LLM_PRESETS}
        assert presets["gemini"]["thinking_style"] == "openai"
        assert presets["dashscope"]["model"] == "qwen-plus"

    def test_main_loopback_probe_and_ui_safety_invariants(self):
        main_src = (ROOT / "main.py").read_text(encoding="utf-8")
        panel_src = (ROOT / "control_panel.py").read_text(encoding="utf-8")
        dialogs_src = (ROOT / "dialogs.py").read_text(encoding="utf-8")
        release_ps1 = (ROOT / "build_release.ps1").read_text(encoding="utf-8")

        # Loopback probe in main.py must bypass system proxy directly with short timeout
        assert 'if _is_loopback_url(server_url):' in main_src
        assert 'return _probe_nemo_speech_server(server_url, proxy="none", timeout=0.5)' in main_src
        # App quit must drain/interrupt connection test threads
        assert "shutdown_connection_test_threads" in main_src
        assert "def shutdown_connection_test_threads" in dialogs_src
        # ConnectionTestThread uses daemon threading.Thread (QObject bridge, never QThread abort)
        assert "class ConnectionTestThread(QObject):" in dialogs_src
        # ControlPanel downloads Nemotron modally and defaults asr_engine to config.yaml (funasr)
        assert 'dlg.exec()' in panel_src
        assert 'self._current_settings.setdefault(\n            "asr_engine",' in panel_src
        assert 'def closeEvent(self, event):' in panel_src
        # Portable build excludes tests and .github
        assert '"tests"' in release_ps1 and '".github"' in release_ps1

    def test_download_nemo_speech_sha256_zip_slip_and_windows_cache_gate(
        self, monkeypatch, tmp_path
    ):
        import hashlib
        import io
        import os
        import shutil
        import zipfile

        monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
        assert model_manager.NEMO_SPEECH_RELEASE_TAG == "v0.3.1"
        assert (
            model_manager.NEMO_SPEECH_WIN_VULKAN_URL
            == "https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.1/"
            "nemo-speech-0.3.1-windows-x86_64-vulkan.zip"
        )
        assert len(model_manager.NEMO_SPEECH_WIN_VULKAN_SHA256) == 64

        def _make_zip(entries):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                for name, data in entries:
                    zf.writestr(name, data)
            return buf.getvalue()

        # 1. Tampered zip rejected by SHA-256
        bad_zip = _make_zip([("bin/nemo-speech.exe", b"bad")])
        monkeypatch.setattr(
            model_manager,
            "_download_url_to_file",
            lambda url, dest, **kw: dest.write_bytes(bad_zip),
        )
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            model_manager.download_nemo_speech(proxy="none")

        # 2. Zip-slip entry rejected even if SHA-256 matches
        evil_zip = _make_zip([("../evil.exe", b"MZ-evil")])
        monkeypatch.setattr(
            model_manager,
            "NEMO_SPEECH_WIN_VULKAN_SHA256",
            hashlib.sha256(evil_zip).hexdigest(),
        )
        monkeypatch.setattr(
            model_manager,
            "_download_url_to_file",
            lambda url, dest, **kw: dest.write_bytes(evil_zip),
        )
        with pytest.raises(RuntimeError, match="Zip-slip"):
            model_manager.download_nemo_speech(proxy="none")

        # 3. Valid SHA-256 extracts bin/nemo-speech.exe into MODELS_DIR/nemo-speech
        good_zip = _make_zip(
            [("nemo-speech-0.3.1/bin/nemo-speech.exe", b"MZ-nemo-speech")]
        )
        good_sha = hashlib.sha256(good_zip).hexdigest()
        monkeypatch.setattr(model_manager, "NEMO_SPEECH_WIN_VULKAN_SHA256", good_sha)
        monkeypatch.setattr(
            model_manager,
            "_download_url_to_file",
            lambda url, dest, **kw: dest.write_bytes(good_zip),
        )
        monkeypatch.setattr(model_manager.os, "name", "nt")
        monkeypatch.setattr(shutil, "which", lambda name: None)
        monkeypatch.delenv("LOCALAPPDATA", raising=False)

        # GGUF alone without nemo-speech.exe is NOT cached on Windows
        gguf_dir = tmp_path / "nemotron"
        gguf_dir.mkdir(parents=True)
        (gguf_dir / model_manager.NEMOTRON_GGUF_FILENAME).write_bytes(b"g" * 2048)
        assert model_manager.is_asr_cached("nemotron", "nemo-speech", "hf") is False
        assert model_manager.is_asr_cached("nemotron", "auto", "hf") is False

        # get_missing_models surfaces only the 22.5 MB runtime when GGUF already exists
        missing = [
            m
            for m in model_manager.get_missing_models("nemotron", "auto", "hf")
            if m["type"] == "nemotron"
        ]
        assert len(missing) == 1
        assert "NeMo-Speech.cpp" in missing[0]["name"]
        assert missing[0]["estimated_bytes"] == 22_500_000

        # download_nemotron(variant="gguf") reuses cached GGUF and fetches nemo-speech.exe
        exe_downloads = []
        real_download_nemo = model_manager.download_nemo_speech

        def _wrapped_download_nemo(**kw):
            exe = real_download_nemo(**kw)
            exe_downloads.append(exe)
            return exe

        monkeypatch.setattr(model_manager, "download_nemo_speech", _wrapped_download_nemo)
        gguf_result = model_manager.download_nemotron(variant="gguf", proxy="none")
        assert gguf_result.endswith(model_manager.NEMOTRON_GGUF_FILENAME)
        assert len(exe_downloads) == 1
        exe = exe_downloads[0]
        assert os.path.isfile(exe) and os.path.basename(exe) == "nemo-speech.exe"
        assert model_manager.is_asr_cached("nemotron", "nemo-speech", "hf") is True
        assert model_manager.is_asr_cached("nemotron", "auto", "hf") is True

        # Cache listing & deletion by key "nemo-speech"
        names = {name for name, _ in model_manager.get_cache_entries()}
        assert "NeMo-Speech.cpp Runtime (v0.3.1)" in names
        assert model_manager.delete_cached_model("nemo-speech") is True
        assert model_manager.get_nemo_speech_path() is None

    def test_nemo_speech_resolves_served_model_id_and_cpu_gpu_flag(
        self, monkeypatch, tmp_path
    ):
        fake_oai = MagicMock()
        fake_oai.models.list.return_value = SimpleNamespace(
            data=[
                SimpleNamespace(id="magpie-tts", capability="speech"),
                SimpleNamespace(
                    id="nemotron-3.5-asr-streaming-0.6b.q8_0",
                    capability="transcription",
                ),
            ]
        )
        fake_oai.audio.transcriptions.create.return_value = SimpleNamespace(
            text="hello", language="en"
        )
        monkeypatch.setattr(asr_nemotron, "make_openai_client", lambda *a, **kw: fake_oai)
        monkeypatch.setattr(
            asr_nemotron,
            "_probe_nemo_speech_server",
            lambda url, **kw: ":18765" in url,
        )
        monkeypatch.setattr(
            asr_nemotron, "_find_nemo_speech_executable", lambda: "/usr/bin/nemo-speech"
        )
        monkeypatch.setattr(asr_nemotron, "_allocate_free_port", lambda: 18765)
        monkeypatch.setattr(
            asr_nemotron, "_attach_windows_kill_on_close_job", lambda proc: None
        )

        spawned_cmds = []

        class _FakeProc:
            pid = 12345
            returncode = None

            def poll(self):
                return None

            def terminate(self):
                self.returncode = 0

            def wait(self, timeout=None):
                return 0

            def kill(self):
                self.returncode = -9

        def fake_popen(cmd, **kw):
            spawned_cmds.append(list(cmd))
            return _FakeProc()

        monkeypatch.setattr(asr_nemotron.subprocess, "Popen", fake_popen)

        gguf = tmp_path / "nemotron-3.5-asr-streaming-0.6b.q8_0.gguf"
        gguf.write_bytes(b"g" * 16)
        eng = asr_nemotron.NemotronASREngine(
            model_path=str(gguf),
            device="cpu",
            language="en",
            runtime="nemo-speech",
        )
        assert spawned_cmds and "--asr.backend.gpu" in spawned_cmds[0]
        idx = spawned_cmds[0].index("--asr.backend.gpu")
        assert spawned_cmds[0][idx + 1] == "-1"
        assert "--device" not in spawned_cmds[0]

        res = eng.transcribe(np.ones(1600, dtype=np.float32), language="en")
        assert res["text"] == "hello"
        assert (
            fake_oai.audio.transcriptions.create.call_args.kwargs["model"]
            == "nemotron-3.5-asr-streaming-0.6b.q8_0"
        )
        eng.close()

    def test_main_suppresses_repeated_failed_asr_signature_unless_forced(self):
        main_src = (ROOT / "main.py").read_text(encoding="utf-8")
        panel_src = (ROOT / "control_panel.py").read_text(encoding="utf-8")
        assert "self._last_failed_asr_signature = None" in main_src
        assert "self._last_failed_asr_signature = signature" in main_src
        assert 'force_retry = bool(settings.get("_force_asr_retry"))' in main_src
        assert "self._force_asr_retry = True" in panel_src

    def test_nemo_speech_spawn_disables_batching_and_recovers_from_vulkan_0xc0000409(
        self, monkeypatch, tmp_path
    ):
        import io
        import asr_process_utils

        assert asr_process_utils.format_exit_code(3221226505) == "3221226505 (0xC0000409)"
        assert asr_process_utils.format_exit_code(1) == "1"

        fake_oai = MagicMock()
        fake_oai.models.list.return_value = SimpleNamespace(
            data=[SimpleNamespace(id="nemotron-3.5", capability="transcription")]
        )
        monkeypatch.setattr(asr_nemotron, "make_openai_client", lambda *a, **kw: fake_oai)
        monkeypatch.setattr(
            asr_nemotron,
            "_probe_nemo_speech_server",
            lambda url, **kw: ":18766" in url,
        )
        monkeypatch.setattr(
            asr_nemotron, "_find_nemo_speech_executable", lambda: str(tmp_path / "nemo-speech.exe")
        )
        monkeypatch.setattr(asr_nemotron, "_allocate_free_port", lambda: 18766)
        monkeypatch.setattr(
            asr_nemotron, "_attach_windows_kill_on_close_job", lambda proc: None
        )

        gguf = tmp_path / "nemotron-3.5-asr-streaming-0.6b.q8_0.gguf"
        gguf.write_bytes(b"g" * 16)

        class _CrashProc:
            pid = 1001
            returncode = 3221226505

            def __init__(self, msg: bytes):
                self.stderr = io.BytesIO(msg)

            def poll(self):
                return self.returncode

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return self.returncode

        class _LiveProc:
            pid = 1002
            returncode = None

            def __init__(self):
                self.stderr = io.BytesIO(b"[asr] backend=Vulkan0 ready\n")

            def poll(self):
                return None

            def terminate(self):
                self.returncode = 0

            def wait(self, timeout=None):
                return 0

        # Case 1: Stage 1 GPU crashes 0xC0000409 -> Stage 2 succeeds with coopmat disabled
        attempts: list[tuple[list[str], dict[str, str]]] = []

        def fake_popen_stage2(cmd, **kw):
            attempts.append((list(cmd), dict(kw.get("env") or {})))
            if len(attempts) == 1:
                return _CrashProc(b"ggml_vulkan: coopmat fault\n")
            return _LiveProc()

        monkeypatch.setattr(asr_nemotron.subprocess, "Popen", fake_popen_stage2)
        eng = asr_nemotron.NemotronASREngine(
            model_path=str(gguf), device="cuda:0", runtime="nemo-speech"
        )
        assert len(attempts) == 2
        assert "--asr.batching.enabled=false" in attempts[0][0]
        assert "--asr.batching.state_arena_slots" in attempts[0][0]
        assert attempts[0][0][attempts[0][0].index("--asr.batching.state_arena_slots") + 1] == "1"
        assert attempts[1][1].get("GGML_VK_DISABLE_COOPMAT") == "1"
        assert attempts[1][1].get("GGML_VK_DISABLE_COOPMAT2") == "1"
        assert eng.device == "cuda:0"
        eng.close()

        # Case 2: Both GPU stages crash 0xC0000409 -> Stage 3 succeeds on CPU fallback
        attempts.clear()

        def fake_popen_stage3(cmd, **kw):
            attempts.append((list(cmd), dict(kw.get("env") or {})))
            if len(attempts) <= 2:
                return _CrashProc(b"ggml_vulkan: device lost\n")
            return _LiveProc()

        monkeypatch.setattr(asr_nemotron.subprocess, "Popen", fake_popen_stage3)
        eng2 = asr_nemotron.NemotronASREngine(
            model_path=str(gguf), device="cuda:0", runtime="nemo-speech"
        )
        assert len(attempts) == 3
        assert "--asr.backend.gpu" in attempts[2][0]
        assert attempts[2][0][attempts[2][0].index("--asr.backend.gpu") + 1] == "-1"
        assert eng2.device == "cpu"
        eng2.close()

        # Case 3: All 3 stages fail -> error includes hex code and stderr tail
        monkeypatch.setattr(
            asr_nemotron.subprocess,
            "Popen",
            lambda cmd, **kw: _CrashProc(b"GGML_ASSERT(foo) failed\n"),
        )
        with pytest.raises(RuntimeError, match=r"0xC0000409.*GGML_ASSERT\(foo\) failed"):
            asr_nemotron.NemotronASREngine(
                model_path=str(gguf), device="cuda:0", runtime="nemo-speech"
            )

    def test_process_utils_env_sanitization_and_health_probe_short_circuit(
        self, monkeypatch
    ):
        import asr_process_utils

        sep = asr_process_utils.os.pathsep
        monkeypatch.setattr(asr_process_utils.os, "name", "nt")
        monkeypatch.setenv(
            "PATH",
            sep.join(
                [
                    r"E:\app\.venv\Lib\site-packages\torch\lib",
                    r"C:\Windows\System32",
                ]
            ),
        )
        env = asr_process_utils.build_managed_subprocess_env(
            r"E:\app\models\nemo-speech\bin\nemo-speech.exe",
            extra_env={"GGML_VK_DISABLE_COOPMAT": "1"},
        )
        path_parts = env["PATH"].split(sep)
        assert not any("torch" in p.lower() for p in path_parts)
        assert env["GGML_VK_DISABLE_COOPMAT"] == "1"

        # ConnectError on /ready skips remaining probes on the same closed origin
        calls: list[str] = []

        class _RefusedClient:
            def get(self, url):
                calls.append(url)
                raise httpx.ConnectError("connection refused")

            def close(self):
                pass

        monkeypatch.setattr(
            asr_process_utils, "make_probe_client", lambda **kw: _RefusedClient()
        )
        ok = asr_process_utils.probe_server_health(
            "http://127.0.0.1:8080/v1", paths=("/ready", "/health")
        )
        assert ok is False
        assert calls == ["http://127.0.0.1:8080/ready"]
