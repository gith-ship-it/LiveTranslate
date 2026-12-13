import threading
import time
import types

import httpx
import pytest
from openai import (
    AuthenticationError,
    BadRequestError,
    UnprocessableEntityError,
)

import benchmark
import translator as translator_module
from translator import (
    RepetitionError,
    Translator,
    extract_json_translation,
    make_openai_client,
    resolve_thinking_style,
)


def _http_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://example.com/v1/chat/completions")
    return httpx.Response(status_code, request=req)


def _make_sync_resp(content, prompt_tokens=10, completion_tokens=5, empty_choices=False):
    choices = (
        []
        if empty_choices
        else [types.SimpleNamespace(message=types.SimpleNamespace(content=content))]
    )
    usage = types.SimpleNamespace(
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
    )
    return types.SimpleNamespace(choices=choices, usage=usage)


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = chunks
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        return False

    def __iter__(self):
        return iter(self._chunks)


def _make_stream_chunk(content=None, prompt_tokens=None, completion_tokens=None, empty_choices=False):
    choices = (
        []
        if empty_choices
        else [types.SimpleNamespace(delta=types.SimpleNamespace(content=content))]
    )
    usage = (
        types.SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        )
        if prompt_tokens is not None
        else None
    )
    return types.SimpleNamespace(choices=choices, usage=usage)


# ── Thread-safety & lifecycle (BUG-24, BUG-52) ──


def test_translator_thread_safety_usage_isolation_and_totals(monkeypatch):
    class _ConcurrentClient:
        def __init__(self):
            self.closed = False
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs):
            text = kwargs["messages"][-1]["content"]
            idx = int(text.split("#")[1])
            time.sleep(0.01)
            return _make_sync_resp(
                f"translated-{idx}",
                prompt_tokens=100 + idx,
                completion_tokens=10 + idx,
            )

        def close(self):
            self.closed = True

    fake_client = _ConcurrentClient()
    monkeypatch.setattr(
        translator_module, "make_openai_client", lambda *a, **kw: fake_client
    )
    tr = Translator(
        api_base="https://example.com/v1",
        api_key="k",
        model="m",
        streaming=False,
    )

    observed = {}
    errors = []

    def _worker(i):
        try:
            out = tr.translate(f"msg#{i}", "en")
            assert out == f"translated-{i}"
            observed[i] = tr.last_usage
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(1, 9)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=5.0)

    assert not errors
    for i in range(1, 9):
        assert observed[i] == (100 + i, 10 + i)
    assert tr.total_usage == (sum(100 + i for i in range(1, 9)), sum(10 + i for i in range(1, 9)))

    # Clone close() is a no-op; parent close() closes owned client
    clone = tr.with_target_language("ja")
    clone.close()
    assert fake_client.closed is False
    tr.close()
    assert fake_client.closed is True


def test_set_target_language_clears_history(monkeypatch):
    monkeypatch.setattr(
        translator_module, "make_openai_client", lambda *a, **kw: object()
    )
    tr = Translator(
        api_base="https://example.com/v1",
        api_key="k",
        model="m",
        target_language="zh",
    )
    tr.set_context_turns(3)
    tr._append_history("hello", "你好")
    assert len(tr._history) == 1

    old_epoch = tr._history_epoch
    tr.set_target_language("ja")
    assert tr._history == []
    assert tr._history_epoch > old_epoch

    # Stale epoch append from in-flight translation is dropped
    tr._append_history("late", "迟到", expected_epoch=old_epoch)
    assert tr._history == []


# ── no_system_role with context history (BUG-28) ──


def test_no_system_role_with_context_turns_alternates_roles(monkeypatch):
    monkeypatch.setattr(
        translator_module, "make_openai_client", lambda *a, **kw: object()
    )
    tr = Translator(
        api_base="https://example.com/v1",
        api_key="k",
        model="m",
        no_system_role=True,
    )
    tr.set_context_turns(2)
    tr._append_history("first src", "first tgt")
    tr._append_history("second src", "second tgt")

    msgs = tr._build_messages("SYS_PROMPT", "current src")
    roles = [m["role"] for m in msgs]
    assert roles == ["user", "assistant", "user", "assistant", "user"]
    assert all(r != "system" for r in roles)
    assert msgs[0]["content"] == "SYS_PROMPT\nfirst src"
    assert msgs[1]["content"] == "first tgt"
    assert msgs[2]["content"] == "second src"
    assert msgs[3]["content"] == "second tgt"
    assert msgs[4]["content"] == "current src"


# ── resolve_thinking_style("auto") (BUG-41) ──


@pytest.mark.parametrize(
    ("api_base", "model", "expected"),
    [
        ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash", "off"),
        ("https://api.groq.com/openai/v1", "qwen-qwq-32b", "off"),
        ("https://api.mistral.ai/v1", "mistral-small", "off"),
        ("https://my-org.openai.azure.com/openai/deployments/x", "gpt-4o", "off"),
        ("http://localhost:11434/v1", "qwen3:8b", "off"),
        ("http://127.0.0.1:1234/v1", "deepseek-r1", "off"),
        ("http://[::1]:8000/v1", "qwen3", "off"),
        ("https://api.deepseek.com/v1", "deepseek-chat", "deepseek"),
        ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus", "qwen"),
    ],
)
def test_resolve_thinking_style_auto_strict_providers_and_localhost(
    api_base, model, expected
):
    assert resolve_thinking_style("auto", api_base, model) == expected


# ── json_response & extract_json_translation (BUG-27) ──


def test_json_response_uses_json_object_and_validates_string(monkeypatch):
    monkeypatch.setattr(
        translator_module, "make_openai_client", lambda *a, **kw: object()
    )
    tr = Translator(
        api_base="https://example.com/v1",
        api_key="k",
        model="m",
        json_response=True,
    )
    kwargs = tr._build_request_kwargs("sys", "hello")
    assert kwargs["response_format"] == {"type": "json_object"}

    assert extract_json_translation('{"t": "  你好  "}') == "你好"
    # Non-string "t" values must NOT crash and fall back to raw
    assert extract_json_translation('{"t": 123}') == '{"t": 123}'
    assert extract_json_translation('{"t": ["a", "b"]}') == '{"t": ["a", "b"]}'
    assert extract_json_translation('{"t": null}') == '{"t": null}'
    assert extract_json_translation("not json") == "not json"


# ── Non-streaming translate_iter RepetitionError & max_retries=0 (BUG-29, BUG-42) ──


def test_non_streaming_translate_iter_catches_repetition_error(monkeypatch):
    repeated = "this is a repeated phrase! " * 4

    class _RepClient:
        chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(
                create=lambda **kw: _make_sync_resp(repeated)
            )
        )

    monkeypatch.setattr(
        translator_module, "make_openai_client", lambda *a, **kw: _RepClient()
    )
    tr = Translator(
        api_base="https://example.com/v1",
        api_key="k",
        model="m",
        streaming=False,
    )
    with pytest.raises(RepetitionError):
        list(tr.translate_iter("hello", "en"))


def test_make_openai_client_defaults_max_retries_zero():
    client = make_openai_client("http://127.0.0.1:1234/v1", "test-key")
    try:
        assert client.max_retries == 0
    finally:
        client.close()


# ── stream_options fallback narrowed to BadRequestError / UnprocessableEntityError (BUG-29) ──


@pytest.mark.parametrize(
    "exc_cls,status",
    [
        (BadRequestError, 400),
        (UnprocessableEntityError, 422),
    ],
)
def test_stream_options_fallback_on_400_and_422(monkeypatch, exc_cls, status):
    calls = []

    class _FallbackClient:
        def _create(self, **kwargs):
            calls.append(dict(kwargs))
            if "stream_options" in kwargs:
                raise exc_cls("unsupported", response=_http_response(status), body=None)
            return _FakeStream([_make_stream_chunk("ok")])

        def __init__(self):
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=self._create)
            )

    monkeypatch.setattr(
        translator_module, "make_openai_client", lambda *a, **kw: _FallbackClient()
    )
    tr = Translator(
        api_base="https://example.com/v1",
        api_key="k",
        model="m",
        streaming=True,
    )
    assert tr.translate("hi", "en") == "ok"
    assert len(calls) == 2
    assert "stream_options" in calls[0]
    assert "stream_options" not in calls[1]
    assert tr._supports_stream_options is False


def test_stream_options_does_not_fallback_on_auth_error(monkeypatch):
    calls = []

    class _AuthFailClient:
        def _create(self, **kwargs):
            calls.append(dict(kwargs))
            raise AuthenticationError(
                "invalid key", response=_http_response(401), body=None
            )

        def __init__(self):
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=self._create)
            )

    monkeypatch.setattr(
        translator_module, "make_openai_client", lambda *a, **kw: _AuthFailClient()
    )
    tr = Translator(
        api_base="https://example.com/v1",
        api_key="bad",
        model="m",
        streaming=True,
    )
    with pytest.raises(AuthenticationError):
        tr.translate("hi", "en")
    assert len(calls) == 1
    assert tr._supports_stream_options is True


# ── benchmark.py empty choices & client cleanup (BUG-51, BUG-52) ──


def test_benchmark_handles_empty_choices_keyless_models_and_closes_client(monkeypatch):
    closed_clients = []

    class _BenchClient:
        def __init__(self, fail_mode=False):
            self.fail_mode = fail_mode
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs):
            if self.fail_mode:
                raise RuntimeError("boom")
            if kwargs.get("stream"):
                return _FakeStream(
                    [
                        _make_stream_chunk(empty_choices=True),
                        _make_stream_chunk("hello"),
                        _make_stream_chunk(empty_choices=True, prompt_tokens=5, completion_tokens=2),
                    ]
                )
            return _make_sync_resp(None, empty_choices=True)

        def close(self):
            closed_clients.append(self)

    def _fake_make_client(api_base, api_key, proxy="none", timeout=None, max_retries=0):
        return _BenchClient(fail_mode=("fail" in api_base))

    monkeypatch.setattr(benchmark, "make_openai_client", _fake_make_client)

    output = []
    done = threading.Event()

    def _cb(line):
        output.append(line)
        if line == "__DONE__":
            done.set()

    models = [
        {
            "name": "local-stream",
            "api_base": "http://127.0.0.1:1234/v1",
            "api_key": "",
            "model": "local-m",
            "streaming": True,
        },
        {
            "name": "local-sync",
            "api_base": "http://127.0.0.1:1234/v1",
            # omit api_key completely to test keyless safety
            "model": "local-m2",
            "streaming": False,
        },
        {
            "name": "failing-model",
            "api_base": "http://fail.invalid/v1",
            "api_key": "",
            "model": "bad",
            "streaming": True,
        },
    ]

    benchmark.run_benchmark(models, "en", "zh-TW", 5, "Translate", _cb)
    assert done.wait(timeout=5.0)

    joined = "\n".join(output)
    assert "Model: local-stream" in joined
    assert "Model: local-sync" in joined
    assert "FAILED: boom" in joined
    assert len(closed_clients) == 3
