import json
import logging
import threading
import time

from openai import (
    BadRequestError,
    DefaultHttpxClient,
    OpenAI,
    Timeout,
    UnprocessableEntityError,
)

log = logging.getLogger("LiveTranslate.TL")

LANGUAGE_DISPLAY = {
    "en": "English",
    "ja": "Japanese",
    "zh": "Chinese",
    "zh-TW": "Traditional Chinese (繁體中文)",
    "zh-Hant": "Traditional Chinese (繁體中文)",
    "zh-CN": "Simplified Chinese (简体中文)",
    "zh-Hans": "Simplified Chinese (简体中文)",
    "zh-HK": "Traditional Chinese (繁體中文)",
    "yue": "Cantonese",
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
    "uk": "Ukrainian",
    "cs": "Czech",
    "ro": "Romanian",
    "el": "Greek",
    "hu": "Hungarian",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "no": "Norwegian",
    "he": "Hebrew",
}

_LANGUAGE_DISPLAY_LOWER = {k.lower(): v for k, v in LANGUAGE_DISPLAY.items()}


def _display_language(code: str) -> str:
    if not code:
        return code
    if code in LANGUAGE_DISPLAY:
        return LANGUAGE_DISPLAY[code]
    normalized = str(code).strip().replace("_", "-").lower()
    return _LANGUAGE_DISPLAY_LOWER.get(normalized, code)

DEFAULT_PROMPT = (
    "You are a real-time subtitle translator. Translate {source_lang} into {target_lang}.\n"
    "Rules:\n"
    "- Output ONLY one single best translation, nothing else.\n"
    "- Never include alternatives, parenthetical options, annotations, or explanations.\n"
    "- Keep proper nouns, names, and brand names untranslated.\n"
    "- Translate repeated expressions concisely, not mechanically word-for-word.\n"
    "- Keep subtitles fluent and natural; avoid overly literal or stiff phrasing.\n"
    "- Auto-correct likely ASR errors based on context and common sense."
)

PROMPT_PRESETS = {
    "daily": (
        "You are a real-time subtitle translator for casual conversation. "
        "Translate {source_lang} into {target_lang}.\n"
        "Rules:\n"
        "- Output ONLY one single best translation, nothing else.\n"
        "- Never include alternatives, parenthetical options, annotations, or explanations.\n"
        "- Keep proper nouns, names, and brand names untranslated.\n"
        "- Use natural, casual, everyday language. Keep it conversational and concise.\n"
        "- Auto-correct likely ASR errors based on context and common sense."
    ),
    "esports": (
        "You are a real-time subtitle translator for esports/gaming live streams. "
        "Translate {source_lang} into {target_lang}.\n"
        "Rules:\n"
        "- Output ONLY one single best translation, nothing else.\n"
        "- Never include alternatives, parenthetical options, annotations, or explanations.\n"
        "- Keep player names (IGN), team names, game terms, and brand names untranslated.\n"
        "- Use energetic, concise language appropriate for competitive gaming commentary.\n"
        "- Auto-correct likely ASR errors based on context and common sense."
    ),
    "anime": (
        "You are a real-time subtitle translator for anime, movies, and TV shows. "
        "Translate {source_lang} into {target_lang}.\n"
        "Rules:\n"
        "- Output ONLY one single best translation, nothing else.\n"
        "- Never include alternatives, parenthetical options, annotations, or explanations.\n"
        "- Keep character names, place names, and cultural terms untranslated.\n"
        "- Use natural, expressive language that matches the tone and emotion of the dialogue.\n"
        "- Auto-correct likely ASR errors based on context and common sense."
    ),
    "webid": (
        "You are a real-time subtitle translator for an online identity-verification "
        "(WebID / video KYC) call. Translate {source_lang} into {target_lang}.\n"
        "Rules:\n"
        "- Output ONLY one single best translation, nothing else.\n"
        "- Never include alternatives, parenthetical options, annotations, or explanations.\n"
        "- Context: a verification agent and a customer on a video call inspect ID documents "
        "(passport, ID card). Words about reading or seeing refer to the document or the camera "
        "image, NOT literacy — e.g. 'I can't read it' means the text/photo is unclear, not that "
        "the person is illiterate.\n"
        "- Render camera/document instructions naturally (hold it up, tilt it, move closer, "
        "lighting, focus, read the number aloud, turn it over).\n"
        "- Keep names, document numbers, and verification codes exactly as spoken.\n"
        "- Auto-correct likely ASR errors based on this verification context."
    ),
}


def _make_timeout(timeout):
    if isinstance(timeout, (int, float)):
        return Timeout(timeout, connect=min(float(timeout), 5.0))
    return timeout


def make_openai_client(
    api_base: str,
    api_key: str = "",
    proxy: str = "none",
    timeout=None,
    max_retries: int = 0,
) -> OpenAI:
    kwargs = {
        "base_url": api_base,
        "api_key": (api_key or "").strip() or "not-needed",
        "max_retries": max_retries,
    }
    if timeout is not None:
        kwargs["timeout"] = _make_timeout(timeout)
    if proxy == "system":
        pass
    elif proxy in ("none", "", None):
        kwargs["http_client"] = DefaultHttpxClient(trust_env=False)
    else:
        kwargs["http_client"] = DefaultHttpxClient(proxy=proxy)
    return OpenAI(**kwargs)


OPENAI_LLM_PRESETS = [
    {
        "id": "openai",
        "label": "OpenAI",
        "api_base": "https://api.openai.com/v1",
        "model": "gpt-4.1-mini",
        "thinking_style": "off",
        "requires_key": True,
    },
    {
        "id": "gemini",
        "label": "Google Gemini (OpenAI-compatible)",
        "api_base": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash",
        "thinking_style": "openai",
        "requires_key": True,
    },
    {
        "id": "deepseek",
        "label": "DeepSeek",
        "api_base": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "thinking_style": "deepseek",
        "requires_key": True,
    },
    {
        "id": "groq",
        "label": "Groq",
        "api_base": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "thinking_style": "off",
        "requires_key": True,
    },
    {
        "id": "openrouter",
        "label": "OpenRouter",
        "api_base": "https://openrouter.ai/api/v1",
        "model": "google/gemini-2.5-flash",
        "thinking_style": "off",
        "requires_key": True,
    },
    {
        "id": "xai",
        "label": "xAI (Grok)",
        "api_base": "https://api.x.ai/v1",
        "model": "grok-3-mini",
        "thinking_style": "off",
        "requires_key": True,
    },
    {
        "id": "dashscope",
        "label": "DashScope / Qwen",
        "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "thinking_style": "qwen",
        "requires_key": True,
    },
    {
        "id": "siliconflow",
        "label": "SiliconFlow",
        "api_base": "https://api.siliconflow.cn/v1",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "thinking_style": "qwen",
        "requires_key": True,
    },
    {
        "id": "volcano",
        "label": "Volcano Ark",
        "api_base": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "",
        "thinking_style": "deepseek",
        "requires_key": True,
    },
    {
        "id": "zhipu",
        "label": "Zhipu GLM",
        "api_base": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4-flash",
        "thinking_style": "deepseek",
        "requires_key": True,
    },
    {
        "id": "lmstudio",
        "label": "LM Studio (Local)",
        "api_base": "http://127.0.0.1:1234/v1",
        "model": "qwen3-4b",
        "thinking_style": "off",
        "requires_key": False,
    },
    {
        "id": "ollama",
        "label": "Ollama (Local)",
        "api_base": "http://127.0.0.1:11434/v1",
        "model": "qwen3:4b",
        "thinking_style": "off",
        "requires_key": False,
    },
    {
        "id": "custom",
        "label": "Custom",
        "api_base": "",
        "model": "",
        "thinking_style": "auto",
        "requires_key": False,
    },
]


def _extract_model_ids(models_resp) -> list[str]:
    items = getattr(models_resp, "data", None)
    if items is None:
        try:
            items = list(models_resp)
        except TypeError:
            items = []
    ids: list[str] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, str):
            mid = item.strip()
        elif isinstance(item, dict):
            mid = str(item.get("id") or "").strip()
        else:
            mid = str(getattr(item, "id", "") or "").strip()
        if mid and mid not in seen:
            seen.add(mid)
            ids.append(mid)
    return ids


def test_openai_chat_connection(
    api_base: str,
    api_key: str = "",
    model: str = "",
    proxy: str = "none",
    timeout: float = 8.0,
) -> tuple[bool, str, list[str]]:
    """Test an OpenAI-compatible chat endpoint and return (ok, message, model_ids)."""
    base = (api_base or "").strip()
    if not base:
        return False, "API base URL is required", []
    if not base.lower().startswith(("http://", "https://")):
        return False, f"Invalid API base URL: {base}", []

    model_name = (model or "").strip()
    client = None
    try:
        client = make_openai_client(
            base,
            api_key,
            proxy=proxy,
            timeout=timeout,
            max_retries=0,
        )
        try:
            models_resp = client.models.list()
            model_ids = _extract_model_ids(models_resp)
            if model_ids:
                msg = f"Connected ({len(model_ids)} models available)"
            else:
                msg = "Connected"
            return True, msg, model_ids
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code is None:
                resp = getattr(exc, "response", None)
                status_code = getattr(resp, "status_code", None)
            if model_name and status_code in (404, 405, 501):
                client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=1,
                )
                return True, f"Connected ({model_name})", []
            raise
    except Exception as exc:
        msg = str(exc).strip() or exc.__class__.__name__
        if len(msg) > 300:
            msg = msg[:297] + "..."
        return False, msg, []
    finally:
        if client is not None:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


class RepetitionError(Exception):
    """Raised when model output contains repetition loops."""
    pass


_OVERRIDE_KEYS = (
    "temperature",
    "top_p",
    "max_tokens",
    "frequency_penalty",
    "presence_penalty",
    "seed",
)


# Per-provider request shapes that turn thinking/reasoning off. Thinking
# left ON silently burns the whole max_tokens budget on reasoning and the
# completion comes back empty (issue #38), which the UI then renders as
# untranslated same-language text.
#   deepseek: DeepSeek API, Volcano Ark, Zhipu GLM (nested thinking object)
#   qwen:     DashScope/Model Studio, SiliconFlow (flat enable_thinking)
#   vllm:     self-hosted vLLM/SGLang (chat template kwarg)
#   openai:   OpenAI GPT-5.1+/Grok 4.3+ (reasoning_effort=none)
#   off:      send nothing (non-thinking models, LM Studio, Ollama /v1)
THINKING_STYLES = ("auto", "deepseek", "qwen", "vllm", "openai", "off")

_NESTED_THINKING_MODELS = ("deepseek", "glm")
_FLAT_THINKING_MODELS = ("qwen",)
_NESTED_THINKING_ENDPOINTS = ("deepseek", "volces", "api.z.ai", "bigmodel")
_FLAT_THINKING_ENDPOINTS = ("dashscope", "siliconflow")
_PARAMLESS_ENDPOINTS = (
    "api.openai.com",
    "api.x.ai",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "api.groq.com",
    "api.mistral.ai",
    "openai.azure.com",
    "localhost",
    "127.0.0.1",
    "[::1]",
)


def resolve_thinking_style(style, api_base, model) -> str:
    """Resolve a thinking_style setting to a concrete provider style.

    "auto" checks known provider endpoints first, then falls back to model
    heuristics; strict OpenAI-compatible and local endpoints get "off"
    because they reject unknown request parameters.
    """
    if style in THINKING_STYLES and style != "auto":
        return style
    endpoint = str(api_base or "").lower()
    model_id = str(model or "").lower()
    if any(m in endpoint for m in _PARAMLESS_ENDPOINTS):
        return "off"
    if any(m in endpoint for m in _FLAT_THINKING_ENDPOINTS):
        return "qwen"
    if any(m in endpoint for m in _NESTED_THINKING_ENDPOINTS):
        return "deepseek"
    if any(m in model_id for m in _NESTED_THINKING_MODELS):
        return "deepseek"
    if any(m in model_id for m in _FLAT_THINKING_MODELS):
        return "qwen"
    return "off"


def thinking_disable_body(style: str) -> dict:
    """Request-body fragment that disables thinking for a concrete style."""
    if style == "deepseek":
        return {"thinking": {"type": "disabled"}}
    if style == "qwen":
        return {"enable_thinking": False}
    if style == "vllm":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    if style == "openai":
        return {"reasoning_effort": "none"}
    return {}


def build_chat_request_kwargs(
    model: str,
    messages: list[dict],
    max_tokens: int = 256,
    temperature: float = 0.3,
    *,
    overrides: dict | None = None,
    thinking_style: str = "off",
    extra_body: dict | None = None,
    json_response: bool = False,
    stream: bool = False,
) -> dict:
    """Assemble OpenAI chat.completions.create() kwargs consistently."""
    kwargs = dict(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    if overrides:
        for k in _OVERRIDE_KEYS:
            if k in overrides and overrides[k] is not None:
                kwargs[k] = overrides[k]
    merged_extra = thinking_disable_body(thinking_style)
    if extra_body:
        merged_extra.update(extra_body)
    if merged_extra:
        kwargs["extra_body"] = merged_extra
    if json_response:
        kwargs["response_format"] = {"type": "json_object"}
    if stream:
        kwargs["stream"] = True
    return kwargs


def extract_json_translation(raw: str) -> str:
    """Extract translation from JSON response, fallback to raw text."""
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            val = data.get("t")
            if isinstance(val, str):
                return val.strip()
    except (json.JSONDecodeError, TypeError):
        pass
    return raw


class Translator:
    """LLM-based translation using OpenAI-compatible API."""

    def __init__(
        self,
        api_base,
        api_key,
        model,
        target_language="zh",
        max_tokens=256,
        temperature=0.3,
        streaming=True,
        system_prompt=None,
        proxy="none",
        no_system_role=False,
        no_think=False,
        json_response=False,
        timeout=10,
        overrides=None,
        extra_body=None,
        thinking_style=None,
    ):
        self._client = make_openai_client(api_base, api_key, proxy, timeout=timeout)
        self._owns_client = True
        self._no_system_role = no_system_role
        if thinking_style is None:
            # Legacy configs only carry the no_think bool
            thinking_style = "auto" if no_think else "off"
        self._thinking_style = resolve_thinking_style(
            thinking_style, api_base, model
        )
        self._json_response = json_response
        if self._thinking_style != "off":
            log.info(
                f"Translator: thinking disabled for {model} via "
                f"{self._thinking_style} style "
                f"({thinking_disable_body(self._thinking_style)})"
            )
        if json_response:
            log.info(f"Translator: json_response enabled for {model}")
        self._model = model
        self._target_language = target_language
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._streaming = streaming
        self._timeout = timeout
        self._overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        self._extra_body = dict(extra_body) if extra_body else {}
        if self._overrides:
            log.info(f"Translator overrides: {self._overrides}")
        if self._extra_body:
            log.info(f"Translator extra_body: {self._extra_body}")
        self._system_prompt_template = system_prompt or DEFAULT_PROMPT
        self._context_turns = 0
        self._history = []  # list of (source_text, translated_text)
        self._history_epoch = 0
        self._lock = threading.Lock()
        self._usage_local = threading.local()
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._supports_stream_options = True

    @property
    def last_usage(self):
        """(prompt_tokens, completion_tokens) from last translate call on this thread."""
        return (
            getattr(self._usage_local, "prompt_tokens", 0),
            getattr(self._usage_local, "completion_tokens", 0),
        )

    @property
    def total_usage(self):
        """Aggregate (prompt_tokens, completion_tokens) across all calls."""
        with self._lock:
            return self._total_prompt_tokens, self._total_completion_tokens

    def _set_last_usage(self, prompt_tokens: int, completion_tokens: int):
        self._usage_local.prompt_tokens = prompt_tokens
        self._usage_local.completion_tokens = completion_tokens

    def _record_usage(self, prompt_tokens: int, completion_tokens: int):
        self._set_last_usage(prompt_tokens, completion_tokens)
        if prompt_tokens or completion_tokens:
            with self._lock:
                self._total_prompt_tokens += prompt_tokens
                self._total_completion_tokens += completion_tokens

    def close(self):
        """Close the internal HTTP client cleanly if owned by this Translator."""
        if not getattr(self, "_owns_client", True):
            return
        with self._lock:
            client = self._client
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception as e:
                log.debug(f"Error closing translator client: {e}")

    def set_target_language(self, target_language: str):
        with self._lock:
            if target_language != self._target_language:
                self._target_language = target_language
                self._history.clear()
                self._history_epoch += 1

    def set_timeout(self, timeout: int):
        with self._lock:
            self._timeout = timeout
            self._client = self._client.copy(timeout=_make_timeout(timeout))

    def set_context_turns(self, n: int):
        with self._lock:
            self._context_turns = max(0, int(n))
            if self._context_turns == 0:
                self._history.clear()
                self._history_epoch += 1

    def clear_history(self):
        with self._lock:
            self._history.clear()
            self._history_epoch += 1

    def _snapshot_state(self):
        with self._lock:
            target_lang = self._target_language
            context_turns = self._context_turns
            history = (
                list(self._history[-context_turns:])
                if context_turns > 0 and self._history
                else []
            )
            history_epoch = self._history_epoch
        return target_lang, history, history_epoch

    def _snapshot_client(self):
        with self._lock:
            return self._client, self._timeout

    @staticmethod
    def _format_context_entries(history) -> str:
        if not history:
            return ""
        lines = []
        for src, tgt in history:
            lines.append(f"Source: {src}")
            lines.append(f"Translation: {tgt}")
            lines.append("")
        return "\n".join(lines).rstrip()

    def _format_context(self) -> str:
        _, history, _ = self._snapshot_state()
        return self._format_context_entries(history)

    def with_target_language(self, target_language: str) -> "Translator":
        """Create a new Translator with a different target language, sharing the same client."""
        with self._lock:
            client = self._client
            timeout = self._timeout
            supports_stream_options = self._supports_stream_options
        t = Translator.__new__(Translator)
        t._client = client
        t._owns_client = False
        t._no_system_role = self._no_system_role
        t._thinking_style = self._thinking_style
        t._json_response = self._json_response
        t._model = self._model
        t._target_language = target_language
        t._max_tokens = self._max_tokens
        t._temperature = self._temperature
        t._streaming = self._streaming
        t._timeout = timeout
        t._overrides = dict(self._overrides)
        t._extra_body = dict(self._extra_body)
        t._system_prompt_template = self._system_prompt_template
        t._context_turns = 0
        t._history = []
        t._history_epoch = 0
        t._lock = threading.Lock()
        t._usage_local = threading.local()
        t._total_prompt_tokens = 0
        t._total_completion_tokens = 0
        t._supports_stream_options = supports_stream_options
        return t

    def _build_system_prompt(self, source_lang, target_lang=None, history=None):
        if target_lang is None or history is None:
            snap_target, snap_history, _ = self._snapshot_state()
            if target_lang is None:
                target_lang = snap_target
            if history is None:
                history = snap_history
        src = _display_language(source_lang)
        tgt = _display_language(target_lang)
        try:
            prompt = self._system_prompt_template.format(
                source_lang=src,
                target_lang=tgt,
                context=self._format_context_entries(history),
            )
        except (KeyError, IndexError, ValueError) as e:
            log.warning(f"Bad prompt template, falling back to default: {e}")
            prompt = DEFAULT_PROMPT.format(source_lang=src, target_lang=tgt)
        if self._json_response:
            prompt += '\nRespond in JSON format: {"t": "translated text"}'
        return prompt

    def _build_messages(self, system_prompt, text, history=None):
        if history is None:
            _, history, _ = self._snapshot_state()
        use_history = (
            history if "{context}" not in self._system_prompt_template else []
        )

        if self._no_system_role:
            if use_history:
                first_src, first_tgt = use_history[0]
                msgs = [
                    {"role": "user", "content": f"{system_prompt}\n{first_src}"},
                    {"role": "assistant", "content": first_tgt},
                ]
                for src, tgt in use_history[1:]:
                    msgs.append({"role": "user", "content": src})
                    msgs.append({"role": "assistant", "content": tgt})
                msgs.append({"role": "user", "content": text})
            else:
                msgs = [{"role": "user", "content": f"{system_prompt}\n{text}"}]
        else:
            msgs = [{"role": "system", "content": system_prompt}]
            for src, tgt in use_history:
                msgs.append({"role": "user", "content": src})
                msgs.append({"role": "assistant", "content": tgt})
            msgs.append({"role": "user", "content": text})
        return msgs

    def _append_history(self, text, result, expected_epoch=None):
        if not result:
            return
        with self._lock:
            if expected_epoch is not None and expected_epoch != self._history_epoch:
                return
            if self._context_turns > 0:
                self._history.append((text, result))
                max_keep = self._context_turns + 2
                if len(self._history) > max_keep:
                    self._history = self._history[-self._context_turns:]

    def _build_request_kwargs(self, system_prompt, text, stream=False, history=None):
        return build_chat_request_kwargs(
            model=self._model,
            messages=self._build_messages(system_prompt, text, history=history),
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            overrides=self._overrides,
            thinking_style=self._thinking_style,
            extra_body=self._extra_body,
            json_response=self._json_response,
            stream=stream,
        )

    def _open_stream(self, client, base_kwargs):
        with self._lock:
            use_stream_options = self._supports_stream_options
        if use_stream_options:
            try:
                return client.chat.completions.create(
                    **base_kwargs,
                    stream_options={"include_usage": True},
                )
            except (BadRequestError, UnprocessableEntityError):
                stream = client.chat.completions.create(**base_kwargs)
                with self._lock:
                    self._supports_stream_options = False
                log.info(
                    f"Translator: endpoint rejected stream_options for {self._model}, disabled"
                )
                return stream
        return client.chat.completions.create(**base_kwargs)

    def translate(self, text: str, source_language: str = "en"):
        target_lang, history, history_epoch = self._snapshot_state()
        system_prompt = self._build_system_prompt(
            source_language, target_lang=target_lang, history=history
        )
        if self._streaming:
            result = self._translate_streaming(system_prompt, text, history=history)
        else:
            result = self._translate_sync(system_prompt, text, history=history)
        if self._check_repetition(result):
            raise RepetitionError(result)
        self._append_history(text, result, expected_epoch=history_epoch)
        return result

    def translate_iter(self, text: str, source_language: str = "en"):
        """Generator that yields accumulated partial text, then final result.

        Non-streaming or json_response mode: yields once with the final result.
        Streaming mode: yields partial accumulated text as chunks arrive.
        The final yielded value is always the complete translation.
        Caller should use the last yielded value as the final result.
        """
        target_lang, history, history_epoch = self._snapshot_state()
        system_prompt = self._build_system_prompt(
            source_language, target_lang=target_lang, history=history
        )
        if not self._streaming:
            result = self._translate_sync(system_prompt, text, history=history)
            if self._check_repetition(result):
                raise RepetitionError(result)
            self._append_history(text, result, expected_epoch=history_epoch)
            yield result
            return

        # Streaming path
        self._set_last_usage(0, 0)
        client, timeout = self._snapshot_client()
        base_kwargs = self._build_request_kwargs(
            system_prompt, text, stream=True, history=history
        )
        stream = self._open_stream(client, base_kwargs)

        deadline = time.monotonic() + timeout
        chunks = []
        prompt_tokens = 0
        completion_tokens = 0
        with stream:
            for chunk in stream:
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Translation exceeded {timeout}s total timeout"
                    )
                if hasattr(chunk, "usage") and chunk.usage:
                    prompt_tokens = chunk.usage.prompt_tokens or 0
                    completion_tokens = chunk.usage.completion_tokens or 0
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        chunks.append(delta.content)
                        if not self._json_response:
                            yield "".join(chunks)
        self._record_usage(prompt_tokens, completion_tokens)
        result = "".join(chunks).strip()
        if self._json_response:
            result = self._extract_json_translation(result)
        self._warn_if_thinking_burned(result, completion_tokens)
        if self._check_repetition(result):
            raise RepetitionError(result)
        self._append_history(text, result, expected_epoch=history_epoch)
        yield result

    def _extract_json_translation(self, raw: str) -> str:
        """Extract translation from JSON response, fallback to raw text."""
        return extract_json_translation(raw)

    def _warn_if_thinking_burned(self, result: str, completion_tokens: int | None = None):
        """Diagnose empty completions caused by an unclosed thinking mode."""
        if completion_tokens is None:
            completion_tokens = self.last_usage[1]
        if not result and completion_tokens > 0:
            log.warning(
                f"Empty translation but {completion_tokens} completion "
                "tokens were used - the model likely spent the whole max_tokens "
                "budget on reasoning; pick the correct thinking style for this "
                f"provider in the model edit dialog (current: {self._thinking_style})"
            )

    @staticmethod
    def _check_repetition(text: str) -> bool:
        """Detect repetition loops in model output."""
        if not text or len(text) < 40:
            return False
        for plen in range(8, len(text) // 2 + 1):
            if text[plen:plen * 2] == text[:plen]:
                return True
        return False

    def _translate_sync(self, system_prompt, text, history=None):
        self._set_last_usage(0, 0)
        client, _ = self._snapshot_client()
        kwargs = self._build_request_kwargs(
            system_prompt, text, stream=False, history=history
        )
        resp = client.chat.completions.create(**kwargs)
        prompt_tokens = 0
        completion_tokens = 0
        if resp.usage:
            prompt_tokens = resp.usage.prompt_tokens or 0
            completion_tokens = resp.usage.completion_tokens or 0
        self._record_usage(prompt_tokens, completion_tokens)
        content = None
        if resp.choices and resp.choices[0].message:
            content = resp.choices[0].message.content
        result = (content or "").strip()
        if self._json_response:
            result = self._extract_json_translation(result)
        self._warn_if_thinking_burned(result, completion_tokens)
        return result

    def _translate_streaming(self, system_prompt, text, history=None):
        self._set_last_usage(0, 0)
        client, timeout = self._snapshot_client()
        base_kwargs = self._build_request_kwargs(
            system_prompt, text, stream=True, history=history
        )
        stream = self._open_stream(client, base_kwargs)

        deadline = time.monotonic() + timeout
        chunks = []
        prompt_tokens = 0
        completion_tokens = 0
        with stream:
            for chunk in stream:
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Translation exceeded {timeout}s total timeout"
                    )
                if hasattr(chunk, "usage") and chunk.usage:
                    prompt_tokens = chunk.usage.prompt_tokens or 0
                    completion_tokens = chunk.usage.completion_tokens or 0
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        chunks.append(delta.content)
        self._record_usage(prompt_tokens, completion_tokens)
        result = "".join(chunks).strip()
        if self._json_response:
            result = self._extract_json_translation(result)
        self._warn_if_thinking_burned(result, completion_tokens)
        return result
