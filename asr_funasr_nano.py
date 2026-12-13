import logging
import os
import re
import sys

import numpy as np
import torch

log = logging.getLogger("LiveTranslate.FunASR-Nano")

# Add bundled code to path so model.py can resolve its imports (ctc, tools.utils)
_NANO_DIR = os.path.join(os.path.dirname(__file__), "funasr_nano")

# Official Chinese language names expected by FunASRNano.get_prompt()
# ("语音转写成{language}：") across Fun-ASR-Nano-2512 and Fun-ASR-MLT-Nano-2512.
PROMPT_LANGUAGE_MAP = {
    "zh": "中文",
    "cmn": "中文",
    "en": "英文",
    "yue": "粤语",
    "ja": "日文",
    "ko": "韩文",
    "vi": "越南语",
    "id": "印尼语",
    "th": "泰语",
    "ms": "马来语",
    "fil": "菲律宾语",
    "tl": "菲律宾语",
    "ar": "阿拉伯语",
    "hi": "印地语",
    "bg": "保加利亚语",
    "hr": "克罗地亚语",
    "cs": "捷克语",
    "da": "丹麦语",
    "nl": "荷兰语",
    "et": "爱沙尼亚语",
    "fi": "芬兰语",
    "el": "希腊语",
    "hu": "匈牙利语",
    "ga": "爱尔兰语",
    "lv": "拉脱维亚语",
    "lt": "立陶宛语",
    "mt": "马耳他语",
    "pl": "波兰语",
    "pt": "葡萄牙语",
    "ro": "罗马尼亚语",
    "sk": "斯洛伐克语",
    "sl": "斯洛文尼亚语",
    "sv": "瑞典语",
}


def _map_prompt_language(language: str | None) -> str | None:
    """Map an ISO-639 language hint to Fun-ASR-Nano's Chinese prompt name."""
    if not language:
        return None
    norm = language.strip().lower().replace("_", "-")
    if not norm or norm == "auto":
        return None
    if norm in PROMPT_LANGUAGE_MAP:
        return PROMPT_LANGUAGE_MAP[norm]
    base = norm.split("-", 1)[0]
    return PROMPT_LANGUAGE_MAP.get(base)


def _resolve_llm_dtype(device: str) -> str:
    """Select Qwen3 LLM dtype for Fun-ASR-Nano without upcasting GPU weights to FP32."""
    if str(device).lower().startswith("cuda") and torch.cuda.is_available():
        is_bf16_supported = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(is_bf16_supported) and is_bf16_supported():
            return "bf16"
        return "fp16"
    return "fp32"


class FunASRNanoEngine:
    """Speech-to-text using Fun-ASR-Nano-2512 or Fun-ASR-MLT-Nano-2512."""

    def __init__(self, device="cuda", hub="ms", engine_type="funasr-nano"):
        if _NANO_DIR not in sys.path:
            sys.path.insert(0, _NANO_DIR)

        # Pre-register FunASRNano model class before AutoModel looks it up
        import model as _nano_model  # noqa: F401

        from funasr import AutoModel
        from model_manager import (
            ASR_MODEL_IDS,
            ensure_qwen_weights,
            get_local_model_path,
            neutralize_funasr_requirements,
        )

        model_name = ASR_MODEL_IDS[engine_type]
        local = get_local_model_path(engine_type, hub=hub)
        model = local or model_name

        if local:
            # Safety net; the download flow normally fetches these up-front.
            ensure_qwen_weights(local, hub=hub)
            neutralize_funasr_requirements(local)

        prev_cwd = os.getcwd()
        if local:
            os.chdir(local)
        try:
            self._model = AutoModel(
                model=model,
                trust_remote_code=True,
                device=device,
                hub=hub,
                disable_update=True,
            )
        finally:
            os.chdir(prev_cwd)
        self._device = getattr(self._model, "kwargs", {}).get("device", device)
        self.language = None
        log.info(
            f"{engine_type} loaded: {model_name} on {self._device} "
            f"(hub={hub}, llm_dtype={_resolve_llm_dtype(self._device)})"
        )

    def set_language(self, language: str):
        old = self.language
        self.language = language if language != "auto" else None
        log.info(f"Fun-ASR-Nano language: {old} -> {self.language}")

    def to_device(self, device: str):
        self._model.model.to(device)
        if hasattr(self._model, "kwargs") and isinstance(self._model.kwargs, dict):
            self._model.kwargs["device"] = device
        self._device = device
        log.info(
            f"Fun-ASR-Nano moved to {device} "
            f"(llm_dtype={_resolve_llm_dtype(self._device)})"
        )

    def unload(self):
        if hasattr(self, "_model") and self._model is not None:
            try:
                self._model.model.to("cpu")
            except Exception:
                pass
            self._model = None

    def transcribe(self, audio: np.ndarray) -> dict | None:
        """Transcribe audio segment (float32, 16kHz mono)."""
        if audio is None or audio.size == 0:
            return None

        if audio.ndim > 1:
            if min(audio.shape) == 1:
                audio = audio.reshape(-1)
            else:
                axis = 0 if audio.shape[0] <= audio.shape[1] else 1
                audio = audio.mean(axis=axis)

        audio_clipped = np.ascontiguousarray(
            np.clip(audio, -1.0, 1.0), dtype=np.float32
        )
        audio_tensor = torch.from_numpy(audio_clipped)

        kwargs = {
            "input": [audio_tensor],
            "batch_size": 1,
            "disable_pbar": True,
            "llm_dtype": _resolve_llm_dtype(self._device),
        }
        prompt_lang = _map_prompt_language(self.language)
        if prompt_lang:
            kwargs["language"] = prompt_lang

        with torch.inference_mode():
            result = self._model.generate(**kwargs)

        if not result or not result[0].get("text"):
            return None

        # "text" keeps punctuation; "text_tn" strips it all via regex
        text = result[0]["text"]

        # Clean special tags
        text = re.sub(r"<\|[^|]+\|>", "", text).strip()

        if not text or text == "sil":
            return None

        detected_lang = self.language or self._guess_language(text)

        log.debug(f"ASR: {text}")
        return {
            "text": text,
            "language": detected_lang,
            "language_name": detected_lang,
        }

    def _guess_language(self, text: str) -> str:
        cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        jp = sum(
            1 for c in text if "\u3040" <= c <= "\u30ff" or "\u31f0" <= c <= "\u31ff"
        )
        ko = sum(1 for c in text if "\uac00" <= c <= "\ud7af")
        total = len(text)
        if total == 0:
            return "auto"
        if jp > 0:
            return "ja"
        if ko > total * 0.3:
            return "ko"
        if cjk > total * 0.3:
            return "zh"
        return "en"
