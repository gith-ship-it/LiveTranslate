"""Multi-runtime ASR engine for Qwen3-ASR (0.6B & 1.7B)."""

from __future__ import annotations

import base64
import gc
import inspect
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from asr_audio_utils import (
    encode_wav_pcm16,
    iso_to_qwen3_language,
    normalize_iso_language,
    parse_qwen3_asr_output,
)
from asr_process_utils import (
    SubprocessPrematureExit as _SubprocessPrematureExit,
    allocate_free_port as _allocate_free_port,
    attach_windows_kill_on_close_job as _attach_windows_kill_on_close_job,
    build_managed_subprocess_env as _build_managed_subprocess_env,
    close_windows_handle as _close_windows_handle,
    format_exit_code as _format_exit_code,
    format_stderr_tail as _format_stderr_tail,
    is_loopback_url as _is_loopback_url,
    make_linux_pdeathsig_preexec as _make_linux_pdeathsig_preexec,
    normalize_openai_server_url as _shared_normalize_openai_server_url,
    probe_server_health as _probe_server_health,
    start_stderr_drain as _start_stderr_drain,
    terminate_process as _terminate_process,
)
from translator import LANGUAGE_DISPLAY, make_openai_client

log = logging.getLogger("LiveTranslate.ASR.Qwen3")

QWEN3_MODEL_SIZES = ("0.6b", "1.7b")
DEFAULT_QWEN3_MODEL_SIZE = "0.6b"
QWEN3_RUNTIMES = ("auto", "llama-server", "transformers", "sherpa-onnx")
QWEN3_DEFAULT_SERVER_URL = "http://127.0.0.1:8081/v1"
QWEN3_HF_REPOS = {
    "0.6b": "Qwen/Qwen3-ASR-0.6B-hf",
    "1.7b": "Qwen/Qwen3-ASR-1.7B-hf",
}
QWEN3_GGUF_REPOS = {
    "0.6b": "ggml-org/Qwen3-ASR-0.6B-GGUF",
    "1.7b": "ggml-org/Qwen3-ASR-1.7B-GGUF",
}
QWEN3_GGUF_FILES = {
    "0.6b": (
        "Qwen3-ASR-0.6B-Q8_0.gguf",
        "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf",
    ),
    "1.7b": (
        "Qwen3-ASR-1.7B-Q8_0.gguf",
        "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf",
    ),
}

LANGUAGE_NAMES = {
    **LANGUAGE_DISPLAY,
    "fil": "Filipino",
    "tl": "Filipino",
    "fa": "Persian",
    "mk": "Macedonian",
    "auto": "auto",
}

_SAMPLE_RATE = 16000
_MIN_AUDIO_SECONDS = 0.5
_MIN_AUDIO_SAMPLES = int(round(_SAMPLE_RATE * _MIN_AUDIO_SECONDS))
_SERVER_STARTUP_TIMEOUT = 60.0
_MAX_NEW_TOKENS = 256


def normalize_qwen3_model_size(size: str | None) -> str:
    """Normalize a Qwen3-ASR size string or model ID to '0.6b' or '1.7b'."""
    if not size:
        return DEFAULT_QWEN3_MODEL_SIZE
    raw = str(size).strip().lower()
    if not raw:
        return DEFAULT_QWEN3_MODEL_SIZE
    if raw in QWEN3_MODEL_SIZES:
        return raw
    if "1.7b" in raw or "1_7b" in raw or raw == "1.7":
        return "1.7b"
    if "0.6b" in raw or "0_6b" in raw or raw == "0.6":
        return "0.6b"
    return DEFAULT_QWEN3_MODEL_SIZE


def _normalize_openai_server_url(server_url: str) -> str:
    return _shared_normalize_openai_server_url(
        server_url, default_url=QWEN3_DEFAULT_SERVER_URL
    )


def _probe_qwen3_server(
    server_url: str, proxy: str = "none", timeout: float = 2.0
) -> bool:
    return _probe_server_health(
        server_url,
        proxy=proxy,
        timeout=timeout,
        paths=("/health", "/ready"),
    )


def _get_cache_dir() -> Path:
    try:
        import model_manager

        get_cache = getattr(model_manager, "get_cache_dir", None)
        if callable(get_cache):
            return Path(get_cache())
        models_dir = getattr(model_manager, "MODELS_DIR", None)
        if models_dir is not None:
            return Path(models_dir)
    except Exception:
        pass
    return Path(__file__).resolve().parent / "models"


def _find_llama_server_executable() -> str | None:
    try:
        import model_manager

        fn = getattr(model_manager, "get_llama_server_path", None)
        if callable(fn):
            found = fn()
            if found and Path(found).is_file():
                return str(found)
    except Exception:
        pass

    for name in ("llama-server", "llama-server.exe"):
        found = shutil.which(name)
        if found:
            return found

    base = _get_cache_dir() / "llama-cpp"
    if base.is_dir():
        for rel in (
            "llama-server.exe",
            "llama-server",
            os.path.join("bin", "llama-server.exe"),
            os.path.join("bin", "llama-server"),
        ):
            candidate = base / rel
            if candidate.is_file():
                return str(candidate)
        for child in sorted(base.iterdir()):
            if not child.is_dir():
                continue
            for exe_name in ("llama-server.exe", "llama-server"):
                candidate = child / exe_name
                if candidate.is_file():
                    return str(candidate)
    return None


def _resolve_gguf_pair_in_dir(
    directory: Path, model_size: str
) -> tuple[str, str] | None:
    if not directory.is_dir():
        return None
    size = normalize_qwen3_model_size(model_size)
    decoder_name, mmproj_name = QWEN3_GGUF_FILES[size]
    exact_decoder = directory / decoder_name
    exact_mmproj = directory / mmproj_name
    if exact_decoder.is_file() and exact_mmproj.is_file():
        return (str(exact_decoder), str(exact_mmproj))

    ggufs = sorted(p for p in directory.glob("*.gguf") if p.is_file())
    if len(ggufs) < 2:
        return None
    mmprojs = [p for p in ggufs if "mmproj" in p.name.lower()]
    decoders = [p for p in ggufs if "mmproj" not in p.name.lower()]
    if decoders and mmprojs:
        return (str(decoders[0]), str(mmprojs[0]))
    return None


def _find_gguf_paths(
    model_size: str = DEFAULT_QWEN3_MODEL_SIZE, model_path: str | None = None
) -> tuple[str, str] | None:
    size = normalize_qwen3_model_size(model_size)
    decoder_name, mmproj_name = QWEN3_GGUF_FILES[size]

    if model_path:
        p = Path(model_path)
        if p.is_file() and p.suffix.lower() == ".gguf":
            parent = p.parent
            if "mmproj" in p.name.lower():
                exact_dec = parent / decoder_name
                if exact_dec.is_file():
                    return (str(exact_dec), str(p))
                decoders = sorted(
                    cand
                    for cand in parent.glob("*.gguf")
                    if cand.is_file() and "mmproj" not in cand.name.lower()
                )
                if decoders:
                    return (str(decoders[0]), str(p))
            else:
                exact_mm = parent / mmproj_name
                if exact_mm.is_file():
                    return (str(p), str(exact_mm))
                mmprojs = sorted(
                    cand
                    for cand in parent.glob("*.gguf")
                    if cand.is_file() and "mmproj" in cand.name.lower()
                )
                if mmprojs:
                    return (str(p), str(mmprojs[0]))
        elif p.is_dir():
            pair = _resolve_gguf_pair_in_dir(p, size)
            if pair is not None:
                return pair

    try:
        import model_manager

        fn = getattr(model_manager, "get_qwen3_gguf_paths", None)
        if callable(fn):
            found = fn(size)
            if (
                found
                and isinstance(found, (tuple, list))
                and len(found) == 2
                and Path(found[0]).is_file()
                and Path(found[1]).is_file()
            ):
                return (str(found[0]), str(found[1]))
    except Exception:
        pass

    cache_dir = _get_cache_dir()
    direct_dir = cache_dir / "qwen3-asr" / f"{size}-gguf"
    pair = _resolve_gguf_pair_in_dir(direct_dir, size)
    if pair is not None:
        return pair

    gguf_repo = QWEN3_GGUF_REPOS[size]
    hf_snaps = (
        cache_dir
        / "huggingface"
        / "hub"
        / f"models--{gguf_repo.replace('/', '--')}"
        / "snapshots"
    )
    if hf_snaps.is_dir():
        for snap in sorted(hf_snaps.iterdir(), reverse=True):
            pair = _resolve_gguf_pair_in_dir(snap, size)
            if pair is not None:
                return pair
    return None


def _is_valid_hf_dir(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    if (path / "model.safetensors").is_file():
        return True
    return any(path.glob("*.safetensors")) or any(path.glob("*.bin"))


def _find_hf_dir(
    model_size: str = DEFAULT_QWEN3_MODEL_SIZE,
    model_path: str | None = None,
    hub: str = "hf",
) -> str | None:
    size = normalize_qwen3_model_size(model_size)

    if model_path:
        p = Path(model_path)
        if _is_valid_hf_dir(p):
            return str(p)

    try:
        import model_manager

        fn = getattr(model_manager, "get_qwen3_hf_dir", None)
        if callable(fn):
            try:
                found = fn(size, hub=hub)
            except TypeError:
                found = fn(size)
            if found and _is_valid_hf_dir(Path(found)):
                return str(found)
    except Exception:
        pass

    cache_dir = _get_cache_dir()
    direct_hf = cache_dir / "qwen3-asr" / f"{size}-hf"
    if _is_valid_hf_dir(direct_hf):
        return str(direct_hf)

    hf_repo = QWEN3_HF_REPOS[size]
    hf_snaps = (
        cache_dir
        / "huggingface"
        / "hub"
        / f"models--{hf_repo.replace('/', '--')}"
        / "snapshots"
    )
    if hf_snaps.is_dir():
        for snap in sorted(hf_snaps.iterdir(), reverse=True):
            if _is_valid_hf_dir(snap):
                return str(snap)

    ms_direct = cache_dir / "modelscope" / hf_repo
    if _is_valid_hf_dir(ms_direct):
        return str(ms_direct)
    ms_snaps = (
        cache_dir
        / "modelscope"
        / "models"
        / hf_repo.replace("/", "--")
        / "snapshots"
    )
    if ms_snaps.is_dir():
        for snap in sorted(ms_snaps.iterdir(), reverse=True):
            if _is_valid_hf_dir(snap):
                return str(snap)
    return None


def _resolve_sherpa_files(model_dir: Path) -> dict[str, Path] | None:
    if not model_dir.is_dir():
        return None

    conv_frontend = None
    for name in ("conv_frontend.onnx", "conv_frontend.int8.onnx"):
        cand = model_dir / name
        if cand.is_file():
            conv_frontend = cand
            break

    encoder = None
    for name in ("encoder.int8.onnx", "encoder.onnx"):
        cand = model_dir / name
        if cand.is_file():
            encoder = cand
            break
    if encoder is None:
        enc_cands = sorted(p for p in model_dir.glob("encoder*.onnx") if p.is_file())
        if enc_cands:
            encoder = enc_cands[0]

    decoder = None
    for name in ("decoder.int8.onnx", "decoder.onnx"):
        cand = model_dir / name
        if cand.is_file():
            decoder = cand
            break
    if decoder is None:
        dec_cands = sorted(p for p in model_dir.glob("decoder*.onnx") if p.is_file())
        if dec_cands:
            decoder = dec_cands[0]

    tokenizer: Path | None = None
    tok_subdir = model_dir / "tokenizer"
    if tok_subdir.is_dir():
        tokenizer = tok_subdir
    elif any(
        (model_dir / f).is_file()
        for f in ("vocab.json", "tokenizer.json", "tokenizer_config.json", "tokens.txt")
    ):
        tokenizer = model_dir

    if conv_frontend and encoder and decoder and tokenizer:
        return {
            "conv_frontend": conv_frontend,
            "encoder": encoder,
            "decoder": decoder,
            "tokenizer": tokenizer,
        }
    return None


def _find_sherpa_dir(
    model_size: str = DEFAULT_QWEN3_MODEL_SIZE, model_path: str | None = None
) -> str | None:
    size = normalize_qwen3_model_size(model_size)

    if model_path:
        p = Path(model_path)
        if _resolve_sherpa_files(p) is not None:
            return str(p)

    try:
        import model_manager

        fn = getattr(model_manager, "get_qwen3_sherpa_dir", None)
        if callable(fn):
            try:
                found = fn(size)
            except TypeError:
                found = fn()
            if found and _resolve_sherpa_files(Path(found)) is not None:
                return str(found)
    except Exception:
        pass

    qwen_dir = _get_cache_dir() / "qwen3-asr"
    if qwen_dir.is_dir():
        direct = qwen_dir / f"{size}-sherpa"
        if _resolve_sherpa_files(direct) is not None:
            return str(direct)
        other_sizes = [s for s in QWEN3_MODEL_SIZES if s != size]
        candidates = sorted(
            d
            for d in qwen_dir.iterdir()
            if d.is_dir()
            and "sherpa" in d.name.lower()
            and not any(other in d.name.lower() for other in other_sizes)
            and _resolve_sherpa_files(d) is not None
        )
        preferred = [d for d in candidates if size in d.name.lower()]
        if preferred:
            return str(preferred[0])
        if candidates:
            return str(candidates[0])
    return None


def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio)
    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1).mean(axis=1)
    if np.issubdtype(arr.dtype, np.integer):
        if arr.dtype == np.uint8:
            arr = (arr.astype(np.float32) - 128.0) / 128.0
        else:
            scale = float(max(abs(np.iinfo(arr.dtype).min), np.iinfo(arr.dtype).max))
            arr = arr.astype(np.float32) / scale
    else:
        arr = np.nan_to_num(
            arr.astype(np.float32, copy=False),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


def _prepare_audio(audio: np.ndarray) -> np.ndarray:
    """Convert audio to mono float32 and tail-pad utterances shorter than 0.5s."""
    audio_f32 = _to_mono_float32(audio)
    if 0 < len(audio_f32) < _MIN_AUDIO_SAMPLES:
        pad = np.zeros(_MIN_AUDIO_SAMPLES - len(audio_f32), dtype=np.float32)
        audio_f32 = np.concatenate((audio_f32, pad))
    return audio_f32


def _get_field(obj, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_chat_content_and_reasoning(resp) -> tuple[str, str]:
    """Extract assistant content and optional reasoning_content from a chat completion."""
    if resp is None:
        return ("", "")
    if isinstance(resp, str):
        return (resp, "")
    choices = _get_field(resp, "choices", None)
    if not choices:
        text = _get_field(resp, "text", None)
        if text is None:
            text = _get_field(resp, "content", "")
        reasoning = (
            _get_field(resp, "reasoning_content", None)
            or _get_field(resp, "reasoning", None)
            or ""
        )
        return (str(text or ""), str(reasoning or ""))

    first = choices[0]
    msg = _get_field(first, "message", None)
    if msg is None:
        msg = _get_field(first, "delta", None) or first

    raw_content = _get_field(msg, "content", "")
    if isinstance(raw_content, list):
        parts: list[str] = []
        for part in raw_content:
            if isinstance(part, str):
                parts.append(part)
            else:
                parts.append(str(_get_field(part, "text", "") or ""))
        content = "".join(parts)
    else:
        content = str(raw_content or "")

    reasoning = _get_field(msg, "reasoning_content", None)
    if not reasoning:
        reasoning = _get_field(msg, "reasoning", None)
    if not reasoning:
        extra = getattr(msg, "model_extra", None)
        if isinstance(extra, dict):
            reasoning = extra.get("reasoning_content") or extra.get("reasoning")
    if not reasoning and hasattr(msg, "model_dump"):
        try:
            dumped = msg.model_dump()
            if isinstance(dumped, dict):
                reasoning = dumped.get("reasoning_content") or dumped.get("reasoning")
        except Exception:
            pass
    return (content, str(reasoning or ""))


class Qwen3ASREngine:
    """Multi-runtime ASR engine for Qwen3-ASR 0.6B and 1.7B."""

    def __init__(
        self,
        model_size: str = DEFAULT_QWEN3_MODEL_SIZE,
        model_path: str | None = None,
        device: str = "cuda",
        language: str = "auto",
        runtime: str = "auto",
        hub: str = "hf",
        server_url: str = QWEN3_DEFAULT_SERVER_URL,
        api_key: str = "",
        proxy: str = "none",
        timeout: float = 30.0,
    ):
        if runtime not in QWEN3_RUNTIMES:
            raise ValueError(
                f"Unsupported Qwen3-ASR runtime: {runtime!r}. "
                f"Expected one of {QWEN3_RUNTIMES}."
            )

        self.model_size = normalize_qwen3_model_size(model_size)
        self.model_path = model_path
        self.device = device or "cuda"
        self.language = str(language).strip() if language else "auto"
        self.runtime = runtime
        self.active_runtime: str | None = None
        self.hub = hub or "hf"
        self.server_url = server_url or QWEN3_DEFAULT_SERVER_URL
        self.api_key = api_key or ""
        self.proxy = proxy or "none"
        self.timeout = float(timeout)

        self._server_proc: subprocess.Popen | None = None
        self._job_handle = None
        self._openai_client = None
        self._active_server_url: str | None = None
        self._model = None
        self._processor = None
        self._torch_device: str | None = None
        self._torch_dtype = None
        self._recognizer = None
        self._closed = False

        self._initialize_runtime()

    def _effective_server_proxy(self) -> str:
        """Bypass ambient/configured proxy for loopback llama-server instances."""
        if _is_loopback_url(self.server_url):
            return "none"
        return self.proxy

    def _initialize_runtime(self) -> None:
        if self.runtime == "llama-server":
            self._init_llama_server(allow_spawn=True)
            return
        if self.runtime == "transformers":
            try:
                hf_dir = _find_hf_dir(self.model_size, self.model_path, hub=self.hub)
            except TypeError:
                hf_dir = _find_hf_dir(self.model_size, self.model_path)
            hf_dir = hf_dir or self.model_path or QWEN3_HF_REPOS[self.model_size]
            self._init_transformers(hf_dir)
            return
        if self.runtime == "sherpa-onnx":
            sherpa_dir = _find_sherpa_dir(self.model_size, self.model_path)
            if not sherpa_dir:
                raise RuntimeError(
                    f"Qwen3-ASR ({self.model_size}) sherpa-onnx runtime requires a local "
                    "ONNX directory containing conv_frontend.onnx, encoder(.int8).onnx, "
                    "decoder(.int8).onnx, and a tokenizer directory."
                )
            self._init_sherpa_onnx(sherpa_dir)
            return

        # runtime == "auto": resolve across available backends in priority order.
        notes: list[str] = []
        decoder_name, mmproj_name = QWEN3_GGUF_FILES[self.model_size]
        hf_repo = QWEN3_HF_REPOS[self.model_size]

        # 1. Reachable OpenAI-compatible server at server_url
        if _probe_qwen3_server(
            self.server_url, proxy=self._effective_server_proxy(), timeout=2.0
        ):
            self._attach_llama_server(self.server_url)
            return
        notes.append(f"llama-server not reachable at {self.server_url}")

        # 2. Local llama-server executable + cached GGUF decoder/mmproj pair
        exe = _find_llama_server_executable()
        gguf_pair = _find_gguf_paths(self.model_size, self.model_path)
        if exe and gguf_pair:
            self._spawn_llama_server(exe, gguf_pair[0], gguf_pair[1])
            return
        if not exe:
            notes.append("llama-server executable not found in models/llama-cpp or PATH")
        if not gguf_pair:
            notes.append(
                f"GGUF pair ({decoder_name} + {mmproj_name}) not found in cache"
            )

        # 3. Native transformers>=5.13.0 (Qwen3ASRForConditionalGeneration) + cached -hf dir
        try:
            hf_dir = _find_hf_dir(self.model_size, self.model_path, hub=self.hub)
        except TypeError:
            hf_dir = _find_hf_dir(self.model_size, self.model_path)
        if hf_dir:
            try:
                import transformers

                if hasattr(transformers, "Qwen3ASRForConditionalGeneration"):
                    self._init_transformers(hf_dir)
                    return
                notes.append(
                    "transformers is installed but lacks Qwen3ASRForConditionalGeneration "
                    "(requires transformers>=5.13.0)"
                )
            except ImportError:
                notes.append("transformers package is not installed")
        else:
            notes.append(f"valid HuggingFace checkpoint ({hf_repo}) not found in cache")

        # 4. sherpa_onnx (OfflineRecognizer.from_qwen3_asr) + cached sherpa dir
        sherpa_dir = _find_sherpa_dir(self.model_size, self.model_path)
        if sherpa_dir:
            try:
                import sherpa_onnx

                offline_cls = getattr(sherpa_onnx, "OfflineRecognizer", None)
                if callable(getattr(offline_cls, "from_qwen3_asr", None)):
                    self._init_sherpa_onnx(sherpa_dir)
                    return
                notes.append(
                    "sherpa-onnx is installed but lacks OfflineRecognizer.from_qwen3_asr"
                )
            except ImportError:
                notes.append("sherpa-onnx package is not installed")
        else:
            notes.append("local sherpa-onnx Qwen3-ASR ONNX directory not found in cache")

        detail = "; ".join(notes)
        raise RuntimeError(
            f"No usable runtime found for Qwen3-ASR {self.model_size.upper()} ({detail}). "
            "Configure one of the following setup paths:\n"
            f"  1. llama.cpp llama-server (recommended): start `llama-server` at "
            f"{self.server_url}, or download `llama-server` into models/llama-cpp "
            f"alongside `{decoder_name}` and `{mmproj_name}` in "
            f"models/qwen3-asr/{self.model_size}-gguf.\n"
            "  2. HuggingFace Transformers: install `transformers>=5.13.0` "
            "(with Qwen3ASRForConditionalGeneration) and download "
            f"`{hf_repo}`.\n"
            "  3. sherpa-onnx: install `sherpa-onnx` with OfflineRecognizer.from_qwen3_asr "
            "and place exported ONNX + tokenizer files under "
            f"models/qwen3-asr/{self.model_size}-sherpa."
        )

    def _init_llama_server(self, allow_spawn: bool = True) -> None:
        if _probe_qwen3_server(
            self.server_url, proxy=self._effective_server_proxy(), timeout=2.0
        ):
            self._attach_llama_server(self.server_url)
            return

        if allow_spawn:
            exe = _find_llama_server_executable()
            gguf_pair = _find_gguf_paths(self.model_size, self.model_path)
            if exe and gguf_pair:
                self._spawn_llama_server(exe, gguf_pair[0], gguf_pair[1])
                return

        decoder_name, mmproj_name = QWEN3_GGUF_FILES[self.model_size]
        raise RuntimeError(
            f"Qwen3-ASR llama-server runtime unavailable: server not reachable at "
            f"{self.server_url}, and local `llama-server` executable + GGUF pair "
            f"(`{decoder_name}`, `{mmproj_name}`) were not both found."
        )

    def _attach_llama_server(self, server_url: str) -> None:
        api_base = _normalize_openai_server_url(server_url)
        self._active_server_url = api_base
        effective_proxy = "none" if _is_loopback_url(api_base) else self.proxy
        self._openai_client = make_openai_client(
            api_base,
            self.api_key,
            proxy=effective_proxy,
            timeout=self.timeout,
        )
        self.active_runtime = "llama-server"
        log.info(f"Qwen3-ASR ({self.model_size}) attached to llama-server: {api_base}")

    def _spawn_llama_server_once(
        self,
        exe_path: str,
        decoder_gguf: str,
        mmproj_gguf: str,
        *,
        use_gpu: bool,
        extra_env: dict[str, str] | None = None,
        stage_label: str = "gpu",
    ) -> None:
        port = _allocate_free_port()
        cmd = [
            exe_path,
            "-m",
            decoder_gguf,
            "--mmproj",
            mmproj_gguf,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            "4096",
            "-np",
            "1",
            "-ngl",
            "99" if use_gpu else "0",
            "--no-webui",
        ]
        if not use_gpu:
            cmd.append("--no-mmproj-offload")
        popen_kwargs: dict = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "env": _build_managed_subprocess_env(exe_path, extra_env=extra_env),
        }
        exe_dir = os.path.dirname(os.path.abspath(exe_path)) if exe_path else ""
        if exe_dir and os.path.isdir(exe_dir):
            popen_kwargs["cwd"] = exe_dir
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            preexec = _make_linux_pdeathsig_preexec()
            if preexec is not None:
                popen_kwargs["preexec_fn"] = preexec

        log.info(
            f"Starting managed llama-server [{stage_label}] for Qwen3-ASR "
            f"({self.model_size}) on 127.0.0.1:{port} (ngl={'99' if use_gpu else '0'})"
        )
        proc = subprocess.Popen(cmd, **popen_kwargs)
        self._server_proc = proc
        stderr_buf, stderr_thread = _start_stderr_drain(proc)

        base_url = f"http://127.0.0.1:{port}"
        api_base = f"{base_url}/v1"
        deadline = time.monotonic() + _SERVER_STARTUP_TIMEOUT
        ready = False
        try:
            self._job_handle = _attach_windows_kill_on_close_job(proc)
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    tail = _format_stderr_tail(stderr_buf, stderr_thread)
                    code_str = _format_exit_code(proc.returncode)
                    detail = f" | stderr: {tail}" if tail else ""
                    raise _SubprocessPrematureExit(
                        f"Managed llama-server [{stage_label}] exited "
                        f"prematurely with code {code_str}{detail}",
                        returncode=proc.returncode,
                        stderr_tail=tail,
                    )
                if _probe_qwen3_server(base_url, proxy="none", timeout=1.0):
                    ready = True
                    break
                time.sleep(0.25)

            if not ready:
                tail = _format_stderr_tail(stderr_buf, None)
                detail = f" | stderr: {tail}" if tail else ""
                raise RuntimeError(
                    f"Managed llama-server did not become ready within "
                    f"{_SERVER_STARTUP_TIMEOUT:.0f}s at {base_url}{detail}"
                )

            self._active_server_url = api_base
            self._openai_client = make_openai_client(
                api_base,
                "",
                proxy="none",
                timeout=self.timeout,
            )
            self.active_runtime = "llama-server"
            if not use_gpu:
                self.device = "cpu"
            log.info(
                f"Managed llama-server ready [{stage_label}] for Qwen3-ASR "
                f"({self.model_size}): {api_base} (pid={proc.pid})"
            )
        except BaseException:
            self._server_proc = None
            _terminate_process(proc)
            job = self._job_handle
            self._job_handle = None
            _close_windows_handle(job)
            raise

    def _spawn_llama_server(
        self, exe_path: str, decoder_gguf: str, mmproj_gguf: str
    ) -> None:
        wants_gpu = not str(getattr(self, "device", "cuda") or "cuda").strip().lower().startswith("cpu")
        if not wants_gpu:
            stages: list[tuple[str, bool, dict[str, str] | None]] = [
                ("cpu", False, None),
            ]
        else:
            stages = [
                ("gpu", True, None),
                (
                    "gpu-no-coopmat",
                    True,
                    {
                        "GGML_VK_DISABLE_COOPMAT": "1",
                        "GGML_VK_DISABLE_COOPMAT2": "1",
                    },
                ),
                ("cpu-fallback", False, None),
            ]

        last_exc: _SubprocessPrematureExit | None = None
        for idx, (stage_label, use_gpu, extra_env) in enumerate(stages):
            try:
                self._spawn_llama_server_once(
                    exe_path,
                    decoder_gguf,
                    mmproj_gguf,
                    use_gpu=use_gpu,
                    extra_env=extra_env,
                    stage_label=stage_label,
                )
                if idx > 0 and last_exc is not None:
                    log.warning(
                        f"llama-server recovered via [{stage_label}] after "
                        f"previous launch failure: {last_exc}"
                    )
                return
            except _SubprocessPrematureExit as exc:
                last_exc = exc
                if idx + 1 < len(stages):
                    next_label = stages[idx + 1][0]
                    log.warning(
                        f"{exc}; retrying managed llama-server with [{next_label}]"
                    )
                    continue
                raise

    def _init_transformers(self, model_src: str) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Qwen3-ASR transformers runtime requires PyTorch (`torch`)."
            ) from exc

        try:
            import transformers
        except ImportError as exc:
            raise RuntimeError(
                "Qwen3-ASR transformers runtime requires `transformers>=5.13.0`."
            ) from exc

        if not hasattr(transformers, "Qwen3ASRForConditionalGeneration"):
            version = getattr(transformers, "__version__", "unknown")
            raise RuntimeError(
                f"Installed transformers ({version}) does not provide "
                "Qwen3ASRForConditionalGeneration; upgrade to transformers>=5.13.0 "
                "for native Qwen3-ASR support."
            )

        use_cuda = (
            str(self.device).lower().startswith("cuda") and torch.cuda.is_available()
        )
        target_device = self.device if use_cuda else "cpu"
        bf16_supported = False
        if use_cuda:
            is_bf16_fn = getattr(torch.cuda, "is_bf16_supported", None)
            if callable(is_bf16_fn):
                try:
                    bf16_supported = bool(is_bf16_fn())
                except Exception:
                    bf16_supported = False
        if use_cuda:
            dtype = (
                getattr(torch, "bfloat16", torch.float16)
                if bf16_supported
                else torch.float16
            )
        else:
            dtype = torch.float32

        processor = transformers.AutoProcessor.from_pretrained(model_src)
        model = transformers.Qwen3ASRForConditionalGeneration.from_pretrained(
            model_src,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        if hasattr(model, "to"):
            model = model.to(target_device)
        if hasattr(model, "eval"):
            model.eval()

        self._processor = processor
        self._model = model
        self._torch_device = target_device
        self._torch_dtype = dtype
        self.active_runtime = "transformers"
        log.info(
            f"Qwen3-ASR ({self.model_size}) loaded via transformers from {model_src} "
            f"on {target_device} (dtype={dtype})"
        )

    def _init_sherpa_onnx(self, sherpa_dir: str) -> None:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "Qwen3-ASR sherpa-onnx runtime requires the `sherpa-onnx` package."
            ) from exc

        offline_cls = getattr(sherpa_onnx, "OfflineRecognizer", None)
        factory = getattr(offline_cls, "from_qwen3_asr", None)
        if not callable(factory):
            raise RuntimeError(
                "Installed sherpa-onnx does not provide OfflineRecognizer.from_qwen3_asr; "
                "upgrade sherpa-onnx for Qwen3-ASR support."
            )

        files = _resolve_sherpa_files(Path(sherpa_dir))
        if files is None:
            raise RuntimeError(
                f"Invalid sherpa-onnx Qwen3-ASR directory: {sherpa_dir} "
                "(expected conv_frontend.onnx, encoder(.int8).onnx, "
                "decoder(.int8).onnx, and tokenizer directory)"
            )

        provider = "cuda" if str(self.device).lower().startswith("cuda") else "cpu"

        def _build_kwargs(prov: str) -> dict:
            kwargs: dict = {
                "conv_frontend": str(files["conv_frontend"]),
                "encoder": str(files["encoder"]),
                "decoder": str(files["decoder"]),
                "tokenizer": str(files["tokenizer"]),
                "provider": prov,
            }
            extras = {
                "num_threads": 4,
                "max_new_tokens": _MAX_NEW_TOKENS,
            }
            try:
                sig = inspect.signature(factory)
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                for key, val in extras.items():
                    if has_var_kw or key in sig.parameters:
                        kwargs[key] = val
            except (TypeError, ValueError):
                kwargs.update(extras)
            return kwargs

        try:
            recognizer = factory(**_build_kwargs(provider))
        except Exception as exc:
            if provider != "cuda":
                raise
            log.warning(
                f"sherpa-onnx CUDA provider failed ({exc}); falling back to CPU"
            )
            provider = "cpu"
            recognizer = factory(**_build_kwargs(provider))

        self._recognizer = recognizer
        self.active_runtime = "sherpa-onnx"
        log.info(
            f"Qwen3-ASR ({self.model_size}) loaded via sherpa-onnx from {sherpa_dir} "
            f"(provider={provider})"
        )

    def set_language(self, language: str) -> None:
        old = self.language
        self.language = str(language).strip() if language else "auto"
        log.info(f"Qwen3-ASR language: {old} -> {self.language}")

    def set_input_padding(self, pad_seconds) -> None:
        pass

    def to_device(self, device: str) -> bool:
        return False

    @staticmethod
    def _resolve_detected_language(
        parsed_lang: str, canonical_lang: str | None, eff_lang: str
    ) -> str:
        if parsed_lang:
            return parsed_lang
        if canonical_lang:
            norm = normalize_iso_language(canonical_lang)
            if norm and norm != "auto":
                return norm
        eff_norm = normalize_iso_language(eff_lang)
        if eff_norm and eff_norm != "auto":
            return eff_norm
        return "auto"

    def transcribe(
        self, audio: np.ndarray, language: str | None = None
    ) -> dict | None:
        """Transcribe 16kHz audio using the active Qwen3-ASR runtime."""
        if self._closed:
            raise RuntimeError("Qwen3ASREngine is closed")

        arr = np.asarray(audio)
        if arr.size == 0:
            return None

        audio_f32 = _prepare_audio(arr)
        eff_lang = language if language is not None else self.language
        canonical_lang = iso_to_qwen3_language(eff_lang)

        if self.active_runtime == "llama-server":
            return self._transcribe_llama_server(audio_f32, canonical_lang, eff_lang)
        if self.active_runtime == "transformers":
            return self._transcribe_transformers(audio_f32, canonical_lang, eff_lang)
        if self.active_runtime == "sherpa-onnx":
            return self._transcribe_sherpa_onnx(audio_f32, canonical_lang, eff_lang)
        raise RuntimeError(
            f"Qwen3-ASR runtime not initialized: {self.active_runtime!r}"
        )

    def _transcribe_llama_server(
        self, audio_f32: np.ndarray, canonical_lang: str | None, eff_lang: str
    ) -> dict | None:
        if self._openai_client is None:
            raise RuntimeError("Qwen3-ASR llama-server client is closed")

        wav_bytes = encode_wav_pcm16(audio_f32, sample_rate=_SAMPLE_RATE)
        b64_audio = base64.b64encode(wav_bytes).decode("ascii")

        messages: list[dict] = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": b64_audio,
                            "format": "wav",
                        },
                    }
                ],
            }
        ]
        if canonical_lang:
            messages.append(
                {
                    "role": "assistant",
                    "content": f"language {canonical_lang}<asr_text>",
                }
            )

        resp = self._openai_client.chat.completions.create(
            model=QWEN3_HF_REPOS[self.model_size],
            messages=messages,
            temperature=0.0,
            max_tokens=_MAX_NEW_TOKENS,
        )
        content, reasoning = _extract_chat_content_and_reasoning(resp)
        clean_text, parsed_lang = parse_qwen3_asr_output(content, reasoning)
        if not clean_text:
            return None

        detected_lang = self._resolve_detected_language(
            parsed_lang, canonical_lang, eff_lang
        )
        return {
            "text": clean_text,
            "language": detected_lang,
            "language_name": LANGUAGE_NAMES.get(detected_lang, detected_lang),
        }

    def _decode_transformers_output(self, generated_ids) -> tuple[str, str]:
        decoded = None
        if hasattr(self._processor, "decode"):
            try:
                decoded = self._processor.decode(
                    generated_ids,
                    return_format="parsed",
                )
            except TypeError:
                decoded = self._processor.decode(generated_ids)
        elif hasattr(self._processor, "batch_decode"):
            decoded = self._processor.batch_decode(
                generated_ids,
                skip_special_tokens=False,
            )

        item = decoded[0] if isinstance(decoded, (list, tuple)) and decoded else decoded
        if isinstance(item, dict):
            raw_text = str(
                item.get("transcription")
                if item.get("transcription") is not None
                else item.get("text", "")
            )
            raw_lang = str(item.get("language") or "").strip()
            clean_text, parsed_lang = parse_qwen3_asr_output(raw_text)
            if not parsed_lang and raw_lang:
                _, parsed_lang = parse_qwen3_asr_output("", f"language {raw_lang}")
            return (clean_text, parsed_lang)

        if (
            item is not None
            and not isinstance(item, str)
            and (hasattr(item, "transcription") or hasattr(item, "text"))
        ):
            trans = getattr(item, "transcription", None)
            raw_text = str(
                trans if trans is not None else (getattr(item, "text", "") or "")
            )
            raw_lang = str(getattr(item, "language", "") or "").strip()
            clean_text, parsed_lang = parse_qwen3_asr_output(raw_text)
            if not parsed_lang and raw_lang:
                _, parsed_lang = parse_qwen3_asr_output("", f"language {raw_lang}")
            return (clean_text, parsed_lang)

        if item is None:
            return ("", "")
        return parse_qwen3_asr_output(str(item))

    def _transcribe_transformers(
        self, audio_f32: np.ndarray, canonical_lang: str | None, eff_lang: str
    ) -> dict | None:
        if self._model is None or self._processor is None:
            raise RuntimeError("Qwen3-ASR transformers model is not loaded")

        import torch

        inputs = self._processor.apply_transcription_request(
            audio=audio_f32,
            language=canonical_lang,
        )
        moved_inputs: dict = {}
        for key, value in inputs.items():
            if hasattr(value, "to"):
                if (
                    self._torch_dtype is not None
                    and hasattr(value, "is_floating_point")
                    and value.is_floating_point()
                ):
                    value = value.to(device=self._torch_device, dtype=self._torch_dtype)
                else:
                    value = value.to(device=self._torch_device)
            moved_inputs[key] = value

        with torch.inference_mode():
            outputs = self._model.generate(
                **moved_inputs,
                max_new_tokens=_MAX_NEW_TOKENS,
            )

        sequences = getattr(outputs, "sequences", outputs)
        generated_ids = sequences
        input_ids = moved_inputs.get("input_ids")
        if (
            input_ids is not None
            and hasattr(input_ids, "shape")
            and len(input_ids.shape) >= 2
            and hasattr(sequences, "shape")
            and len(sequences.shape) >= 2
        ):
            prompt_len = int(input_ids.shape[1])
            if int(sequences.shape[1]) > prompt_len:
                generated_ids = sequences[:, prompt_len:]

        clean_text, parsed_lang = self._decode_transformers_output(generated_ids)
        if not clean_text:
            return None

        detected_lang = self._resolve_detected_language(
            parsed_lang, canonical_lang, eff_lang
        )
        return {
            "text": clean_text,
            "language": detected_lang,
            "language_name": LANGUAGE_NAMES.get(detected_lang, detected_lang),
        }

    def _transcribe_sherpa_onnx(
        self, audio_f32: np.ndarray, canonical_lang: str | None, eff_lang: str
    ) -> dict | None:
        if self._recognizer is None:
            raise RuntimeError("Qwen3-ASR sherpa-onnx recognizer is not loaded")

        stream = self._recognizer.create_stream()
        stream.accept_waveform(_SAMPLE_RATE, audio_f32)
        if hasattr(self._recognizer, "decode_stream"):
            self._recognizer.decode_stream(stream)
        elif hasattr(self._recognizer, "decode"):
            self._recognizer.decode(stream)
        else:
            self._recognizer.decode_streams([stream])

        raw = getattr(stream, "result", None)
        if raw is None and hasattr(self._recognizer, "get_result"):
            raw = self._recognizer.get_result(stream)

        if isinstance(raw, str):
            raw_text = raw
            raw_lang = ""
        else:
            raw_text = str(getattr(raw, "text", raw) or "")
            raw_lang = str(
                getattr(raw, "lang", "") or getattr(raw, "language", "") or ""
            )

        clean_text, parsed_lang = parse_qwen3_asr_output(raw_text)
        if not parsed_lang and raw_lang:
            _, parsed_lang = parse_qwen3_asr_output("", f"language {raw_lang}")
        if not clean_text:
            return None

        detected_lang = self._resolve_detected_language(
            parsed_lang, canonical_lang, eff_lang
        )
        return {
            "text": clean_text,
            "language": detected_lang,
            "language_name": LANGUAGE_NAMES.get(detected_lang, detected_lang),
        }

    def close(self) -> None:
        """Terminate any managed subprocess, close HTTP clients, and free model memory."""
        self._closed = True

        proc = self._server_proc
        self._server_proc = None
        _terminate_process(proc)
        job = self._job_handle
        self._job_handle = None
        _close_windows_handle(job)

        client = self._openai_client
        self._openai_client = None
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

        had_torch_model = self._model is not None
        self._model = None
        self._processor = None
        self._recognizer = None
        gc.collect()

        if had_torch_model and "torch" in sys.modules:
            try:
                torch_mod = sys.modules["torch"]
                if torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
            except Exception:
                pass

    def unload(self) -> None:
        if not self._closed:
            self.close()
