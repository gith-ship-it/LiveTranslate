import contextlib
import hashlib
import inspect
import logging
import os
import re
import shutil
import stat
import uuid
import zipfile
from pathlib import Path

log = logging.getLogger("LiveTranslate.ModelManager")

_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


@contextlib.contextmanager
def _proxy_env(proxy: str):
    """Temporarily route all download backends through a proxy.

    proxy:
        "system" / "" / None -> leave ambient env & OS proxy untouched
        "none"               -> force-disable any proxy for this download
        a URL                -> send urllib/requests/httpx traffic through it

    Covers torch.hub (urllib), huggingface_hub and modelscope (requests),
    which all honor the *_PROXY env vars; urllib additionally gets an explicit
    opener so a previously cached default opener cannot bypass the setting.
    """
    import urllib.request

    if proxy in ("system", "", None):
        yield
        return
    saved_env: dict = {key: os.environ.get(key) for key in _PROXY_ENV_KEYS}
    saved_no_proxy = os.environ.get("NO_PROXY")
    saved_opener = getattr(urllib.request, "_opener", None)
    try:
        if proxy == "none":
            for key in _PROXY_ENV_KEYS:
                os.environ.pop(key, None)
            os.environ["NO_PROXY"] = "*"
            handler = urllib.request.ProxyHandler({})
        else:
            for key in _PROXY_ENV_KEYS:
                os.environ[key] = proxy
            os.environ.pop("NO_PROXY", None)
            handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        urllib.request.install_opener(urllib.request.build_opener(handler))
        log.info(f"Download proxy active: {proxy}")
        yield
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if saved_no_proxy is None:
            os.environ.pop("NO_PROXY", None)
        else:
            os.environ["NO_PROXY"] = saved_no_proxy
        urllib.request.install_opener(saved_opener)

APP_DIR = Path(__file__).parent
MODELS_DIR = APP_DIR / "models"

NEMOTRON_MODEL_ID = "nvidia/nemotron-3.5-asr-streaming-0.6b"
NEMOTRON_GGUF_FILENAME = "nemotron-3.5-asr-streaming-0.6b.q8_0.gguf"
_NEMOTRON_SHERPA_PREFIX = "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b"
_NEMOTRON_SHERPA_REQUIRED_FILES = (
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
)

NEMO_SPEECH_RELEASE_TAG = "v0.3.1"
NEMO_SPEECH_WIN_VULKAN_URL = (
    "https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.1/"
    "nemo-speech-0.3.1-windows-x86_64-vulkan.zip"
)
NEMO_SPEECH_WIN_VULKAN_SHA256 = (
    "3427c6c73003fbb68faa6ff1c0a71adabf22a1814688da6bde05ed8a144a91ea"
)

LLAMA_CPP_RELEASE_TAG = "b11985"
LLAMA_CPP_WIN_VULKAN_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b11985/"
    "llama-b11985-bin-win-vulkan-x64.zip"
)
LLAMA_CPP_WIN_VULKAN_SHA256 = (
    "3aebe02c5c8f0ed7bd8a32b967413b76c8b9a6127319c4dc46103511835c08f5"
)

QWEN3_MODEL_PROFILES = {
    "0.6b": {
        "display_name": "Qwen3-ASR 0.6B",
        "hf_id": "Qwen/Qwen3-ASR-0.6B-hf",
        "ms_id": "Qwen/Qwen3-ASR-0.6B-hf",
        "gguf_repo": "ggml-org/Qwen3-ASR-0.6B-GGUF",
        "gguf_model": "Qwen3-ASR-0.6B-Q8_0.gguf",
        "gguf_mmproj": "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf",
        "estimated_gguf_bytes": 1_100_000_000,
        "estimated_hf_bytes": 1_680_000_000,
    },
    "1.7b": {
        "display_name": "Qwen3-ASR 1.7B",
        "hf_id": "Qwen/Qwen3-ASR-1.7B-hf",
        "ms_id": "Qwen/Qwen3-ASR-1.7B-hf",
        "gguf_repo": "ggml-org/Qwen3-ASR-1.7B-GGUF",
        "gguf_model": "Qwen3-ASR-1.7B-Q8_0.gguf",
        "gguf_mmproj": "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf",
        "estimated_gguf_bytes": 2_720_000_000,
        "estimated_hf_bytes": 4_380_000_000,
    },
}
QWEN3_MODEL_SIZES = ("0.6b", "1.7b")
DEFAULT_QWEN3_MODEL = "0.6b"
_QWEN3_SHERPA_PREFIX = "sherpa-onnx-qwen3-asr"


def _models_dir() -> Path:
    return MODELS_DIR if isinstance(MODELS_DIR, Path) else Path(MODELS_DIR)


def get_cache_dir() -> Path:
    """Return the active model cache root directory (./models by default)."""
    return _models_dir()


ASR_MODEL_IDS = {
    "sensevoice": "iic/SenseVoiceSmall",
    "funasr-nano": "FunAudioLLM/Fun-ASR-Nano-2512",
    "funasr-mlt-nano": "FunAudioLLM/Fun-ASR-MLT-Nano-2512",
    "anime-whisper": "litagin/anime-whisper",
    "nemotron": NEMOTRON_MODEL_ID,
    "qwen3-asr": QWEN3_MODEL_PROFILES[DEFAULT_QWEN3_MODEL]["hf_id"],
}

FUNASR_MODEL_PROFILES = {
    "sensevoice-small": {
        "display_name": "SenseVoice Small",
        "family": "sensevoice",
        "legacy_engine": "sensevoice",
        "modelscope_id": "iic/SenseVoiceSmall",
        "huggingface_id": "FunAudioLLM/SenseVoiceSmall",
        "estimated_bytes": 940_000_000,
        "supports_padding": True,
        "supports_language": True,
    },
    "funasr-nano-2512": {
        "display_name": "Fun-ASR-Nano",
        "family": "funasr-nano",
        "legacy_engine": "funasr-nano",
        "modelscope_id": "FunAudioLLM/Fun-ASR-Nano-2512",
        "huggingface_id": "FunAudioLLM/Fun-ASR-Nano-2512",
        # includes the separately-fetched Qwen3-0.6B weights (~1.5GB)
        "estimated_bytes": 3_500_000_000,
        "supports_padding": False,
        "supports_language": True,
    },
    "funasr-mlt-nano-2512": {
        "display_name": "Fun-ASR-MLT-Nano",
        "family": "funasr-nano",
        "legacy_engine": "funasr-mlt-nano",
        "modelscope_id": "FunAudioLLM/Fun-ASR-MLT-Nano-2512",
        "huggingface_id": "FunAudioLLM/Fun-ASR-MLT-Nano-2512",
        # includes the separately-fetched Qwen3-0.6B weights (~1.5GB)
        "estimated_bytes": 3_500_000_000,
        "supports_padding": False,
        "supports_language": True,
    },
}

DEFAULT_FUNASR_MODEL = "sensevoice-small"

FUNASR_LEGACY_ENGINE_ALIASES = {
    "sensevoice": "sensevoice-small",
    "funasr-nano": "funasr-nano-2512",
    "funasr-mlt-nano": "funasr-mlt-nano-2512",
}

# HuggingFace repo ids for engines whose namespace differs from ModelScope.
# SenseVoice lives under `iic/` on ModelScope but `FunAudioLLM/` on HuggingFace.
ASR_MODEL_IDS_HF = {
    "sensevoice": "FunAudioLLM/SenseVoiceSmall",
    "nemotron": NEMOTRON_MODEL_ID,
    "qwen3-asr": QWEN3_MODEL_PROFILES[DEFAULT_QWEN3_MODEL]["hf_id"],
}


def normalize_qwen3_model_size(size: str | None) -> str:
    """Normalize Qwen3-ASR size strings to '0.6b' or '1.7b' (default '0.6b')."""
    raw = str(size or "").strip().lower()
    if raw in QWEN3_MODEL_PROFILES:
        return raw
    if "1.7b" in raw:
        return "1.7b"
    if "0.6b" in raw:
        return "0.6b"
    return DEFAULT_QWEN3_MODEL


def _validate_qwen3_model_size(model_size: str | None) -> str:
    raw = str(model_size or "").strip().lower()
    if raw in QWEN3_MODEL_PROFILES:
        return raw
    if raw in ("qwen3-asr-0.6b", "qwen3-asr-0.6b-hf", "qwen3-asr-0.6b-gguf"):
        return "0.6b"
    if raw in ("qwen3-asr-1.7b", "qwen3-asr-1.7b-hf", "qwen3-asr-1.7b-gguf"):
        return "1.7b"
    raise ValueError(
        f"Unsupported Qwen3-ASR model_size: {model_size!r} "
        "(expected '0.6b' or '1.7b')"
    )


def _parse_qwen3_spec(spec) -> tuple[str, str]:
    """Parse a Qwen3-ASR size/variant specifier into (size, variant).

    variant is one of 'auto', 'gguf', 'transformers', 'sherpa-onnx'.
    """
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        size = normalize_qwen3_model_size(spec[0])
        raw_variant = str(spec[1] or "").strip().lower()
    else:
        raw = str(spec or "").strip().lower()
        size = DEFAULT_QWEN3_MODEL
        raw_variant = ""
        if "1.7b" in raw:
            size = "1.7b"
        elif "0.6b" in raw:
            size = "0.6b"

        if ":" in raw:
            parts = [p.strip() for p in raw.split(":") if p.strip()]
            for part in parts:
                if part in QWEN3_MODEL_PROFILES:
                    size = part
                else:
                    raw_variant = part
        elif raw in ("gguf", "llama-server", "transformers", "hf", "sherpa-onnx", "sherpa", "auto"):
            raw_variant = raw
        elif raw.endswith(("-transformers", "_transformers", "-hf", "_hf")):
            raw_variant = "transformers"
        elif raw.endswith(("-gguf", "_gguf", "-llama-server", "_llama-server")):
            raw_variant = "gguf"
        elif raw.endswith(("-sherpa-onnx", "_sherpa-onnx", "-sherpa", "_sherpa")):
            raw_variant = "sherpa-onnx"

    if raw_variant in ("transformers", "hf"):
        variant = "transformers"
    elif raw_variant in ("gguf", "llama-server"):
        variant = "gguf"
    elif raw_variant in ("sherpa-onnx", "sherpa"):
        variant = "sherpa-onnx"
    else:
        variant = "auto"
    return size, variant


def qwen3_profile(model_size: str | None) -> dict:
    return QWEN3_MODEL_PROFILES[normalize_qwen3_model_size(model_size)]


def qwen3_display_name(model_size: str | None) -> str:
    return qwen3_profile(model_size)["display_name"]


def asr_model_id(
    engine_type: str, hub: str = "ms", funasr_model: str | None = None
) -> str:
    """Return the repo id for an engine on the given hub ('ms' or 'hf')."""
    if engine_type == "funasr":
        return funasr_model_id(funasr_model, hub)
    if engine_type in FUNASR_LEGACY_ENGINE_ALIASES:
        return funasr_model_id(FUNASR_LEGACY_ENGINE_ALIASES[engine_type], hub)
    if engine_type == "qwen3-asr":
        profile = qwen3_profile(funasr_model)
        return profile["hf_id"] if hub == "hf" else profile["ms_id"]
    if hub == "hf" and engine_type in ASR_MODEL_IDS_HF:
        return ASR_MODEL_IDS_HF[engine_type]
    return ASR_MODEL_IDS[engine_type]

ASR_DISPLAY_NAMES = {
    "funasr": "FunASR",
    "sensevoice": "SenseVoice Small",
    "funasr-nano": "Fun-ASR-Nano",
    "funasr-mlt-nano": "Fun-ASR-MLT-Nano",
    "whisper": "Whisper",
    "anime-whisper": "Anime-Whisper",
    "nemotron": "Nemotron 3.5 ASR",
    "qwen3-asr": "Qwen3-ASR",
    "openai-asr": "OpenAI API ASR",
    "remote-whisper": "Remote-Whisper",
    "remote": "Remote-Whisper",
}

_MODEL_SIZE_BYTES = {
    "silero-vad": 2_000_000,
    "sensevoice": 940_000_000,
    "funasr-nano": 1_050_000_000,
    "funasr-mlt-nano": 1_050_000_000,
    "whisper-tiny": 78_000_000,
    "whisper-base": 148_000_000,
    "whisper-small": 488_000_000,
    "whisper-medium": 1_530_000_000,
    "whisper-large-v3": 3_100_000_000,
    "whisper-large-v3-turbo": 1_620_000_000,
    "anime-whisper": 3_100_000_000,
    "nemotron": 742_000_000,
    "nemotron-hf": 2_500_000_000,
    "qwen3-asr": QWEN3_MODEL_PROFILES["0.6b"]["estimated_gguf_bytes"],
    "qwen3-asr-0.6b": QWEN3_MODEL_PROFILES["0.6b"]["estimated_gguf_bytes"],
    "qwen3-asr-0.6b-gguf": QWEN3_MODEL_PROFILES["0.6b"]["estimated_gguf_bytes"],
    "qwen3-asr-0.6b-hf": QWEN3_MODEL_PROFILES["0.6b"]["estimated_hf_bytes"],
    "qwen3-asr-1.7b": QWEN3_MODEL_PROFILES["1.7b"]["estimated_gguf_bytes"],
    "qwen3-asr-1.7b-gguf": QWEN3_MODEL_PROFILES["1.7b"]["estimated_gguf_bytes"],
    "qwen3-asr-1.7b-hf": QWEN3_MODEL_PROFILES["1.7b"]["estimated_hf_bytes"],
}

_WHISPER_SIZES = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]
WHISPER_SIZES = _WHISPER_SIZES
WHISPER_MODEL_SIZES = _WHISPER_SIZES

_WHISPER_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}
WHISPER_REPOS = _WHISPER_REPOS


def whisper_repo_id(model_size: str) -> str:
    """Return the HuggingFace repo id for a built-in faster-whisper size."""
    return _WHISPER_REPOS.get(model_size, f"Systran/faster-whisper-{model_size}")


def _whisper_hf_dir_name(model_size: str) -> str:
    org, name = whisper_repo_id(model_size).split("/", 1)
    return f"models--{org}--{name}"


_CACHE_MODELS = [
    ("SenseVoice Small", "funasr", "sensevoice-small"),
    ("Fun-ASR-Nano", "funasr", "funasr-nano-2512"),
    ("Fun-ASR-MLT-Nano", "funasr", "funasr-mlt-nano-2512"),
    ("Anime-Whisper", "anime-whisper"),
    ("Nemotron 3.5 ASR", "nemotron"),
    ("Qwen3-ASR 0.6B", "qwen3-asr", "0.6b"),
    ("Qwen3-ASR 1.7B", "qwen3-asr", "1.7b"),
]


def normalize_funasr_model_key(model_key: str | None) -> str:
    if model_key in FUNASR_MODEL_PROFILES:
        return model_key
    if model_key in FUNASR_LEGACY_ENGINE_ALIASES:
        return FUNASR_LEGACY_ENGINE_ALIASES[model_key]
    return DEFAULT_FUNASR_MODEL


def normalize_asr_engine_selection(
    engine_type: str | None, funasr_model: str | None = None
) -> tuple[str, str]:
    if engine_type in FUNASR_LEGACY_ENGINE_ALIASES:
        return "funasr", FUNASR_LEGACY_ENGINE_ALIASES[engine_type]
    if engine_type == "funasr":
        return "funasr", normalize_funasr_model_key(funasr_model)
    return engine_type or "funasr", normalize_funasr_model_key(funasr_model)


def migrate_funasr_settings(settings: dict | None) -> dict | None:
    if not settings:
        return settings
    engine, model_key = normalize_asr_engine_selection(
        settings.get("asr_engine"), settings.get("funasr_model")
    )
    settings["asr_engine"] = engine
    if engine == "funasr":
        settings["funasr_model"] = model_key
    else:
        settings.setdefault("funasr_model", DEFAULT_FUNASR_MODEL)
    return settings


def funasr_profile(model_key: str | None) -> dict:
    return FUNASR_MODEL_PROFILES[normalize_funasr_model_key(model_key)]


def funasr_model_options() -> list[tuple[str, str]]:
    return [
        (key, profile["display_name"])
        for key, profile in FUNASR_MODEL_PROFILES.items()
    ]


def funasr_display_name(model_key: str | None) -> str:
    return funasr_profile(model_key)["display_name"]


def funasr_supports_padding(model_key: str | None) -> bool:
    return bool(funasr_profile(model_key).get("supports_padding"))


def funasr_model_id(model_key: str | None, hub: str = "ms") -> str:
    profile = funasr_profile(model_key)
    return profile["huggingface_id"] if hub == "hf" else profile["modelscope_id"]


def _custom_whisper_path(value) -> Path | None:
    if not value or value in _WHISPER_SIZES:
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = APP_DIR / path
    return path


def is_faster_whisper_model_dir(path) -> bool:
    """True when path looks like a CTranslate2 faster-whisper model directory."""
    if not path:
        return False
    path = Path(path)
    return (
        path.is_dir()
        and (path / "model.bin").is_file()
        and (path / "config.json").is_file()
    )


def resolve_custom_whisper_model(value) -> str | None:
    path = _custom_whisper_path(value)
    if path and is_faster_whisper_model_dir(path):
        return str(path.resolve())
    return None


def _is_builtin_whisper_cache(path: Path) -> bool:
    parts = set(path.parts)
    return any(_whisper_hf_dir_name(s) in parts for s in _WHISPER_SIZES)


def _hf_snapshot_name(path: Path) -> str | None:
    """Return 'org/repo' for .../models--org--repo/snapshots/<hash>."""
    if path.parent.name != "snapshots":
        return None
    repo_dir = path.parent.parent
    if not repo_dir.name.startswith("models--"):
        return None

    encoded = repo_dir.name.removeprefix("models--")
    parts = encoded.split("--", 1)
    if len(parts) != 2 or not all(parts):
        return None
    return f"{parts[0]}/{parts[1]}"


def list_local_faster_whisper_models() -> list[dict]:
    """Scan ./models for user-provided faster-whisper model directories."""
    if not MODELS_DIR.exists():
        return []

    entries = []
    name_counts = {}
    seen = set()
    try:
        model_bins = list(MODELS_DIR.rglob("model.bin"))
    except (OSError, PermissionError):
        return []

    for model_bin in model_bins:
        model_dir = model_bin.parent
        if _is_builtin_whisper_cache(model_dir):
            continue
        if not is_faster_whisper_model_dir(model_dir):
            continue
        try:
            resolved = str(model_dir.resolve())
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)

        name = _hf_snapshot_name(model_dir) or model_dir.name
        name_counts[name] = name_counts.get(name, 0) + 1
        if name_counts[name] > 1:
            name = f"{name} ({model_dir.name[:8]})"
        entries.append({"name": name, "path": resolved})

    entries.sort(key=lambda item: item["name"].lower())
    return entries

def local_faster_whisper_display_name(path) -> str | None:
    """Return the same display name used by the local Whisper model selector."""
    resolved = resolve_custom_whisper_model(path)
    if not resolved:
        return None
    for item in list_local_faster_whisper_models():
        if item["path"] == resolved:
            return item["name"]
    return _hf_snapshot_name(Path(resolved)) or Path(resolved).name

def apply_cache_env():
    """Point all model caches to ./models/."""
    resolved = str(MODELS_DIR.resolve())
    os.environ["MODELSCOPE_CACHE"] = os.path.join(resolved, "modelscope")
    os.environ["HF_HOME"] = os.path.join(resolved, "huggingface")
    os.environ["TORCH_HOME"] = os.path.join(resolved, "torch")
    log.info(f"Cache env set: {resolved}")


def _has_silero_pkg() -> bool:
    """True when the silero-vad PyPI package (model bundled in wheel) is installed."""
    import importlib.util

    return importlib.util.find_spec("silero_vad") is not None


def is_silero_cached() -> bool:
    if _has_silero_pkg():
        return True
    torch_hub = MODELS_DIR / "torch" / "hub"
    return any(torch_hub.glob("snakers4_silero-vad*")) if torch_hub.exists() else False


_WEIGHT_SUFFIXES = (".pt", ".pth", ".bin", ".safetensors", ".onnx")
_INCOMPLETE_SUFFIXES = (".incomplete", ".part", ".tmp")
_QWEN_MIN_BYTES = 50_000_000


def _mtime_sort_key(path: Path) -> tuple[float, str]:
    try:
        return (path.stat().st_mtime, path.name)
    except OSError:
        return (0.0, path.name)


def _is_hidden_or_temp(rel_parts: tuple[str, ...]) -> bool:
    return any(part.startswith(".") for part in rel_parts)


def _dir_complete(
    model_dir: Path,
    min_bytes: int = 50_000_000,
    config_files: tuple[str, ...] | None = ("config.yaml", "config.json"),
    require_weights: bool = True,
    exclude_subdirs: tuple[str, ...] = (),
) -> bool:
    """True when model_dir has config, real resolved weights, and no broken/incomplete links."""
    if not model_dir.is_dir():
        return False
    if config_files:
        has_config = False
        for cfg in config_files:
            cfg_path = model_dir / cfg
            try:
                if cfg_path.is_file() and cfg_path.stat().st_size > 0:
                    has_config = True
                    break
            except OSError:
                continue
        if not has_config:
            return False

    total_bytes = 0
    has_weight_file = False
    try:
        entries = list(model_dir.rglob("*"))
    except OSError:
        return False

    for f in entries:
        try:
            rel_parts = f.relative_to(model_dir).parts
        except ValueError:
            continue
        if not rel_parts or _is_hidden_or_temp(rel_parts):
            continue
        if exclude_subdirs and rel_parts[0] in exclude_subdirs:
            continue
        if f.is_dir() and not f.is_symlink():
            continue
        if f.suffix in _INCOMPLETE_SUFFIXES or f.name.endswith(".lock"):
            continue
        try:
            if f.is_symlink():
                resolved = f.resolve()
                if resolved.suffix in _INCOMPLETE_SUFFIXES:
                    return False
                if not resolved.exists():
                    return False
                if resolved.is_dir():
                    continue
                size = resolved.stat().st_size
            else:
                size = f.stat().st_size
        except OSError:
            return False

        total_bytes += size
        if f.suffix in _WEIGHT_SUFFIXES and size > 0:
            has_weight_file = True

    if require_weights and not has_weight_file:
        return False
    return total_bytes >= min_bytes


def _is_nano_repo(model_dir: Path, repo_name: str = "") -> bool:
    if "nano" in repo_name.lower():
        return True
    if (model_dir / "Qwen3-0.6B").is_dir():
        return True
    cfg_path = model_dir / "config.yaml"
    if cfg_path.is_file():
        try:
            return "Qwen3-0.6B" in cfg_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return False
    return False


def _ms_candidate_dirs(org: str, name: str) -> list[Path]:
    """Return all existing ModelScope candidate directories for (org, name)."""
    ms_root = MODELS_DIR / "modelscope"
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add(path: Path):
        if not path.is_dir():
            return
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key not in seen:
            seen.add(key)
            candidates.append(path)

    for sub in (
        ms_root / org / name,
        ms_root / "models" / org / name,
        ms_root / "models" / org / name.replace(".", "___"),
        ms_root / "hub" / "models" / org / name,
        ms_root / "hub" / org / name,
    ):
        _add(sub)

    snap_root = ms_root / "models" / f"{org}--{name}" / "snapshots"
    if snap_root.is_dir():
        try:
            snaps = sorted(
                (d for d in snap_root.iterdir() if d.is_dir()),
                key=_mtime_sort_key,
                reverse=True,
            )
        except OSError:
            snaps = []
        for snap in snaps:
            _add(snap)

    return candidates


def _ms_repo_root(path: Path) -> Path:
    """Map a ModelScope >=1.38 snapshots/{rev} leaf back to its repo root."""
    if path.parent.name == "snapshots":
        return path.parent.parent
    return path


def _ms_cache_roots(org: str, name: str) -> list[Path]:
    """Return existing ModelScope repo root directories for size reporting and deletion."""
    ms_root = MODELS_DIR / "modelscope"
    candidates = [
        ms_root / org / name,
        ms_root / "models" / org / name,
        ms_root / "models" / org / name.replace(".", "___"),
        ms_root / "hub" / "models" / org / name,
        ms_root / "hub" / org / name,
        ms_root / "models" / f"{org}--{name}",
    ]
    roots: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        if not path.exists():
            continue
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key not in seen:
            seen.add(key)
            roots.append(path)
    return roots


def _ms_valid_dir(
    org: str,
    name: str,
    min_bytes: int = 50_000_000,
    config_files: tuple[str, ...] | None = ("config.yaml", "config.json"),
    require_qwen: bool | None = None,
) -> Path | None:
    """Return the newest complete ModelScope cache directory for (org, name), or None."""
    for candidate in _ms_candidate_dirs(org, name):
        is_nano = (
            require_qwen
            if require_qwen is not None
            else _is_nano_repo(candidate, repo_name=name)
        )
        exclude = ("Qwen3-0.6B",) if is_nano else ()
        if not _dir_complete(
            candidate,
            min_bytes=min_bytes,
            config_files=config_files,
            exclude_subdirs=exclude,
        ):
            continue
        if is_nano and not qwen_weights_present(
            candidate, min_bytes=min(min_bytes, _QWEN_MIN_BYTES)
        ):
            continue
        return candidate
    return None


def _ms_repo_complete(
    org: str,
    name: str,
    min_bytes: int = 50_000_000,
    require_qwen: bool | None = None,
) -> bool:
    """True if a ModelScope repo cache exists AND finished downloading."""
    return (
        _ms_valid_dir(
            org,
            name,
            min_bytes=min_bytes,
            require_qwen=require_qwen,
        )
        is not None
    )


def _ms_model_path(org, name):
    """Return the first valid/existing ModelScope cache path, or the default.

    Layouts by SDK version: {org}/{name} = <=1.37 with explicit cache_dir;
    models/{org}/{name} = 1.34~1.37 env-default cache, which >=1.38 keeps
    reusing as legacy even when cache_dir is passed (dots in names written
    as ___ by old SDKs); hub trees = older SDKs; models/{org}--{name}/
    snapshots/{revision} = >=1.38 fresh cache.
    """
    valid = _ms_valid_dir(org, name, require_qwen=False)
    if valid is not None:
        return valid
    candidates = _ms_candidate_dirs(org, name)
    if candidates:
        return candidates[0]
    return MODELS_DIR / "modelscope" / org / name


def _hf_valid_snapshot(
    org: str,
    name: str,
    min_bytes: int = 50_000_000,
    config_files: tuple[str, ...] | None = ("config.yaml", "config.json"),
    require_qwen: bool | None = None,
) -> Path | None:
    """Return the most recently modified complete HuggingFace snapshot, or None.

    A killed/aborted download leaves snapshot entries pointing at missing blobs
    (broken symlinks) or '.incomplete' blobs; treating that as cached makes the
    model load hang. Validate a snapshot where every file resolves (stat follows
    symlinks; a broken link raises) and the resolved bytes are substantial. This
    ignores orphan '.incomplete' blobs left behind by an earlier interrupted run.
    """
    snap_root = (
        MODELS_DIR / "huggingface" / "hub" / f"models--{org}--{name}" / "snapshots"
    )
    if not snap_root.is_dir():
        return None
    try:
        snaps = sorted(
            (d for d in snap_root.iterdir() if d.is_dir()),
            key=_mtime_sort_key,
            reverse=True,
        )
    except OSError:
        return None

    for snap in snaps:
        is_nano = (
            require_qwen
            if require_qwen is not None
            else _is_nano_repo(snap, repo_name=name)
        )
        exclude = ("Qwen3-0.6B",) if is_nano else ()
        if not _dir_complete(
            snap,
            min_bytes=min_bytes,
            config_files=config_files,
            exclude_subdirs=exclude,
        ):
            continue
        if is_nano and not qwen_weights_present(
            snap, min_bytes=min(min_bytes, _QWEN_MIN_BYTES)
        ):
            continue
        return snap
    return None


def _hf_repo_complete(
    org: str,
    name: str,
    min_bytes: int = 50_000_000,
    require_qwen: bool | None = None,
) -> bool:
    """True if a HuggingFace repo cache exists AND finished downloading."""
    return (
        _hf_valid_snapshot(
            org,
            name,
            min_bytes=min_bytes,
            require_qwen=require_qwen,
        )
        is not None
    )


def _is_valid_file(path: Path, min_bytes: int = 1) -> bool:
    """True when path resolves to a complete non-empty file (no broken/incomplete symlinks)."""
    if path.suffix in _INCOMPLETE_SUFFIXES or path.name.endswith(".lock"):
        return False
    try:
        if path.is_symlink():
            resolved = path.resolve()
            if resolved.suffix in _INCOMPLETE_SUFFIXES or not resolved.is_file():
                return False
            size = resolved.stat().st_size
        else:
            if not path.is_file():
                return False
            size = path.stat().st_size
    except OSError:
        return False
    return size >= min_bytes


def _is_valid_nemotron_hf_dir(model_dir: Path, min_bytes: int = 1) -> bool:
    if not model_dir.is_dir():
        return False
    if not _is_valid_file(model_dir / "config.json", min_bytes=1):
        return False
    has_weights = _is_valid_file(model_dir / "model.safetensors", min_bytes=min_bytes)
    if not has_weights and _is_valid_file(
        model_dir / "model.safetensors.index.json", min_bytes=1
    ):
        shards = list(model_dir.glob("model-*.safetensors"))
        has_weights = bool(shards) and all(
            _is_valid_file(shard, min_bytes=1) for shard in shards
        )
    if not has_weights:
        return False
    return _dir_complete(
        model_dir,
        min_bytes=min_bytes,
        config_files=("config.json",),
        require_weights=True,
    )


def _is_valid_nemotron_sherpa_dir(model_dir: Path) -> bool:
    if not model_dir.is_dir():
        return False
    return all(
        _is_valid_file(model_dir / fname, min_bytes=1)
        for fname in _NEMOTRON_SHERPA_REQUIRED_FILES
    )


def get_nemotron_gguf_path(min_bytes: int = 1) -> str | None:
    """Return cached path to nemotron-3.5-asr-streaming-0.6b.q8_0.gguf, or None."""
    direct = _models_dir() / "nemotron" / NEMOTRON_GGUF_FILENAME
    if _is_valid_file(direct, min_bytes=min_bytes):
        return str(direct)

    org, name = NEMOTRON_MODEL_ID.split("/", 1)
    snap_root = (
        _models_dir()
        / "huggingface"
        / "hub"
        / f"models--{org}--{name}"
        / "snapshots"
    )
    if not snap_root.is_dir():
        return None
    try:
        snaps = sorted(
            (d for d in snap_root.iterdir() if d.is_dir()),
            key=_mtime_sort_key,
            reverse=True,
        )
    except OSError:
        return None

    for snap in snaps:
        candidate = snap / NEMOTRON_GGUF_FILENAME
        if _is_valid_file(candidate, min_bytes=min_bytes):
            return str(candidate)
    return None


def get_nemotron_hf_dir(min_bytes: int = 1) -> str | None:
    """Return validated HuggingFace snapshot dir for Nemotron 3.5 ASR, or None."""
    org, name = NEMOTRON_MODEL_ID.split("/", 1)
    snap_root = (
        _models_dir()
        / "huggingface"
        / "hub"
        / f"models--{org}--{name}"
        / "snapshots"
    )
    if not snap_root.is_dir():
        return None
    try:
        snaps = sorted(
            (d for d in snap_root.iterdir() if d.is_dir()),
            key=_mtime_sort_key,
            reverse=True,
        )
    except OSError:
        return None

    for snap in snaps:
        if _is_valid_nemotron_hf_dir(snap, min_bytes=min_bytes):
            return str(snap)
    return None


def get_nemotron_sherpa_dir(chunk_ms: int = 560) -> str | None:
    """Return cached sherpa-onnx Nemotron 3.5 model dir, preferring matching chunk_ms."""
    nemotron_root = _models_dir() / "nemotron"
    if not nemotron_root.is_dir():
        return None
    try:
        candidates = sorted(
            (
                d
                for d in nemotron_root.iterdir()
                if d.is_dir()
                and (
                    d.name == _NEMOTRON_SHERPA_PREFIX
                    or d.name.startswith(f"{_NEMOTRON_SHERPA_PREFIX}-")
                )
            ),
            key=_mtime_sort_key,
            reverse=True,
        )
    except OSError:
        return None

    valid = [d for d in candidates if _is_valid_nemotron_sherpa_dir(d)]
    if not valid:
        return None

    if chunk_ms:
        pattern = re.compile(rf"(?:^|[^0-9]){int(chunk_ms)}(?:ms)?(?:$|[^0-9])")
        for d in valid:
            if pattern.search(d.name.lower()):
                return str(d)
    return str(valid[0])


def _find_llama_server_in_dir(root: Path) -> Path | None:
    if not root.is_dir():
        return None
    names = (
        ("llama-server.exe", "llama-server")
        if os.name == "nt"
        else ("llama-server", "llama-server.exe")
    )
    for rel_dir in (root, root / "bin"):
        for name in names:
            candidate = rel_dir / name
            if _is_valid_file(candidate, min_bytes=1):
                return candidate
    try:
        subdirs = sorted(
            (
                d
                for d in root.iterdir()
                if d.is_dir() and not d.name.startswith(".")
            ),
            key=_mtime_sort_key,
            reverse=True,
        )
    except OSError:
        return None
    for sub in subdirs:
        for rel_dir in (sub, sub / "bin"):
            for name in names:
                candidate = rel_dir / name
                if _is_valid_file(candidate, min_bytes=1):
                    return candidate
    return None


def _find_nemo_speech_in_dir(root: Path) -> Path | None:
    if not root.is_dir():
        return None
    names = ("nemo-speech.exe", "nemo-speech") if os.name == "nt" else ("nemo-speech", "nemo-speech.exe")
    for base in (root, root / "bin"):
        for name in names:
            cand = base / name
            if cand.is_file():
                return cand
    try:
        for name in names:
            matches = sorted(p for p in root.rglob(name) if p.is_file())
            if matches:
                return matches[0]
    except OSError:
        pass
    return None


def get_nemo_speech_path() -> str | None:
    """Return cached or installed nemo-speech executable path, or None."""
    nemo_dir = _models_dir() / "nemo-speech"
    found = _find_nemo_speech_in_dir(nemo_dir)
    if found is not None:
        return str(found)
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            win_default = Path(local_app) / "Programs" / "NeMoSpeech" / "bin" / "nemo-speech.exe"
            if win_default.is_file():
                return str(win_default)
    for name in ("nemo-speech", "nemo-speech.exe"):
        on_path = shutil.which(name)
        if on_path:
            return on_path
    return None


def get_llama_server_path() -> str | None:
    """Return cached llama-server executable path inside MODELS_DIR/llama-cpp, or None."""
    llama_dir = _models_dir() / "llama-cpp"
    found = _find_llama_server_in_dir(llama_dir)
    return str(found) if found is not None else None


def get_qwen3_gguf_paths(
    model_size: str = "0.6b", min_bytes: int = 1
) -> tuple[str, str] | None:
    """Return cached (model_gguf, mmproj_gguf) paths for Qwen3-ASR, or None."""
    size = normalize_qwen3_model_size(model_size)
    profile = QWEN3_MODEL_PROFILES[size]
    gguf_model = profile["gguf_model"]
    gguf_mmproj = profile["gguf_mmproj"]

    models_root = _models_dir()
    direct_dir = models_root / "qwen3-asr" / f"{size}-gguf"
    direct_model = direct_dir / gguf_model
    direct_mmproj = direct_dir / gguf_mmproj
    if _is_valid_file(direct_model, min_bytes=min_bytes) and _is_valid_file(
        direct_mmproj, min_bytes=min_bytes
    ):
        return str(direct_model), str(direct_mmproj)

    org, name = profile["gguf_repo"].split("/", 1)
    snap_root = (
        models_root
        / "huggingface"
        / "hub"
        / f"models--{org}--{name}"
        / "snapshots"
    )
    if not snap_root.is_dir():
        return None
    try:
        snaps = sorted(
            (d for d in snap_root.iterdir() if d.is_dir()),
            key=_mtime_sort_key,
            reverse=True,
        )
    except OSError:
        return None

    for snap in snaps:
        cand_model = snap / gguf_model
        cand_mmproj = snap / gguf_mmproj
        if _is_valid_file(cand_model, min_bytes=min_bytes) and _is_valid_file(
            cand_mmproj, min_bytes=min_bytes
        ):
            return str(cand_model), str(cand_mmproj)
    return None


def get_qwen3_hf_dir(
    model_size: str = "0.6b", hub: str = "hf", min_bytes: int = 1
) -> str | None:
    """Return validated HF/ModelScope checkpoint dir for Qwen3-ASR, or None.

    Uses require_qwen=False so Fun-ASR-Nano's embedded Qwen3-0.6B check never
    misfires on Qwen3-ASR checkpoints.
    """
    size = normalize_qwen3_model_size(model_size)
    profile = QWEN3_MODEL_PROFILES[size]
    hf_org, hf_name = profile["hf_id"].split("/", 1)
    ms_org, ms_name = profile["ms_id"].split("/", 1)

    def _try_hf() -> str | None:
        snap = _hf_valid_snapshot(
            hf_org,
            hf_name,
            min_bytes=min_bytes,
            config_files=("config.json",),
            require_qwen=False,
        )
        return str(snap) if snap is not None else None

    def _try_ms() -> str | None:
        ms_dir = _ms_valid_dir(
            ms_org,
            ms_name,
            min_bytes=min_bytes,
            config_files=("config.json",),
            require_qwen=False,
        )
        return str(ms_dir) if ms_dir is not None else None

    ordered = (_try_ms, _try_hf) if hub == "ms" else (_try_hf, _try_ms)
    for fn in ordered:
        found = fn()
        if found:
            return found

    direct_hf = _models_dir() / "qwen3-asr" / f"{size}-hf"
    if _dir_complete(
        direct_hf,
        min_bytes=min_bytes,
        config_files=("config.json",),
        require_weights=True,
    ):
        return str(direct_hf)
    return None


def _is_valid_qwen3_sherpa_dir(model_dir: Path) -> bool:
    if not model_dir.is_dir():
        return False
    has_conv = _is_valid_file(
        model_dir / "conv_frontend.onnx", min_bytes=1
    ) or _is_valid_file(model_dir / "conv_frontend.int8.onnx", min_bytes=1)
    if not has_conv:
        return False
    try:
        has_encoder = any(
            _is_valid_file(p, min_bytes=1) for p in model_dir.glob("encoder*.onnx")
        )
        has_decoder = any(
            _is_valid_file(p, min_bytes=1) for p in model_dir.glob("decoder*.onnx")
        )
    except OSError:
        return False
    if not (has_encoder and has_decoder):
        return False
    has_tokenizer = (
        (model_dir / "tokenizer").is_dir()
        or _is_valid_file(model_dir / "tokens.txt", min_bytes=1)
        or _is_valid_file(model_dir / "tokenizer.json", min_bytes=1)
        or _is_valid_file(model_dir / "tokenizer_config.json", min_bytes=1)
        or _is_valid_file(model_dir / "vocab.json", min_bytes=1)
    )
    return has_tokenizer


def _iter_qwen3_sherpa_dirs() -> list[Path]:
    models_root = _models_dir()
    found: list[Path] = []
    seen: set[str] = set()
    reserved = {f"{s}-gguf" for s in QWEN3_MODEL_PROFILES} | {
        f"{s}-hf" for s in QWEN3_MODEL_PROFILES
    }

    def _add(d: Path) -> None:
        try:
            key = str(d.resolve())
        except OSError:
            key = str(d)
        if key not in seen:
            seen.add(key)
            found.append(d)

    qwen3_root = models_root / "qwen3-asr"
    if qwen3_root.is_dir():
        try:
            children = sorted(
                (
                    d
                    for d in qwen3_root.iterdir()
                    if d.is_dir()
                    and not d.name.startswith(".")
                    and d.name.lower() not in reserved
                    and (
                        "sherpa" in d.name.lower()
                        or _is_valid_qwen3_sherpa_dir(d)
                    )
                ),
                key=_mtime_sort_key,
                reverse=True,
            )
        except OSError:
            children = []
        for child in children:
            _add(child)

    if models_root.is_dir():
        try:
            top_level = sorted(
                (
                    d
                    for d in models_root.iterdir()
                    if d.is_dir()
                    and not d.name.startswith(".")
                    and (
                        d.name.lower() == _QWEN3_SHERPA_PREFIX
                        or d.name.lower().startswith(f"{_QWEN3_SHERPA_PREFIX}-")
                    )
                ),
                key=_mtime_sort_key,
                reverse=True,
            )
        except OSError:
            top_level = []
        for child in top_level:
            _add(child)

    return found


def get_qwen3_sherpa_dir(model_size: str = "0.6b") -> str | None:
    """Return cached sherpa-onnx Qwen3-ASR directory for model_size, or None."""
    size = normalize_qwen3_model_size(model_size)
    other_sizes = [s for s in QWEN3_MODEL_PROFILES if s != size]

    exact_matches: list[Path] = []
    unsized_matches: list[Path] = []
    for candidate in _iter_qwen3_sherpa_dirs():
        if not _is_valid_qwen3_sherpa_dir(candidate):
            continue
        name_low = candidate.name.lower()
        if size in name_low:
            exact_matches.append(candidate)
        elif not any(other in name_low for other in other_sizes):
            unsized_matches.append(candidate)

    if exact_matches:
        return str(exact_matches[0])
    if unsized_matches:
        return str(unsized_matches[0])
    return None


def is_asr_cached(engine_type, model_size="medium", hub="ms") -> bool:
    if engine_type == "funasr" or engine_type in FUNASR_LEGACY_ENGINE_ALIASES:
        model_key = (
            FUNASR_LEGACY_ENGINE_ALIASES[engine_type]
            if engine_type in FUNASR_LEGACY_ENGINE_ALIASES
            else normalize_funasr_model_key(model_size)
        )
        is_nano = funasr_profile(model_key)["family"] == "funasr-nano"
        # Accept cache from either hub to avoid redundant downloads; the repo
        # namespace can differ between ModelScope and HuggingFace (SenseVoice).
        ms_org, ms_name = funasr_model_id(model_key, "ms").split("/")
        hf_org, hf_name = funasr_model_id(model_key, "hf").split("/")
        return _ms_repo_complete(
            ms_org, ms_name, require_qwen=is_nano
        ) or _hf_repo_complete(hf_org, hf_name, require_qwen=is_nano)
    if engine_type == "anime-whisper":
        # HF-only (not published to ModelScope). Validate snapshot completeness,
        # broken symlinks, config.json, and resolved weight bytes.
        model_id = ASR_MODEL_IDS[engine_type]
        org, name = model_id.split("/")
        return (
            _hf_valid_snapshot(
                org,
                name,
                min_bytes=50_000_000,
                config_files=("config.json",),
                require_qwen=False,
            )
            is not None
        )
    if engine_type == "nemotron":
        norm_variant = (
            str(model_size).strip().lower() if model_size is not None else ""
        )
        has_gguf = bool(get_nemotron_gguf_path())
        if has_gguf and os.name == "nt":
            has_gguf = bool(get_nemo_speech_path())
        if norm_variant in ("transformers", "hf"):
            return bool(get_nemotron_hf_dir())
        if norm_variant in ("gguf", "nemo-speech"):
            return has_gguf
        if norm_variant == "sherpa-onnx":
            return bool(get_nemotron_sherpa_dir())
        return bool(
            has_gguf
            or get_nemotron_hf_dir()
            or get_nemotron_sherpa_dir()
        )
    if engine_type == "qwen3-asr":
        size, variant = _parse_qwen3_spec(model_size)
        has_gguf = bool(get_qwen3_gguf_paths(size))
        if has_gguf and os.name == "nt":
            import shutil

            has_gguf = bool(get_llama_server_path() or shutil.which("llama-server"))
        if variant == "transformers":
            return bool(get_qwen3_hf_dir(size, hub=hub))
        if variant == "gguf":
            return has_gguf
        if variant == "sherpa-onnx":
            return bool(get_qwen3_sherpa_dir(size))
        return bool(
            has_gguf
            or get_qwen3_hf_dir(size, hub=hub)
            or get_qwen3_sherpa_dir(size)
        )
    elif engine_type == "whisper":
        if model_size not in _WHISPER_SIZES:
            return resolve_custom_whisper_model(model_size) is not None
        min_bytes = int(
            _MODEL_SIZE_BYTES.get(f"whisper-{model_size}", 50_000_000) * 0.5
        )
        org, name = whisper_repo_id(model_size).split("/", 1)
        return _hf_repo_complete(
            org,
            name,
            min_bytes=min_bytes,
            require_qwen=False,
        )
    return True


def get_missing_models(engine, model_size, hub) -> list:
    missing = []
    if not is_silero_cached():
        missing.append(
            {
                "name": "Silero VAD",
                "type": "silero-vad",
                "estimated_bytes": _MODEL_SIZE_BYTES["silero-vad"],
            }
        )
    if not is_asr_cached(engine, model_size, hub):
        if engine == "whisper" and model_size not in _WHISPER_SIZES:
            return missing
        if engine == "funasr" or engine in FUNASR_LEGACY_ENGINE_ALIASES:
            model_key = (
                FUNASR_LEGACY_ENGINE_ALIASES[engine]
                if engine in FUNASR_LEGACY_ENGINE_ALIASES
                else normalize_funasr_model_key(model_size)
            )
            profile = funasr_profile(model_key)
            key = f"funasr:{model_key}"
            display = profile["display_name"]
            estimated_bytes = profile["estimated_bytes"]
        elif engine == "whisper":
            key = engine if engine != "whisper" else f"whisper-{model_size}"
            display = f"Whisper {model_size}"
            estimated_bytes = _MODEL_SIZE_BYTES.get(key, 0)
        elif engine == "nemotron" and str(model_size or "").strip().lower() in (
            "transformers",
            "hf",
        ):
            key = "nemotron-hf"
            display = "Nemotron 3.5 ASR (HF)"
            estimated_bytes = _MODEL_SIZE_BYTES.get("nemotron-hf", 2_500_000_000)
        elif engine == "nemotron":
            key = "nemotron"
            has_gguf = bool(get_nemotron_gguf_path())
            needs_runtime = os.name == "nt" and get_nemo_speech_path() is None
            if has_gguf and needs_runtime:
                display = f"NeMo-Speech.cpp Runtime ({NEMO_SPEECH_RELEASE_TAG})"
                estimated_bytes = 22_500_000
            elif needs_runtime:
                display = "Nemotron 3.5 ASR (GGUF + Runtime)"
                estimated_bytes = _MODEL_SIZE_BYTES.get("nemotron", 742_000_000) + 22_500_000
            else:
                display = ASR_DISPLAY_NAMES.get(engine, engine)
                estimated_bytes = _MODEL_SIZE_BYTES.get(key, 0)
        elif engine == "qwen3-asr":
            size, variant = _parse_qwen3_spec(model_size)
            profile = QWEN3_MODEL_PROFILES[size]
            if variant == "transformers":
                missing.append(
                    {
                        "name": f"{profile['display_name']} (HF)",
                        "type": f"qwen3-asr-{size}-hf",
                        "estimated_bytes": profile["estimated_hf_bytes"],
                        "model_size": size,
                        "variant": "transformers",
                    }
                )
            else:
                missing.append(
                    {
                        "name": f"{profile['display_name']} (GGUF)",
                        "type": f"qwen3-asr-{size}-gguf",
                        "estimated_bytes": profile["estimated_gguf_bytes"],
                        "model_size": size,
                        "variant": "gguf",
                    }
                )
            return missing
        else:
            key = engine
            display = ASR_DISPLAY_NAMES.get(engine, engine)
            estimated_bytes = _MODEL_SIZE_BYTES.get(key, 0)
        missing.append(
            {
                "name": display,
                "type": key,
                "estimated_bytes": estimated_bytes,
            }
        )
    return missing


def get_local_model_path(
    engine_type,
    hub="ms",
    funasr_model: str | None = None,
    model_size: str | None = None,
):
    """Return local validated snapshot path if model is cached, else None.

    Checks the preferred hub first, then falls back to the other hub.
    Incomplete or broken caches are skipped so callers fall back cleanly.
    """
    if engine_type == "nemotron":
        return (
            get_nemotron_gguf_path()
            or get_nemotron_hf_dir()
            or get_nemotron_sherpa_dir()
        )
    if engine_type == "qwen3-asr":
        spec = model_size if model_size is not None else funasr_model
        size, variant = _parse_qwen3_spec(spec)
        if variant == "transformers":
            return get_qwen3_hf_dir(size, hub=hub)
        if variant == "gguf":
            gguf = get_qwen3_gguf_paths(size)
            return os.path.dirname(gguf[0]) if gguf else None
        if variant == "sherpa-onnx":
            return get_qwen3_sherpa_dir(size)
        gguf = get_qwen3_gguf_paths(size)
        if gguf:
            return os.path.dirname(gguf[0])
        return get_qwen3_hf_dir(size, hub=hub) or get_qwen3_sherpa_dir(size)
    is_nano = False
    config_files: tuple[str, ...] = ("config.yaml", "config.json")
    if engine_type == "funasr" or engine_type in FUNASR_LEGACY_ENGINE_ALIASES:
        model_key = (
            FUNASR_LEGACY_ENGINE_ALIASES[engine_type]
            if engine_type in FUNASR_LEGACY_ENGINE_ALIASES
            else normalize_funasr_model_key(funasr_model)
        )
        is_nano = funasr_profile(model_key)["family"] == "funasr-nano"
        config_files = ("config.yaml",)
        ms_org, ms_name = funasr_model_id(model_key, "ms").split("/")
        hf_org, hf_name = funasr_model_id(model_key, "hf").split("/")
    elif engine_type in ASR_MODEL_IDS:
        if engine_type == "anime-whisper":
            config_files = ("config.json",)
        ms_org, ms_name = asr_model_id(engine_type, "ms").split("/")
        hf_org, hf_name = asr_model_id(engine_type, "hf").split("/")
    else:
        return None

    def _try_ms(require_qwen: bool):
        local = _ms_valid_dir(
            ms_org,
            ms_name,
            config_files=config_files,
            require_qwen=require_qwen,
        )
        return str(local) if local is not None else None

    def _try_hf(require_qwen: bool):
        local = _hf_valid_snapshot(
            hf_org,
            hf_name,
            config_files=config_files,
            require_qwen=require_qwen,
        )
        return str(local) if local is not None else None

    ordered = (_try_ms, _try_hf) if hub == "ms" else (_try_hf, _try_ms)

    if is_nano:
        # Prefer a cache that already has both base weights and Qwen3-0.6B weights;
        # fall back to a valid base cache so download_asr()/ensure_qwen_weights()
        # can populate Qwen3-0.6B in place.
        for fn in ordered:
            found = fn(True)
            if found:
                return found

    for fn in ordered:
        found = fn(False)
        if found:
            return found
    return None


def download_silero(proxy: str = "system"):
    if _has_silero_pkg():
        log.info("Silero VAD bundled by silero-vad package, no download needed")
        return
    import torch

    log.info("Downloading Silero VAD...")
    with _proxy_env(proxy):
        try:
            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad:master",
                model="silero_vad",
                trust_repo=True,
            )
        except Exception as exc:
            if "CERTIFICATE_VERIFY" not in str(exc):
                raise
            log.warning("SSL strict verification failed, retrying with relaxed flags")
            model, _ = _load_silero_relaxed_ssl()
    del model
    log.info("Silero VAD downloaded")


def _load_silero_relaxed_ssl():
    # Python 3.13 enables VERIFY_X509_STRICT by default, rejecting certificates
    # without an Authority Key Identifier (common behind SSL-inspecting proxies).
    import ssl

    import torch

    strict = getattr(ssl, "VERIFY_X509_STRICT", 0)
    original = ssl._create_default_https_context

    def relaxed_context(*args, **kwargs):
        ctx = ssl.create_default_context(*args, **kwargs)
        ctx.verify_flags &= ~strict
        return ctx

    ssl._create_default_https_context = relaxed_context
    try:
        return torch.hub.load(
            repo_or_dir="snakers4/silero-vad:master",
            model="silero_vad",
            trust_repo=True,
            force_reload=True,
        )
    finally:
        ssl._create_default_https_context = original


def qwen_weights_present(model_dir, min_bytes: int | None = None) -> bool:
    """Whether a nano model's embedded Qwen3-0.6B weights are in place.

    Nano repos ship the Qwen3-0.6B config but not its weights. If Qwen3-0.6B/
    is absent, only return True when config.yaml exists with llm_conf and does
    not reference Qwen3-0.6B (so aborted/partial downloads never pass).
    """
    threshold = _QWEN_MIN_BYTES if min_bytes is None else min_bytes
    if not model_dir:
        return False
    root = Path(model_dir)
    if not root.is_dir():
        return False
    qwen_dir = root / "Qwen3-0.6B"
    if not qwen_dir.is_dir():
        config_path = root / "config.yaml"
        if not config_path.is_file():
            return False
        try:
            config_text = config_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return False
        if not config_text.strip() or "llm_conf" not in config_text:
            return False
        return "Qwen3-0.6B" not in config_text

    weight_bytes = 0
    try:
        entries = list(qwen_dir.iterdir())
    except OSError:
        return False
    for f in entries:
        if f.name.startswith(".") or f.suffix in _INCOMPLETE_SUFFIXES:
            continue
        if f.suffix not in (".safetensors", ".bin"):
            continue
        try:
            if f.is_symlink():
                resolved = f.resolve()
                if resolved.suffix in _INCOMPLETE_SUFFIXES or not resolved.exists():
                    continue
                size = resolved.stat().st_size
            else:
                size = f.stat().st_size
        except OSError:
            continue
        if size > 0:
            weight_bytes += size
    return weight_bytes >= threshold


def ensure_qwen_weights(model_dir, hub: str = "ms") -> None:
    """Fetch Qwen3-0.6B weights into a nano model's embedded subdir (one-time).

    Kept off the ASR worker startup path: its 180s ready timeout would otherwise
    kill the process mid-download on slow links.
    """
    if not model_dir or qwen_weights_present(model_dir):
        return
    qwen_dir = Path(model_dir) / "Qwen3-0.6B"
    qwen_dir.mkdir(parents=True, exist_ok=True)
    log.info("Downloading Qwen3-0.6B weights (one-time)...")
    if hub == "hf":
        from huggingface_hub import snapshot_download
    else:
        from modelscope import snapshot_download

    snapshot_download(
        "Qwen/Qwen3-0.6B",
        local_dir=str(qwen_dir),
        ignore_patterns=["*.gguf"],
    )
    log.info("Qwen3-0.6B weights downloaded")


def _notify_progress(progress_cb, message: str, fraction: float | None = None) -> None:
    if not callable(progress_cb):
        return
    try:
        sig = inspect.signature(progress_cb)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL
            for p in sig.parameters.values()
        )
        if has_varargs or len(positional) >= 2:
            progress_cb(message, fraction)
        elif len(positional) == 1:
            progress_cb(message)
        else:
            progress_cb()
    except Exception:
        log.debug("progress_cb invocation failed", exc_info=True)


def download_nemotron(
    variant: str = "gguf",
    hub: str = "hf",
    proxy: str = "system",
    progress_cb=None,
) -> str:
    """Download NVIDIA Nemotron 3.5 ASR weights from HuggingFace.

    variant:
        "gguf" (default, aliases "nemo-speech"/"auto"): downloads the official
            742 MB Q8_0 GGUF file into ./models/nemotron/.
        "transformers" (alias "hf"): downloads the full HuggingFace checkpoint
            into ./models/huggingface/hub/.
    """
    norm_variant = (variant or "gguf").strip().lower()
    if norm_variant in ("gguf", "nemo-speech", "auto"):
        mode = "gguf"
    elif norm_variant in ("transformers", "hf"):
        mode = "transformers"
    else:
        raise ValueError(
            f"Unsupported Nemotron download variant: {variant!r} "
            "(expected 'gguf' or 'transformers')"
        )

    if hub == "ms":
        log.info("Nemotron 3.5 ASR is hosted on HuggingFace; using HuggingFace hub")

    models_root = _models_dir().resolve()
    resolved = str(models_root)
    hf_cache = os.path.join(resolved, "huggingface", "hub")
    nemotron_dir = models_root / "nemotron"

    if mode == "gguf":
        existing_gguf = get_nemotron_gguf_path()
        if existing_gguf:
            downloaded = existing_gguf
            log.info(f"Reusing cached Nemotron GGUF: {downloaded}")
        else:
            with _proxy_env(proxy):
                from huggingface_hub import hf_hub_download

                nemotron_dir.mkdir(parents=True, exist_ok=True)
                log.info(
                    f"Downloading {NEMOTRON_MODEL_ID}/{NEMOTRON_GGUF_FILENAME} from HuggingFace..."
                )
                _notify_progress(
                    progress_cb, f"Downloading {NEMOTRON_GGUF_FILENAME}...", 0.0
                )
                downloaded = hf_hub_download(
                    repo_id=NEMOTRON_MODEL_ID,
                    filename=NEMOTRON_GGUF_FILENAME,
                    local_dir=str(nemotron_dir),
                )
                log.info(f"Nemotron GGUF downloaded: {downloaded}")

        if os.name == "nt" and get_nemo_speech_path() is None:
            download_nemo_speech(proxy=proxy, progress_cb=progress_cb)

        _notify_progress(
            progress_cb, f"Downloaded {NEMOTRON_GGUF_FILENAME}", 1.0
        )
        return str(downloaded)

    with _proxy_env(proxy):
        from huggingface_hub import snapshot_download

        log.info(f"Downloading {NEMOTRON_MODEL_ID} (Transformers) from HuggingFace...")
        _notify_progress(
            progress_cb, f"Downloading {NEMOTRON_MODEL_ID}...", 0.0
        )
        downloaded = snapshot_download(
            repo_id=NEMOTRON_MODEL_ID,
            cache_dir=hf_cache,
            ignore_patterns=["*.gguf"],
        )
        _notify_progress(progress_cb, f"Downloaded {NEMOTRON_MODEL_ID}", 1.0)
        log.info(f"Nemotron Transformers checkpoint downloaded: {downloaded}")
        return str(downloaded)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(262144)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validate_zip_member_path(member_name: str, dest_root: Path) -> Path:
    if not member_name or "\x00" in member_name:
        raise RuntimeError(f"Unsafe zip member name: {member_name!r}")
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[a-zA-Z]:", normalized):
        raise RuntimeError(f"Zip-slip blocked (absolute path): {member_name!r}")
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise RuntimeError(f"Zip-slip blocked (parent traversal): {member_name!r}")
    target = dest_root.joinpath(*parts) if parts else dest_root
    resolved_root = dest_root.resolve()
    resolved_target = target.resolve()
    if resolved_target != resolved_root and not resolved_target.is_relative_to(
        resolved_root
    ):
        raise RuntimeError(f"Zip-slip blocked (escapes target dir): {member_name!r}")
    return target


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        targets: list[tuple[zipfile.ZipInfo, Path]] = []
        for info in zf.infolist():
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise RuntimeError(
                    f"Zip-slip blocked (symlink member): {info.filename!r}"
                )
            target = _validate_zip_member_path(info.filename, dest_root)
            if target == dest_root and not info.is_dir():
                raise RuntimeError(f"Unsafe zip member name: {info.filename!r}")
            targets.append((info, target))

        for info, target in targets:
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            unix_mode = (info.external_attr >> 16) & 0o777
            if os.name != "nt" and (unix_mode & 0o111):
                try:
                    os.chmod(target, unix_mode | 0o600)
                except OSError:
                    pass


def _download_url_to_file(
    url: str,
    dest_path: Path,
    progress_cb=None,
    label: str = "",
    timeout: float = 60.0,
) -> None:
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "LiveTranslate"})
    try:
        resp_ctx = urllib.request.urlopen(req, timeout=timeout)
    except Exception as exc:
        if "CERTIFICATE_VERIFY" not in str(exc):
            raise
        log.warning("SSL strict verification failed, retrying with relaxed flags")
        import ssl

        strict = getattr(ssl, "VERIFY_X509_STRICT", 0)
        ctx = ssl.create_default_context()
        ctx.verify_flags &= ~strict
        resp_ctx = urllib.request.urlopen(req, timeout=timeout, context=ctx)

    with resp_ctx as resp:
        total_bytes = 0
        headers = getattr(resp, "headers", None)
        if headers is not None:
            try:
                total_bytes = int(headers.get("Content-Length") or 0)
            except (TypeError, ValueError):
                total_bytes = 0

        downloaded = 0
        with open(dest_path, "wb") as out:
            while True:
                chunk = resp.read(262144)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0 and callable(progress_cb):
                    frac = min(0.85, (downloaded / total_bytes) * 0.85)
                    _notify_progress(progress_cb, label, frac)


def download_nemo_speech(proxy: str = "system", progress_cb=None) -> str:
    """Download, SHA-256 verify, and safely extract pinned NeMo-Speech.cpp Vulkan runtime."""
    models_root = _models_dir().resolve()
    nemo_dir = models_root / "nemo-speech"
    nemo_dir.mkdir(parents=True, exist_ok=True)

    token = uuid.uuid4().hex[:8]
    tmp_zip = nemo_dir / f"nemo-speech-{NEMO_SPEECH_RELEASE_TAG}-{token}.zip.tmp"
    staging_dir = models_root / f".nemo-speech-staging-{token}"
    backup_dir = models_root / f".nemo-speech-backup-{token}"

    try:
        label = f"Downloading NeMo-Speech.cpp {NEMO_SPEECH_RELEASE_TAG}..."
        log.info(f"{label} ({NEMO_SPEECH_WIN_VULKAN_URL})")
        _notify_progress(progress_cb, label, 0.0)
        with _proxy_env(proxy):
            _download_url_to_file(
                NEMO_SPEECH_WIN_VULKAN_URL,
                tmp_zip,
                progress_cb=progress_cb,
                label=label,
            )

        _notify_progress(progress_cb, "Verifying NeMo-Speech.cpp SHA-256...", 0.88)
        expected_sha = NEMO_SPEECH_WIN_VULKAN_SHA256.strip().lower()
        actual_sha = _sha256_file(tmp_zip).lower()
        if actual_sha != expected_sha:
            tmp_zip.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for NeMo-Speech.cpp {NEMO_SPEECH_RELEASE_TAG}: "
                f"expected {expected_sha}, got {actual_sha}"
            )

        _notify_progress(progress_cb, "Extracting NeMo-Speech.cpp runtime...", 0.92)
        staging_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_zip(tmp_zip, staging_dir)

        staged_entries = list(staging_dir.iterdir())
        source_root = (
            staged_entries[0]
            if len(staged_entries) == 1 and staged_entries[0].is_dir()
            else staging_dir
        )
        if _find_nemo_speech_in_dir(source_root) is None:
            raise RuntimeError(
                f"Downloaded NeMo-Speech.cpp {NEMO_SPEECH_RELEASE_TAG} archive "
                "does not contain nemo-speech executable"
            )

        tmp_zip.unlink(missing_ok=True)

        moved_backup = False
        try:
            if nemo_dir.exists():
                os.replace(nemo_dir, backup_dir)
                moved_backup = True
            os.replace(source_root, nemo_dir)
        except Exception:
            if moved_backup and backup_dir.exists() and not nemo_dir.exists():
                try:
                    os.replace(backup_dir, nemo_dir)
                except OSError:
                    log.warning(
                        "Failed to restore previous nemo-speech directory",
                        exc_info=True,
                    )
            raise
        else:
            if moved_backup and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)

        exe_path = get_nemo_speech_path()
        if exe_path is None:
            raise RuntimeError(
                f"nemo-speech executable not found after extracting {NEMO_SPEECH_RELEASE_TAG}"
            )
        _notify_progress(
            progress_cb, f"Installed NeMo-Speech.cpp {NEMO_SPEECH_RELEASE_TAG}", 1.0
        )
        log.info(f"NeMo-Speech.cpp {NEMO_SPEECH_RELEASE_TAG} installed: {exe_path}")
        return exe_path
    finally:
        try:
            tmp_zip.unlink(missing_ok=True)
        except OSError:
            pass
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if nemo_dir.is_dir():
            try:
                if not any(nemo_dir.iterdir()):
                    nemo_dir.rmdir()
            except OSError:
                pass


def download_llama_server(proxy: str = "system", progress_cb=None) -> str:
    """Download, SHA-256 verify, and safely extract pinned llama.cpp Vulkan runtime."""
    models_root = _models_dir().resolve()
    llama_dir = models_root / "llama-cpp"
    llama_dir.mkdir(parents=True, exist_ok=True)

    token = uuid.uuid4().hex[:8]
    tmp_zip = llama_dir / f"llama-{LLAMA_CPP_RELEASE_TAG}-{token}.zip.tmp"
    staging_dir = models_root / f".llama-cpp-staging-{token}"
    backup_dir = models_root / f".llama-cpp-backup-{token}"

    try:
        label = f"Downloading llama.cpp {LLAMA_CPP_RELEASE_TAG}..."
        log.info(f"{label} ({LLAMA_CPP_WIN_VULKAN_URL})")
        _notify_progress(progress_cb, label, 0.0)
        with _proxy_env(proxy):
            _download_url_to_file(
                LLAMA_CPP_WIN_VULKAN_URL,
                tmp_zip,
                progress_cb=progress_cb,
                label=label,
            )

        _notify_progress(progress_cb, "Verifying llama.cpp SHA-256...", 0.88)
        expected_sha = LLAMA_CPP_WIN_VULKAN_SHA256.strip().lower()
        actual_sha = _sha256_file(tmp_zip).lower()
        if actual_sha != expected_sha:
            tmp_zip.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for llama.cpp {LLAMA_CPP_RELEASE_TAG}: "
                f"expected {expected_sha}, got {actual_sha}"
            )

        _notify_progress(progress_cb, "Extracting llama.cpp runtime...", 0.92)
        staging_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_zip(tmp_zip, staging_dir)

        staged_entries = list(staging_dir.iterdir())
        source_root = (
            staged_entries[0]
            if len(staged_entries) == 1 and staged_entries[0].is_dir()
            else staging_dir
        )
        if _find_llama_server_in_dir(source_root) is None:
            raise RuntimeError(
                f"Downloaded llama.cpp {LLAMA_CPP_RELEASE_TAG} archive "
                "does not contain llama-server executable"
            )

        tmp_zip.unlink(missing_ok=True)

        moved_backup = False
        try:
            if llama_dir.exists():
                os.replace(llama_dir, backup_dir)
                moved_backup = True
            os.replace(source_root, llama_dir)
        except Exception:
            if moved_backup and backup_dir.exists() and not llama_dir.exists():
                try:
                    os.replace(backup_dir, llama_dir)
                except OSError:
                    log.warning(
                        "Failed to restore previous llama-cpp directory",
                        exc_info=True,
                    )
            raise
        else:
            if moved_backup and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)

        exe_path = get_llama_server_path()
        if exe_path is None:
            raise RuntimeError(
                f"llama-server executable not found after extracting {LLAMA_CPP_RELEASE_TAG}"
            )
        _notify_progress(progress_cb, f"Installed llama.cpp {LLAMA_CPP_RELEASE_TAG}", 1.0)
        log.info(f"llama.cpp {LLAMA_CPP_RELEASE_TAG} installed: {exe_path}")
        return exe_path
    finally:
        try:
            tmp_zip.unlink(missing_ok=True)
        except OSError:
            pass
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if llama_dir.is_dir():
            try:
                if not any(llama_dir.iterdir()):
                    llama_dir.rmdir()
            except OSError:
                pass


def download_qwen3(
    model_size: str = "0.6b",
    variant: str = "gguf",
    hub: str = "hf",
    proxy: str = "system",
    progress_cb=None,
) -> str:
    """Download Qwen3-ASR (0.6B or 1.7B) GGUF pair or Transformers checkpoint.

    model_size: "0.6b" or "1.7b"
    variant:
        "gguf" (aliases "llama-server"/"auto"): downloads decoder + mmproj GGUF
            files into ./models/qwen3-asr/{size}-gguf/. On Windows, also installs
            the pinned llama.cpp Vulkan runtime if not yet present.
        "transformers" (alias "hf"): downloads the -hf checkpoint from either
            HuggingFace (hub="hf") or ModelScope (hub="ms").
    """
    size = _validate_qwen3_model_size(model_size)
    norm_variant = str(variant or "").strip().lower()
    if norm_variant in ("gguf", "llama-server", "auto"):
        mode = "gguf"
    elif norm_variant in ("transformers", "hf"):
        mode = "transformers"
    else:
        raise ValueError(
            f"Unsupported Qwen3-ASR download variant: {variant!r} "
            "(expected 'gguf' or 'transformers')"
        )

    profile = QWEN3_MODEL_PROFILES[size]
    models_root = _models_dir().resolve()
    resolved = str(models_root)
    ms_cache = os.path.join(resolved, "modelscope")
    hf_cache = os.path.join(resolved, "huggingface", "hub")

    if mode == "gguf":
        if hub == "ms":
            log.info(
                "Qwen3-ASR GGUF weights are hosted on HuggingFace; using HuggingFace hub"
            )
        gguf_dir = models_root / "qwen3-asr" / f"{size}-gguf"
        gguf_dir.mkdir(parents=True, exist_ok=True)
        gguf_repo = profile["gguf_repo"]
        gguf_model = profile["gguf_model"]
        gguf_mmproj = profile["gguf_mmproj"]

        with _proxy_env(proxy):
            from huggingface_hub import hf_hub_download

            log.info(f"Downloading {gguf_repo}/{gguf_model} from HuggingFace...")
            _notify_progress(progress_cb, f"Downloading {gguf_model}...", 0.0)
            hf_hub_download(
                repo_id=gguf_repo,
                filename=gguf_model,
                local_dir=str(gguf_dir),
            )

            log.info(f"Downloading {gguf_repo}/{gguf_mmproj} from HuggingFace...")
            _notify_progress(progress_cb, f"Downloading {gguf_mmproj}...", 0.5)
            hf_hub_download(
                repo_id=gguf_repo,
                filename=gguf_mmproj,
                local_dir=str(gguf_dir),
            )

        if os.name == "nt" and get_llama_server_path() is None:
            download_llama_server(proxy=proxy, progress_cb=progress_cb)

        _notify_progress(
            progress_cb, f"Downloaded {profile['display_name']} (GGUF)", 1.0
        )
        log.info(f"Qwen3-ASR {size} GGUF downloaded: {gguf_dir}")
        return str(gguf_dir)

    with _proxy_env(proxy):
        if hub == "ms":
            from modelscope import snapshot_download

            model_id = profile["ms_id"]
            log.info(f"Downloading {model_id} from ModelScope...")
            _notify_progress(progress_cb, f"Downloading {model_id}...", 0.0)
            downloaded = snapshot_download(model_id=model_id, cache_dir=ms_cache)
            _notify_progress(progress_cb, f"Downloaded {model_id}", 1.0)
            log.info(
                f"Qwen3-ASR {size} Transformers checkpoint downloaded (ModelScope): {downloaded}"
            )
            return str(downloaded)

        from huggingface_hub import snapshot_download

        model_id = profile["hf_id"]
        log.info(f"Downloading {model_id} from HuggingFace...")
        _notify_progress(progress_cb, f"Downloading {model_id}...", 0.0)
        downloaded = snapshot_download(
            repo_id=model_id,
            cache_dir=hf_cache,
            ignore_patterns=["*.gguf"],
        )
        _notify_progress(progress_cb, f"Downloaded {model_id}", 1.0)
        log.info(
            f"Qwen3-ASR {size} Transformers checkpoint downloaded (HuggingFace): {downloaded}"
        )
        return str(downloaded)


def download_asr(engine, model_size="medium", hub="ms", proxy="system"):
    if engine == "nemotron":
        variant = (
            model_size
            if model_size in ("gguf", "transformers", "hf", "nemo-speech")
            else "gguf"
        )
        download_nemotron(variant=variant, hub=hub, proxy=proxy)
        log.info(f"ASR model downloaded: {engine}")
        return
    if engine == "qwen3-asr":
        size, variant = _parse_qwen3_spec(model_size)
        dl_variant = "transformers" if variant == "transformers" else "gguf"
        download_qwen3(model_size=size, variant=dl_variant, hub=hub, proxy=proxy)
        log.info(f"ASR model downloaded: {engine} ({size}, {dl_variant})")
        return
    resolved = str(Path(MODELS_DIR).resolve())
    ms_cache = os.path.join(resolved, "modelscope")
    hf_cache = os.path.join(resolved, "huggingface", "hub")
    with _proxy_env(proxy):
        if engine == "funasr" or engine in FUNASR_LEGACY_ENGINE_ALIASES:
            model_key = (
                FUNASR_LEGACY_ENGINE_ALIASES[engine]
                if engine in FUNASR_LEGACY_ENGINE_ALIASES
                else normalize_funasr_model_key(model_size)
            )
            if hub == "ms":
                from modelscope import snapshot_download

                model_id = funasr_model_id(model_key, "ms")
                log.info(f"Downloading {model_id} from ModelScope...")
                downloaded_dir = snapshot_download(model_id=model_id, cache_dir=ms_cache)
            else:
                from huggingface_hub import snapshot_download

                model_id = funasr_model_id(model_key, "hf")
                log.info(f"Downloading {model_id} from HuggingFace...")
                downloaded_dir = snapshot_download(repo_id=model_id, cache_dir=hf_cache)
            funasr_dir = (
                get_local_model_path("funasr", hub=hub, funasr_model=model_key)
                or downloaded_dir
            )
            neutralize_funasr_requirements(funasr_dir)
            if funasr_dir and funasr_profile(model_key)["family"] == "funasr-nano":
                ensure_qwen_weights(funasr_dir, hub=hub)
        elif engine == "anime-whisper":
            # HF-only, ignore hub setting
            from huggingface_hub import snapshot_download

            model_id = ASR_MODEL_IDS[engine]
            log.info(f"Downloading {model_id} from HuggingFace...")
            snapshot_download(repo_id=model_id, cache_dir=hf_cache)
        elif engine == "whisper":
            if model_size not in _WHISPER_SIZES:
                raise ValueError(f"Invalid local faster-whisper model: {model_size}")
            from huggingface_hub import snapshot_download

            model_id = whisper_repo_id(model_size)
            log.info(f"Downloading {model_id} from HuggingFace...")
            snapshot_download(repo_id=model_id, cache_dir=hf_cache)
    log.info(f"ASR model downloaded: {engine}")


def neutralize_funasr_requirements(model_dir) -> None:
    """Skip FunASR's load-time `pip install -r requirements.txt`.

    With trust_remote_code=True, FunASR detects requirements.txt in the model
    dir and runs pip in a subprocess whose output is swallowed (PIPE). On a slow
    or proxy-blocked PyPI this hangs indefinitely with no log output, and it can
    pull heavy unused deps (e.g. gradio). All real deps already live in the venv,
    so rename the file out of the way to make the check miss.
    """
    if not model_dir:
        return
    req = Path(model_dir) / "requirements.txt"
    if req.exists():
        try:
            req.replace(req.with_name("requirements.txt.bundled"))
            log.info(f"Skipped FunASR requirements install: {req}")
        except OSError as exc:
            log.warning(f"Failed to neutralize {req}: {exc}")


def dir_size(path) -> int:
    target = Path(path)
    try:
        if target.is_file():
            return target.stat().st_size
    except (OSError, PermissionError):
        return 0
    total = 0
    seen: set[str] = set()
    try:
        for f in target.rglob("*"):
            try:
                if not f.is_file():
                    continue
                resolved = str(f.resolve())
                if resolved in seen:
                    continue
                seen.add(resolved)
                total += f.stat().st_size
            except (OSError, PermissionError):
                continue
    except (OSError, PermissionError):
        pass
    return total


def format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes / (1024**2):.1f} MB"
    else:
        return f"{size_bytes / (1024**3):.2f} GB"


def _dir_has_non_meta_content(path: Path) -> bool:
    try:
        return any(
            not child.name.startswith(".") and not child.name.endswith(".tmp")
            for child in path.iterdir()
        )
    except OSError:
        return False


def _qwen3_sherpa_cache_label(sherpa_dir: Path) -> str:
    name_low = sherpa_dir.name.lower()
    if "0.6b" in name_low:
        base = "Qwen3-ASR 0.6B"
    elif "1.7b" in name_low:
        base = "Qwen3-ASR 1.7B"
    else:
        base = "Qwen3-ASR"

    suffix = name_low
    for prefix in (
        f"{_QWEN3_SHERPA_PREFIX}-0.6b",
        f"{_QWEN3_SHERPA_PREFIX}-1.7b",
        _QWEN3_SHERPA_PREFIX,
        "0.6b-sherpa-onnx",
        "1.7b-sherpa-onnx",
        "0.6b-sherpa",
        "1.7b-sherpa",
    ):
        if suffix.startswith(prefix):
            suffix = suffix.removeprefix(prefix).lstrip("-_")
            break
    else:
        suffix = ""

    return f"{base} (sherpa-onnx: {suffix})" if suffix else f"{base} (sherpa-onnx)"


def get_cache_entries():
    """Scan ./models/ for cached models."""
    entries = []
    models_dir = _models_dir()
    hf_base = models_dir / "huggingface" / "hub"
    torch_base = models_dir / "torch" / "hub"

    for entry in _CACHE_MODELS:
        if len(entry) == 3:
            name, engine, model_key = entry
        else:
            name, engine = entry
            model_key = None
        ms_org, ms_model = asr_model_id(engine, "ms", model_key).split("/")
        hf_org, hf_model = asr_model_id(engine, "hf", model_key).split("/")
        for ms_root_path in _ms_cache_roots(ms_org, ms_model):
            entries.append((f"{name} (ModelScope)", _ms_repo_root(ms_root_path)))
        hf_path = hf_base / f"models--{hf_org}--{hf_model}"
        if hf_path.exists():
            entries.append((f"{name} (HuggingFace)", hf_path))

    for size, profile in QWEN3_MODEL_PROFILES.items():
        gguf_org, gguf_name = profile["gguf_repo"].split("/", 1)
        gguf_hf_path = hf_base / f"models--{gguf_org}--{gguf_name}"
        if gguf_hf_path.exists():
            entries.append(
                (f"{profile['display_name']} (GGUF / HuggingFace)", gguf_hf_path)
            )

    nemotron_root = models_dir / "nemotron"
    if nemotron_root.is_dir():
        gguf_path = nemotron_root / NEMOTRON_GGUF_FILENAME
        if gguf_path.exists() or gguf_path.is_symlink():
            entries.append(("Nemotron 3.5 ASR (GGUF)", gguf_path))
        try:
            sherpa_dirs = sorted(
                d
                for d in nemotron_root.iterdir()
                if d.is_dir()
                and (
                    d.name == _NEMOTRON_SHERPA_PREFIX
                    or d.name.startswith(f"{_NEMOTRON_SHERPA_PREFIX}-")
                )
            )
        except OSError:
            sherpa_dirs = []
        for sherpa_dir in sherpa_dirs:
            suffix = sherpa_dir.name.removeprefix(_NEMOTRON_SHERPA_PREFIX).lstrip("-")
            label = (
                f"Nemotron 3.5 ASR (sherpa-onnx: {suffix})"
                if suffix
                else "Nemotron 3.5 ASR (sherpa-onnx)"
            )
            entries.append((label, sherpa_dir))

    qwen3_root = models_dir / "qwen3-asr"
    if qwen3_root.is_dir():
        for size, profile in QWEN3_MODEL_PROFILES.items():
            gguf_dir = qwen3_root / f"{size}-gguf"
            if gguf_dir.is_dir() and _dir_has_non_meta_content(gguf_dir):
                entries.append((f"{profile['display_name']} (GGUF)", gguf_dir))
            hf_local_dir = qwen3_root / f"{size}-hf"
            if hf_local_dir.is_dir() and _dir_has_non_meta_content(hf_local_dir):
                entries.append((f"{profile['display_name']} (HF Local)", hf_local_dir))

    for sherpa_dir in sorted(
        _iter_qwen3_sherpa_dirs(), key=lambda p: p.name.lower()
    ):
        if _dir_has_non_meta_content(sherpa_dir):
            entries.append((_qwen3_sherpa_cache_label(sherpa_dir), sherpa_dir))

    llama_dir = models_dir / "llama-cpp"
    if llama_dir.is_dir() and _dir_has_non_meta_content(llama_dir):
        entries.append((f"llama.cpp Runtime ({LLAMA_CPP_RELEASE_TAG})", llama_dir))

    nemo_dir = models_dir / "nemo-speech"
    if nemo_dir.is_dir() and _dir_has_non_meta_content(nemo_dir):
        entries.append(
            (f"NeMo-Speech.cpp Runtime ({NEMO_SPEECH_RELEASE_TAG})", nemo_dir)
        )

    for size in _WHISPER_SIZES:
        hf_path = hf_base / _whisper_hf_dir_name(size)
        if hf_path.exists() and is_asr_cached("whisper", size, "hf"):
            entries.append((f"Whisper {size}", hf_path))

    for item in list_local_faster_whisper_models():
        entries.append((f"Whisper Local: {item['name']}", Path(item["path"])))

    if torch_base.exists():
        for d in sorted(torch_base.glob("snakers4_silero-vad*")):
            if d.is_dir():
                entries.append(("Silero VAD", d))
                break

    return entries


def get_cached_models() -> list[dict]:
    """Return cached model entries as dicts with name, path, and size_bytes."""
    return [
        {
            "name": name,
            "path": str(path),
            "size_bytes": dir_size(path),
        }
        for name, path in get_cache_entries()
    ]


def _is_within_models_dir(path: Path) -> bool:
    models_root = _models_dir().resolve()
    try:
        candidate = (
            (path.parent.resolve() / path.name)
            if path.is_symlink()
            else path.resolve()
        )
    except OSError:
        return False
    return candidate != models_root and candidate.is_relative_to(models_root)


def _cleanup_subdir_if_empty(subdir_name: str) -> None:
    target_root = _models_dir() / subdir_name
    if not target_root.is_dir():
        return
    try:
        remaining = list(target_root.iterdir())
    except OSError:
        return
    non_meta = [p for p in remaining if p.name != ".cache"]
    if non_meta:
        return
    cache_meta = target_root / ".cache"
    if cache_meta.exists():
        try:
            shutil.rmtree(cache_meta)
        except OSError:
            return
    try:
        target_root.rmdir()
    except OSError:
        pass


def _cleanup_nemotron_dir_if_empty() -> None:
    _cleanup_subdir_if_empty("nemotron")


def _cleanup_qwen3_dir_if_empty() -> None:
    _cleanup_subdir_if_empty("qwen3-asr")


def _delete_single_path(path: Path) -> bool:
    if not path.exists() and not path.is_symlink():
        return False
    if not _is_within_models_dir(path):
        raise ValueError(f"Refusing to delete path outside MODELS_DIR: {path}")
    if path.is_symlink() or path.is_file():
        path.unlink()
    else:
        shutil.rmtree(path)
    _cleanup_nemotron_dir_if_empty()
    _cleanup_qwen3_dir_if_empty()
    log.info(f"Deleted cached model: {path}")
    return True


def _matches_cache_delete_key(key: str, name_low: str) -> bool:
    if name_low == key:
        return True
    if key == "nemotron" and name_low.startswith("nemotron"):
        return True
    if key in ("qwen3-asr", "qwen3") and name_low.startswith("qwen3-asr"):
        return True
    if key in ("qwen3-asr-0.6b", "qwen3-asr:0.6b") and name_low.startswith(
        "qwen3-asr 0.6b"
    ):
        return True
    if key in ("qwen3-asr-1.7b", "qwen3-asr:1.7b") and name_low.startswith(
        "qwen3-asr 1.7b"
    ):
        return True
    if key in ("qwen3-asr-0.6b-gguf", "qwen3-asr:0.6b:gguf") and name_low.startswith(
        "qwen3-asr 0.6b (gguf"
    ):
        return True
    if key in ("qwen3-asr-1.7b-gguf", "qwen3-asr:1.7b:gguf") and name_low.startswith(
        "qwen3-asr 1.7b (gguf"
    ):
        return True
    if key in (
        "qwen3-asr-0.6b-hf",
        "qwen3-asr:0.6b:hf",
        "qwen3-asr:0.6b:transformers",
    ) and name_low in (
        "qwen3-asr 0.6b (huggingface)",
        "qwen3-asr 0.6b (modelscope)",
        "qwen3-asr 0.6b (hf local)",
    ):
        return True
    if key in (
        "qwen3-asr-1.7b-hf",
        "qwen3-asr:1.7b:hf",
        "qwen3-asr:1.7b:transformers",
    ) and name_low in (
        "qwen3-asr 1.7b (huggingface)",
        "qwen3-asr 1.7b (modelscope)",
        "qwen3-asr 1.7b (hf local)",
    ):
        return True
    if key in ("llama-cpp", "llama.cpp", "llama-server") and name_low.startswith(
        "llama.cpp"
    ):
        return True
    if key in ("nemo-speech", "nemo-speech.cpp") and name_low.startswith(
        "nemo-speech.cpp"
    ):
        return True
    if key == "anime-whisper" and name_low.startswith("anime-whisper"):
        return True
    if key == "silero-vad" and name_low == "silero vad":
        return True
    if key.startswith("whisper-") and name_low == f"whisper {key.removeprefix('whisper-')}":
        return True
    return False


def delete_cached_model(target) -> bool:
    """Delete a cached model by path, entry dict/tuple, display name, or engine key."""
    if isinstance(target, dict) and "path" in target:
        target = target["path"]
    elif isinstance(target, tuple) and len(target) == 2:
        target = target[1]

    if isinstance(target, str):
        candidate_path = Path(target)
        if not os.path.isabs(target) and not candidate_path.exists() and not candidate_path.is_symlink():
            key = target.strip().lower()
            if not key:
                return False
            matched: list[Path] = []
            for name, path in get_cache_entries():
                if _matches_cache_delete_key(key, name.lower()):
                    matched.append(path)
            deleted_any = False
            for path in matched:
                if _delete_single_path(path):
                    deleted_any = True
            return deleted_any
        return _delete_single_path(candidate_path)

    if isinstance(target, os.PathLike):
        return _delete_single_path(Path(target))

    raise TypeError(f"Unsupported delete_cached_model target: {type(target).__name__}")


def delete_all_models() -> list[Path]:
    """Delete all cached models discovered under MODELS_DIR and return deleted paths."""
    deleted: list[Path] = []
    for _, path in get_cache_entries():
        try:
            if _delete_single_path(Path(path)):
                deleted.append(Path(path))
        except Exception as exc:
            log.error(f"Failed to delete {path}: {exc}")
    _cleanup_nemotron_dir_if_empty()
    _cleanup_qwen3_dir_if_empty()
    return deleted
