import contextlib
import inspect
import logging
import os
import re
import shutil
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


def get_cache_dir() -> Path:
    """Return the active model cache root directory (./models by default)."""
    return Path(MODELS_DIR)


ASR_MODEL_IDS = {
    "sensevoice": "iic/SenseVoiceSmall",
    "funasr-nano": "FunAudioLLM/Fun-ASR-Nano-2512",
    "funasr-mlt-nano": "FunAudioLLM/Fun-ASR-MLT-Nano-2512",
    "anime-whisper": "litagin/anime-whisper",
    "nemotron": NEMOTRON_MODEL_ID,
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
}


def asr_model_id(
    engine_type: str, hub: str = "ms", funasr_model: str | None = None
) -> str:
    """Return the repo id for an engine on the given hub ('ms' or 'hf')."""
    if engine_type == "funasr":
        return funasr_model_id(funasr_model, hub)
    if engine_type in FUNASR_LEGACY_ENGINE_ALIASES:
        return funasr_model_id(FUNASR_LEGACY_ENGINE_ALIASES[engine_type], hub)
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
    direct = Path(MODELS_DIR) / "nemotron" / NEMOTRON_GGUF_FILENAME
    if _is_valid_file(direct, min_bytes=min_bytes):
        return str(direct)

    org, name = NEMOTRON_MODEL_ID.split("/", 1)
    snap_root = (
        Path(MODELS_DIR)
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
        Path(MODELS_DIR)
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
    nemotron_root = Path(MODELS_DIR) / "nemotron"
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
        if norm_variant in ("transformers", "hf"):
            return bool(get_nemotron_hf_dir())
        if norm_variant in ("gguf", "nemo-speech"):
            return bool(get_nemotron_gguf_path())
        if norm_variant == "sherpa-onnx":
            return bool(get_nemotron_sherpa_dir())
        return bool(
            get_nemotron_gguf_path()
            or get_nemotron_hf_dir()
            or get_nemotron_sherpa_dir()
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


def get_local_model_path(engine_type, hub="ms", funasr_model: str | None = None):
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

    resolved = str(Path(MODELS_DIR).resolve())
    hf_cache = os.path.join(resolved, "huggingface", "hub")
    nemotron_dir = Path(resolved) / "nemotron"

    with _proxy_env(proxy):
        if mode == "gguf":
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
            _notify_progress(
                progress_cb, f"Downloaded {NEMOTRON_GGUF_FILENAME}", 1.0
            )
            log.info(f"Nemotron GGUF downloaded: {downloaded}")
            return str(downloaded)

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


def get_cache_entries():
    """Scan ./models/ for cached models."""
    entries = []
    models_dir = Path(MODELS_DIR)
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
    models_root = Path(MODELS_DIR).resolve()
    try:
        candidate = (
            (path.parent.resolve() / path.name)
            if path.is_symlink()
            else path.resolve()
        )
    except OSError:
        return False
    return candidate != models_root and candidate.is_relative_to(models_root)


def _cleanup_nemotron_dir_if_empty() -> None:
    nemotron_root = Path(MODELS_DIR) / "nemotron"
    if not nemotron_root.is_dir():
        return
    try:
        remaining = list(nemotron_root.iterdir())
    except OSError:
        return
    non_meta = [p for p in remaining if p.name != ".cache"]
    if non_meta:
        return
    cache_meta = nemotron_root / ".cache"
    if cache_meta.exists():
        try:
            shutil.rmtree(cache_meta)
        except OSError:
            return
    try:
        nemotron_root.rmdir()
    except OSError:
        pass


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
    log.info(f"Deleted cached model: {path}")
    return True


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
                name_low = name.lower()
                if (
                    name_low == key
                    or (key == "nemotron" and name_low.startswith("nemotron"))
                    or (key == "anime-whisper" and name_low.startswith("anime-whisper"))
                    or (key == "silero-vad" and name_low == "silero vad")
                    or (
                        key.startswith("whisper-")
                        and name_low == f"whisper {key.removeprefix('whisper-')}"
                    )
                ):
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
    return deleted
