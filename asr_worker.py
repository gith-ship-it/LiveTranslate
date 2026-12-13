import gc
import importlib.util
import inspect
import logging
import os
import signal
import site
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("LiveTranslate.ASRWorker")

# Keep Windows os.add_dll_directory() handles alive for process lifetime;
# letting them be garbage-collected removes the directories from the DLL search path.
_WINDOWS_DLL_HANDLES: list[Any] = []
_WINDOWS_DLL_DIRS_REGISTERED: set[str] = set()
_CPU_UNSUPPORTED_COMPUTE_TYPES = frozenset(
    {"float16", "int8_float16", "bfloat16", "int8_bfloat16"}
)


def _setup_logging():
    if logging.getLogger().handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    logging.getLogger("LiveTranslate").setLevel(logging.DEBUG)


def _error_response(msg_id: str | None, exc: BaseException, recoverable: bool) -> dict:
    return {
        "id": msg_id,
        "ok": False,
        "type": "error",
        "error": {
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "recoverable": recoverable,
        },
    }


def _ok_response(msg_id: str | None, response_type: str, payload: Any = None) -> dict:
    return {
        "id": msg_id,
        "ok": True,
        "type": response_type,
        "payload": payload,
    }


def _parse_device(device: str) -> tuple[str, int]:
    device = str(device or "cpu").split(" (", 1)[0].strip()
    if device.startswith("cuda:"):
        index = int(device.split(":", 1)[1])
        return "cuda", index
    return device, 0


def _register_windows_cuda_dll_dirs() -> list[str]:
    """Register PyTorch and NVIDIA CUDA DLL directories on Windows.

    CTranslate2 dynamically loads cublas64_12.dll / cudnn_ops64_9.dll via Win32
    LoadLibrary. Keeping os.add_dll_directory() handles alive and prepending the
    same directories to PATH lets faster-whisper find CUDA DLLs bundled in
    PyTorch wheels even when no system CUDA Toolkit is installed.
    """
    if os.name != "nt":
        return []

    candidate_roots: list[Path] = []
    seen_roots: set[str] = set()

    def _add_root(path: Path):
        try:
            resolved = str(path.resolve())
        except OSError:
            resolved = str(path)
        key = os.path.normcase(os.path.normpath(resolved))
        if key not in seen_roots and path.is_dir():
            seen_roots.add(key)
            candidate_roots.append(Path(resolved))

    try:
        for sp in site.getsitepackages():
            _add_root(Path(sp))
    except Exception:
        pass
    try:
        user_sp = site.getusersitepackages()
        if user_sp:
            _add_root(Path(user_sp))
    except Exception:
        pass
    _add_root(Path(sys.prefix) / "Lib" / "site-packages")

    candidate_dll_dirs: list[Path] = []
    # Check torch's installed location directly first so DLL versions stay aligned with PyTorch.
    try:
        torch_spec = importlib.util.find_spec("torch")
        if torch_spec is not None:
            if torch_spec.submodule_search_locations:
                for loc in torch_spec.submodule_search_locations:
                    candidate_dll_dirs.append(Path(loc) / "lib")
            elif torch_spec.origin:
                candidate_dll_dirs.append(Path(torch_spec.origin).parent / "lib")
    except Exception:
        pass

    for root in candidate_roots:
        candidate_dll_dirs.append(root / "torch" / "lib")
        for pkg in ("cublas", "cudnn", "cuda_runtime"):
            candidate_dll_dirs.append(root / "nvidia" / pkg / "bin")

    added: list[str] = []
    current_path = os.environ.get("PATH", "")
    path_entries = [p for p in current_path.split(os.pathsep) if p]
    existing_path_keys = {
        os.path.normcase(os.path.normpath(p)) for p in path_entries
    }
    prepend_entries: list[str] = []

    add_dll_directory = getattr(os, "add_dll_directory", None)
    for dll_dir in candidate_dll_dirs:
        if not dll_dir.is_dir():
            continue
        try:
            resolved_dir = str(dll_dir.resolve())
        except OSError:
            resolved_dir = str(dll_dir)
        norm_key = os.path.normcase(os.path.normpath(resolved_dir))
        if norm_key not in _WINDOWS_DLL_DIRS_REGISTERED:
            if add_dll_directory is not None:
                try:
                    handle = add_dll_directory(resolved_dir)
                    _WINDOWS_DLL_HANDLES.append(handle)
                except OSError as exc:
                    log.warning(f"Failed to add DLL directory {resolved_dir}: {exc}")
            _WINDOWS_DLL_DIRS_REGISTERED.add(norm_key)
            added.append(resolved_dir)
        if norm_key not in existing_path_keys:
            prepend_entries.append(resolved_dir)
            existing_path_keys.add(norm_key)

    if prepend_entries:
        os.environ["PATH"] = os.pathsep.join(prepend_entries + path_entries)
    if added:
        log.info(f"Registered Windows CUDA DLL directories: {added}")
    return added


def _load_engine(config: dict):
    from model_manager import MODELS_DIR, apply_cache_env

    apply_cache_env()

    engine_type = config["engine_type"]
    device = config.get("device", "cpu")
    hub = config.get("hub", "ms")
    language = config.get("language", "auto")
    pad_seconds = config.get("pad_seconds")

    parsed_device, device_index = _parse_device(device)
    worker_device = (
        f"cuda:{device_index}" if parsed_device == "cuda" else parsed_device
    )

    if engine_type == "funasr":
        from asr_funasr import FunASREngine

        engine = FunASREngine(
            model_key=config.get("funasr_model"),
            device=worker_device,
            hub=hub,
            pad_seconds=pad_seconds,
        )
    elif engine_type == "anime-whisper":
        from asr_anime_whisper import AnimeWhisperEngine

        engine = AnimeWhisperEngine(device=worker_device, hub=hub)
    elif engine_type == "nemotron":
        _register_windows_cuda_dll_dirs()
        from asr_nemotron import NemotronASREngine

        engine = NemotronASREngine(
            model_path=config.get("model_path"),
            device=worker_device,
            language=language,
            runtime=config.get("nemotron_runtime", "auto"),
            chunk_ms=int(config.get("nemotron_chunk_ms") or 560),
            server_url=config.get("nemotron_server_url", "http://127.0.0.1:8080/v1"),
            api_key=config.get("nemotron_api_key", ""),
            proxy=config.get("proxy", "none"),
        )
    elif engine_type == "qwen3-asr":
        if parsed_device == "cuda":
            _register_windows_cuda_dll_dirs()
        from asr_qwen3 import QWEN3_DEFAULT_SERVER_URL, Qwen3ASREngine

        engine = Qwen3ASREngine(
            model_size=config.get("qwen3_model") or config.get("model_size") or "0.6b",
            model_path=config.get("model_path"),
            device=worker_device,
            language=language,
            runtime=config.get("qwen3_runtime") or "auto",
            hub=hub,
            server_url=config.get("qwen3_server_url") or QWEN3_DEFAULT_SERVER_URL,
            api_key=config.get("qwen3_api_key", ""),
            proxy=config.get("proxy", "none"),
        )
    else:
        _register_windows_cuda_dll_dirs()
        from asr_engine import ASREngine

        compute_type = config.get("compute_type", "float16")
        if parsed_device == "cpu" and compute_type in _CPU_UNSUPPORTED_COMPUTE_TYPES:
            log.info(
                f"Mapping unsupported CPU Whisper compute_type {compute_type!r} -> 'int8'"
            )
            compute_type = "int8"
        download_root = config.get("download_root")
        if not download_root:
            download_root = str((MODELS_DIR / "huggingface" / "hub").resolve())
        engine = ASREngine(
            model_size=config["model_size"],
            device=parsed_device,
            device_index=device_index,
            compute_type=compute_type,
            language=language,
            download_root=download_root,
            pad_seconds=pad_seconds,
        )

    if hasattr(engine, "set_language"):
        engine.set_language(language)
    return engine


def _transcribe(engine, payload: dict):
    audio = payload.get("audio")
    if not isinstance(audio, np.ndarray):
        raise TypeError("transcribe payload audio must be a numpy.ndarray")

    kwargs = {}
    signature = inspect.signature(engine.transcribe)
    if "word_timestamps" in signature.parameters:
        kwargs["word_timestamps"] = bool(payload.get("word_timestamps", False))
    return engine.transcribe(audio, **kwargs)


def _cleanup_engine(engine):
    if engine is not None:
        if hasattr(engine, "close"):
            try:
                engine.close()
            except Exception:
                log.warning("ASR engine close failed", exc_info=True)
        if hasattr(engine, "unload"):
            try:
                engine.unload()
            except Exception:
                log.warning("ASR engine unload failed", exc_info=True)
    del engine
    gc.collect()
    if "torch" in sys.modules:
        try:
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def worker_main(conn, config: dict):
    _setup_logging()
    engine_holder: list[Any] = [None]

    def _on_sigterm(_signum, _frame):
        raise SystemExit(0)

    if hasattr(signal, "SIGTERM"):
        try:
            signal.signal(signal.SIGTERM, _on_sigterm)
        except (ValueError, OSError):
            pass

    try:
        log.info(
            "ASR worker loading: "
            f"{config.get('engine_type')} on {config.get('device')} "
            f"(pid config={config.get('display_name', '')})"
        )
        engine_holder[0] = _load_engine(config)
        conn.send(
            _ok_response(
                None,
                "ready",
                {
                    "engine_type": config.get("engine_type"),
                    "display_name": config.get("display_name"),
                    "device": getattr(engine_holder[0], "device", None)
                    or config.get("device"),
                },
            )
        )
    except BaseException as exc:
        log.error(f"ASR worker load failed: {exc}", exc_info=True)
        try:
            conn.send(_error_response(None, exc, recoverable=False))
        except (BrokenPipeError, EOFError, OSError):
            pass
        finally:
            _cleanup_engine(engine_holder[0])
            engine_holder[0] = None
            try:
                conn.close()
            except Exception:
                pass
        return

    engine = engine_holder[0]

    try:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, BrokenPipeError, OSError):
                break

            msg_id = msg.get("id")
            msg_type = msg.get("type")
            payload = msg.get("payload") or {}

            try:
                if msg_type == "shutdown":
                    conn.send(_ok_response(msg_id, "shutdown"))
                    break
                if msg_type == "transcribe":
                    result = _transcribe(engine, payload)
                    conn.send(_ok_response(msg_id, "result", result))
                    continue
                if msg_type == "set_language":
                    if hasattr(engine, "set_language"):
                        engine.set_language(payload.get("language", "auto"))
                    conn.send(_ok_response(msg_id, "ack"))
                    continue
                if msg_type == "set_input_padding":
                    if hasattr(engine, "set_input_padding"):
                        engine.set_input_padding(payload.get("pad_seconds"))
                    conn.send(_ok_response(msg_id, "ack"))
                    continue
                raise ValueError(f"Unknown ASR worker command: {msg_type}")
            except (BrokenPipeError, EOFError, OSError):
                break
            except Exception as exc:
                log.error(f"ASR worker command failed: {msg_type}: {exc}", exc_info=True)
                try:
                    conn.send(_error_response(msg_id, exc, recoverable=True))
                except (BrokenPipeError, EOFError, OSError):
                    break
    finally:
        _cleanup_engine(engine)
        engine = None
        try:
            conn.close()
        except Exception:
            pass
        log.info("ASR worker stopped")
