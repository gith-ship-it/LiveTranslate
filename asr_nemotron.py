"""Multi-runtime ASR engine for nvidia/nemotron-3.5-asr-streaming-0.6b."""

from __future__ import annotations

import ctypes
import gc
import inspect
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np

from asr_audio_utils import (
    encode_wav_pcm16,
    iso_to_nemotron_locale,
    normalize_iso_language,
    strip_nemotron_lang_tag,
)
from translator import LANGUAGE_DISPLAY, make_openai_client

log = logging.getLogger("LiveTranslate.ASR.Nemotron")

NEMOTRON_MODEL_ID = "nvidia/nemotron-3.5-asr-streaming-0.6b"
NEMOTRON_GGUF_FILENAME = "nemotron-3.5-asr-streaming-0.6b.q8_0.gguf"
NEMOTRON_CHUNK_MS_OPTIONS = (80, 160, 320, 560, 1120)
NEMOTRON_RUNTIMES = ("auto", "nemo-speech", "transformers", "sherpa-onnx")
NEMOTRON_LOOKAHEAD_MAP = {80: 0, 160: 1, 320: 3, 560: 6, 1120: 13}

# HuggingFace Transformers exposes {0, 3, 6, 13} lookahead tokens for Nemotron 3.5.
_TRANSFORMERS_LOOKAHEAD_MAP = {80: 0, 160: 3, 320: 3, 560: 6, 1120: 13}

LANGUAGE_NAMES = {**LANGUAGE_DISPLAY, "auto": "auto"}

_EXTRA_SPECIAL_TOKEN_RE = re.compile(
    r"<\|[^|]+\|>|</?(?:s|pad|unk|bos|eos|pnc|nopnc)>"
)
_SAMPLE_RATE = 16000
_SHERPA_TAIL_PAD_SECONDS = 0.6
_SERVER_STARTUP_TIMEOUT = 30.0


def _normalize_chunk_ms(chunk_ms: int) -> int:
    try:
        val = int(chunk_ms)
    except (TypeError, ValueError):
        return 560
    if val in NEMOTRON_LOOKAHEAD_MAP:
        return val
    nearest = min(NEMOTRON_CHUNK_MS_OPTIONS, key=lambda opt: abs(opt - val))
    log.warning(
        f"Unsupported Nemotron chunk_ms={chunk_ms!r}; snapping to {nearest}ms"
    )
    return nearest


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


def _find_nemo_speech_executable() -> str | None:
    for name in ("nemo-speech", "nemo-speech.exe"):
        found = shutil.which(name)
        if found:
            return found

    base = _get_cache_dir() / "nemo-speech"
    if base.is_dir():
        for rel in (
            "nemo-speech.exe",
            "nemo-speech",
            os.path.join("bin", "nemo-speech.exe"),
            os.path.join("bin", "nemo-speech"),
        ):
            candidate = base / rel
            if candidate.is_file():
                return str(candidate)
    return None


def _find_gguf_path(model_path: str | None = None) -> str | None:
    if model_path:
        p = Path(model_path)
        if p.is_file() and p.suffix.lower() == ".gguf":
            return str(p)
        if p.is_dir():
            exact = p / NEMOTRON_GGUF_FILENAME
            if exact.is_file():
                return str(exact)
            ggufs = sorted(p.glob("*.gguf"))
            if ggufs:
                return str(ggufs[0])

    try:
        import model_manager

        fn = getattr(model_manager, "get_nemotron_gguf_path", None)
        if callable(fn):
            found = fn()
            if found and Path(found).is_file():
                return str(found)
    except Exception:
        pass

    cache_dir = _get_cache_dir()
    direct = cache_dir / "nemotron" / NEMOTRON_GGUF_FILENAME
    if direct.is_file():
        return str(direct)

    hf_snaps = (
        cache_dir
        / "huggingface"
        / "hub"
        / "models--nvidia--nemotron-3.5-asr-streaming-0.6b"
        / "snapshots"
    )
    if hf_snaps.is_dir():
        for snap in sorted(hf_snaps.iterdir(), reverse=True):
            if not snap.is_dir():
                continue
            cand = snap / NEMOTRON_GGUF_FILENAME
            if cand.is_file():
                return str(cand)
            ggufs = sorted(snap.glob("*.gguf"))
            if ggufs:
                return str(ggufs[0])
    return None


def _is_valid_hf_dir(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    if (path / "model.safetensors").is_file():
        return True
    return any(path.glob("*.safetensors")) or any(path.glob("*.bin"))


def _find_hf_dir(model_path: str | None = None) -> str | None:
    if model_path:
        p = Path(model_path)
        if _is_valid_hf_dir(p):
            return str(p)

    try:
        import model_manager

        fn = getattr(model_manager, "get_nemotron_hf_dir", None)
        if callable(fn):
            found = fn()
            if found and _is_valid_hf_dir(Path(found)):
                return str(found)
    except Exception:
        pass

    hf_snaps = (
        _get_cache_dir()
        / "huggingface"
        / "hub"
        / "models--nvidia--nemotron-3.5-asr-streaming-0.6b"
        / "snapshots"
    )
    if hf_snaps.is_dir():
        for snap in sorted(hf_snaps.iterdir(), reverse=True):
            if _is_valid_hf_dir(snap):
                return str(snap)
    return None


def _resolve_sherpa_files(model_dir: Path) -> dict[str, Path] | None:
    if not model_dir.is_dir():
        return None
    tokens = model_dir / "tokens.txt"
    if not tokens.is_file():
        return None
    int8_files = {
        "encoder": model_dir / "encoder.int8.onnx",
        "decoder": model_dir / "decoder.int8.onnx",
        "joiner": model_dir / "joiner.int8.onnx",
        "tokens": tokens,
    }
    if all(p.is_file() for p in int8_files.values()):
        return int8_files
    fp32_files = {
        "encoder": model_dir / "encoder.onnx",
        "decoder": model_dir / "decoder.onnx",
        "joiner": model_dir / "joiner.onnx",
        "tokens": tokens,
    }
    if all(p.is_file() for p in fp32_files.values()):
        return fp32_files
    return None


def _find_sherpa_dir(model_path: str | None = None, chunk_ms: int = 560) -> str | None:
    if model_path:
        p = Path(model_path)
        if _resolve_sherpa_files(p) is not None:
            return str(p)

    try:
        import model_manager

        fn = getattr(model_manager, "get_nemotron_sherpa_dir", None)
        if callable(fn):
            try:
                found = fn(chunk_ms=chunk_ms)
            except TypeError:
                found = fn()
            if found and _resolve_sherpa_files(Path(found)) is not None:
                return str(found)
    except Exception:
        pass

    nemotron_dir = _get_cache_dir() / "nemotron"
    if nemotron_dir.is_dir():
        candidates = sorted(
            d
            for d in nemotron_dir.glob("sherpa-onnx-nemotron-3.5-asr-streaming-0.6b*")
            if d.is_dir() and _resolve_sherpa_files(d) is not None
        )
        preferred = [d for d in candidates if f"{chunk_ms}ms" in d.name]
        if preferred:
            return str(preferred[0])
        if candidates:
            return str(candidates[0])
    return None


def _is_loopback_url(url: str) -> bool:
    if not url:
        return True
    try:
        host = (urlsplit(url.strip()).hostname or "").lower()
    except ValueError:
        return False
    return host in ("", "127.0.0.1", "localhost", "::1")


def _normalize_openai_server_url(server_url: str) -> str:
    url = (server_url or "").strip().rstrip("/")
    if not url:
        return "http://127.0.0.1:8080/v1"
    try:
        parsed = urlsplit(url)
    except ValueError:
        return url
    path = parsed.path or ""
    if path.lower().endswith("/audio/transcriptions"):
        path = path[: -len("/audio/transcriptions")].rstrip("/")
    if not path or path == "/":
        path = "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip("/")


def _server_health_bases(server_url: str) -> list[str]:
    base = (server_url or "").strip().rstrip("/")
    if not base:
        return []
    parsed = urlsplit(base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return []
    origin = f"{parsed.scheme}://{parsed.netloc}"
    bases: list[str] = []
    if base.endswith("/v1"):
        bases.append(base[:-3].rstrip("/"))
    if origin not in bases:
        bases.append(origin)
    if base not in bases:
        bases.append(base)
    return [b for b in bases if b]


def _make_probe_client(proxy: str = "none", timeout: float = 2.0) -> httpx.Client:
    t = httpx.Timeout(timeout, connect=min(float(timeout), 2.0))
    if proxy == "system":
        return httpx.Client(timeout=t)
    if proxy in ("none", "", None):
        return httpx.Client(timeout=t, trust_env=False)
    return httpx.Client(timeout=t, proxy=proxy)


def _probe_nemo_speech_server(
    server_url: str, proxy: str = "none", timeout: float = 2.0
) -> bool:
    bases = _server_health_bases(server_url)
    if not bases:
        return False
    client = _make_probe_client(proxy=proxy, timeout=timeout)
    try:
        for base in bases:
            for endpoint in ("/ready", "/health"):
                try:
                    resp = client.get(f"{base}{endpoint}")
                    if resp.status_code == 200:
                        return True
                except Exception:
                    continue
    finally:
        try:
            client.close()
        except Exception:
            pass
    return False


def _allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _attach_windows_kill_on_close_job(proc: subprocess.Popen):
    """Bind a child process to a Win32 Job Object with KILL_ON_JOB_CLOSE.

    When the parent ASR worker process exits or is killed via TerminateProcess(),
    Windows closes the job handle and automatically reaps nemo-speech.exe so it
    cannot linger as an orphan holding GPU VRAM.
    """
    if os.name != "nt" or proc is None:
        return None
    proc_handle = getattr(proc, "_handle", None)
    if not proc_handle:
        return None
    try:
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
        info.BasicLimitInformation.LimitFlags = 0x2000
        # JobObjectExtendedLimitInformation = 9
        ok = kernel32.SetInformationJobObject(
            job, 9, ctypes.byref(info), ctypes.sizeof(info)
        )
        if not ok or not kernel32.AssignProcessToJobObject(job, int(proc_handle)):
            kernel32.CloseHandle(job)
            return None
        return job
    except Exception:
        log.debug("Failed to attach Windows Job Object to nemo-speech", exc_info=True)
        return None


def _close_windows_handle(handle) -> None:
    if os.name != "nt" or not handle:
        return
    try:
        ctypes.windll.kernel32.CloseHandle(handle)
    except Exception:
        pass


def _make_linux_pdeathsig_preexec():
    if not sys.platform.startswith("linux"):
        return None

    def _set_pdeathsig():
        try:
            libc = ctypes.CDLL("libc.so.6")
            # PR_SET_PDEATHSIG = 1
            libc.prctl(1, signal.SIGTERM)
        except Exception:
            pass

    return _set_pdeathsig


def _terminate_process(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
    except Exception:
        log.debug("Failed terminating managed nemo-speech process", exc_info=True)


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
    elif arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


def _get_field(obj, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class NemotronASREngine:
    """Multi-runtime ASR engine for NVIDIA Nemotron 3.5 ASR Streaming 0.6B."""

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        language: str = "auto",
        runtime: str = "auto",
        chunk_ms: int = 560,
        server_url: str = "http://127.0.0.1:8080/v1",
        api_key: str = "",
        proxy: str = "none",
        timeout: float = 20.0,
    ):
        if runtime not in NEMOTRON_RUNTIMES:
            raise ValueError(
                f"Unsupported Nemotron runtime: {runtime!r}. "
                f"Expected one of {NEMOTRON_RUNTIMES}."
            )

        self.model_path = model_path
        self.device = device or "cuda"
        self.language = str(language).strip() if language else "auto"
        self.runtime = runtime
        self.active_runtime: str | None = None
        self.chunk_ms = _normalize_chunk_ms(chunk_ms)
        self.server_url = server_url or "http://127.0.0.1:8080/v1"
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

    def _initialize_runtime(self) -> None:
        if self.runtime == "nemo-speech":
            self._init_nemo_speech(allow_spawn=True)
            return
        if self.runtime == "transformers":
            hf_dir = _find_hf_dir(self.model_path) or self.model_path or NEMOTRON_MODEL_ID
            self._init_transformers(hf_dir)
            return
        if self.runtime == "sherpa-onnx":
            sherpa_dir = _find_sherpa_dir(self.model_path, self.chunk_ms)
            if not sherpa_dir:
                raise RuntimeError(
                    "Nemotron sherpa-onnx runtime requires a local ONNX model directory "
                    "containing encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, "
                    "and tokens.txt."
                )
            self._init_sherpa_onnx(sherpa_dir)
            return

        # runtime == "auto": resolve across available backends in priority order.
        notes: list[str] = []

        # 1. Reachable external nemo-speech serve instance
        if _probe_nemo_speech_server(
            self.server_url, proxy=self._effective_server_proxy(), timeout=2.0
        ):
            self._attach_nemo_speech(self.server_url)
            return
        notes.append(f"nemo-speech server not reachable at {self.server_url}")

        # 2. Local nemo-speech executable + cached GGUF
        exe = _find_nemo_speech_executable()
        gguf = _find_gguf_path(self.model_path)
        if exe and gguf:
            self._spawn_nemo_speech(exe, gguf)
            return
        if not exe:
            notes.append("nemo-speech executable not found in PATH or models/nemo-speech")
        if not gguf:
            notes.append(f"GGUF model {NEMOTRON_GGUF_FILENAME} not found in cache")

        # 3. transformers>=5.13.0 (AutoModelForRNNT) + valid local HF checkpoint dir
        hf_dir = _find_hf_dir(self.model_path)
        if hf_dir:
            try:
                import transformers

                if hasattr(transformers, "AutoModelForRNNT"):
                    self._init_transformers(hf_dir)
                    return
                notes.append(
                    "transformers is installed but lacks AutoModelForRNNT (requires >=5.13.0)"
                )
            except ImportError:
                notes.append("transformers package is not installed")
        else:
            notes.append("valid HuggingFace checkpoint directory not found in cache")

        # 4. sherpa_onnx + local INT8 ONNX directory
        sherpa_dir = _find_sherpa_dir(self.model_path, self.chunk_ms)
        if sherpa_dir:
            try:
                import sherpa_onnx  # noqa: F401

                self._init_sherpa_onnx(sherpa_dir)
                return
            except ImportError:
                notes.append("sherpa-onnx package is not installed")
        else:
            notes.append("local sherpa-onnx INT8 ONNX directory not found in cache")

        detail = "; ".join(notes)
        raise RuntimeError(
            f"No usable runtime found for {NEMOTRON_MODEL_ID} ({detail}). "
            "Configure one of the following setup paths:\n"
            f"  1. NeMo-Speech.cpp (recommended, Win64 CUDA/CPU): start `nemo-speech serve` at "
            f"{self.server_url}, or place the `nemo-speech` executable in PATH / models/nemo-speech "
            f"with `{NEMOTRON_GGUF_FILENAME}` downloaded.\n"
            "  2. sherpa-onnx: install `sherpa-onnx` and place exported INT8 ONNX files "
            "(encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, tokens.txt) under "
            "models/nemotron/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-*.\n"
            "  3. HuggingFace Transformers: install `transformers>=5.13.0` (with AutoModelForRNNT) "
            f"and download `{NEMOTRON_MODEL_ID}`."
        )

    def _effective_server_proxy(self) -> str:
        """Bypass ambient/configured proxy for loopback nemo-speech servers."""
        if _is_loopback_url(self.server_url):
            return "none"
        return self.proxy

    def _init_nemo_speech(self, allow_spawn: bool = True) -> None:
        if _probe_nemo_speech_server(
            self.server_url, proxy=self._effective_server_proxy(), timeout=2.0
        ):
            self._attach_nemo_speech(self.server_url)
            return

        if allow_spawn:
            exe = _find_nemo_speech_executable()
            gguf = _find_gguf_path(self.model_path)
            if exe and gguf:
                self._spawn_nemo_speech(exe, gguf)
                return

        raise RuntimeError(
            f"NeMo-Speech runtime unavailable: server not reachable at {self.server_url}, "
            f"and local `nemo-speech` executable + `{NEMOTRON_GGUF_FILENAME}` were not both found."
        )

    def _attach_nemo_speech(self, server_url: str) -> None:
        api_base = _normalize_openai_server_url(server_url)
        self._active_server_url = api_base
        effective_proxy = "none" if _is_loopback_url(api_base) else self.proxy
        self._openai_client = make_openai_client(
            api_base,
            self.api_key,
            proxy=effective_proxy,
            timeout=self.timeout,
        )
        self.active_runtime = "nemo-speech"
        log.info(f"Nemotron attached to nemo-speech server: {api_base}")

    def _spawn_nemo_speech(self, exe_path: str, gguf_path: str) -> None:
        port = _allocate_free_port()
        cmd = [
            exe_path,
            "serve",
            "--asr-model",
            gguf_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-ui",
        ]
        popen_kwargs: dict = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            preexec = _make_linux_pdeathsig_preexec()
            if preexec is not None:
                popen_kwargs["preexec_fn"] = preexec

        log.info(f"Starting managed nemo-speech server on 127.0.0.1:{port} ({gguf_path})")
        proc = subprocess.Popen(cmd, **popen_kwargs)
        self._server_proc = proc
        self._job_handle = _attach_windows_kill_on_close_job(proc)

        base_url = f"http://127.0.0.1:{port}"
        api_base = f"{base_url}/v1"
        deadline = time.monotonic() + _SERVER_STARTUP_TIMEOUT
        ready = False
        try:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Managed nemo-speech server exited prematurely with code {proc.returncode}"
                    )
                if _probe_nemo_speech_server(base_url, proxy="none", timeout=1.0):
                    ready = True
                    break
                time.sleep(0.25)

            if not ready:
                raise RuntimeError(
                    f"Managed nemo-speech server did not become ready within "
                    f"{_SERVER_STARTUP_TIMEOUT:.0f}s at {base_url}"
                )

            self._active_server_url = api_base
            self._openai_client = make_openai_client(
                api_base,
                "",
                proxy="none",
                timeout=self.timeout,
            )
            self.active_runtime = "nemo-speech"
            log.info(f"Managed nemo-speech server ready: {api_base} (pid={proc.pid})")
        except BaseException:
            self._server_proc = None
            _terminate_process(proc)
            job = self._job_handle
            self._job_handle = None
            _close_windows_handle(job)
            raise

    def _init_transformers(self, model_src: str) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Nemotron transformers runtime requires PyTorch (`torch`)."
            ) from exc

        try:
            import transformers
        except ImportError as exc:
            raise RuntimeError(
                "Nemotron transformers runtime requires `transformers>=5.13.0`."
            ) from exc

        if not hasattr(transformers, "AutoModelForRNNT"):
            version = getattr(transformers, "__version__", "unknown")
            raise RuntimeError(
                f"Installed transformers ({version}) does not provide AutoModelForRNNT; "
                "upgrade to transformers>=5.13.0 for Nemotron 3.5 ASR."
            )

        use_cuda = str(self.device).lower().startswith("cuda") and torch.cuda.is_available()
        target_device = self.device if use_cuda else "cpu"
        dtype = torch.float16 if use_cuda else torch.float32

        processor = transformers.AutoProcessor.from_pretrained(model_src)
        lookahead = _TRANSFORMERS_LOOKAHEAD_MAP.get(self.chunk_ms, 6)
        if hasattr(processor, "set_num_lookahead_tokens"):
            processor.set_num_lookahead_tokens(lookahead)

        model = transformers.AutoModelForRNNT.from_pretrained(
            model_src,
            torch_dtype=dtype,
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
            f"Nemotron loaded via transformers from {model_src} "
            f"on {target_device} (lookahead={lookahead}, chunk_ms={self.chunk_ms})"
        )

    def _init_sherpa_onnx(self, sherpa_dir: str) -> None:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "Nemotron sherpa-onnx runtime requires the `sherpa-onnx` package."
            ) from exc

        files = _resolve_sherpa_files(Path(sherpa_dir))
        if files is None:
            raise RuntimeError(
                f"Invalid sherpa-onnx Nemotron directory: {sherpa_dir} "
                "(expected encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, tokens.txt)"
            )

        provider = "cuda" if str(self.device).lower().startswith("cuda") else "cpu"
        factory = sherpa_onnx.OnlineRecognizer.from_transducer

        def _build_kwargs(prov: str) -> dict:
            kwargs: dict = {
                "tokens": str(files["tokens"]),
                "encoder": str(files["encoder"]),
                "decoder": str(files["decoder"]),
                "joiner": str(files["joiner"]),
                "provider": prov,
            }
            extras = {
                "num_threads": 4,
                "sample_rate": _SAMPLE_RATE,
                "feature_dim": 128,
                "decoding_method": "greedy_search",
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
            f"Nemotron loaded via sherpa-onnx from {sherpa_dir} (provider={provider})"
        )

    def set_language(self, language: str) -> None:
        old = self.language
        self.language = str(language).strip() if language else "auto"
        log.info(f"Nemotron ASR language: {old} -> {self.language}")

    def set_input_padding(self, pad_seconds) -> None:
        pass

    def to_device(self, device: str) -> bool:
        return False

    def transcribe(
        self, audio: np.ndarray, language: str | None = None
    ) -> dict | None:
        """Transcribe 16kHz audio using the active Nemotron runtime."""
        if self._closed:
            raise RuntimeError("NemotronASREngine is closed")

        arr = np.asarray(audio)
        if arr.size == 0:
            return None

        eff_lang = language if language is not None else self.language
        locale = iso_to_nemotron_locale(eff_lang)

        if self.active_runtime == "nemo-speech":
            return self._transcribe_nemo_speech(arr, locale)
        if self.active_runtime == "transformers":
            return self._transcribe_transformers(arr, locale)
        if self.active_runtime == "sherpa-onnx":
            return self._transcribe_sherpa_onnx(arr, locale)
        raise RuntimeError(f"Nemotron runtime not initialized: {self.active_runtime!r}")

    def _transcribe_nemo_speech(self, arr: np.ndarray, locale: str) -> dict | None:
        if self._openai_client is None:
            raise RuntimeError("Nemotron nemo-speech client is closed")
        wav_bytes = encode_wav_pcm16(arr, sample_rate=_SAMPLE_RATE)
        req_kwargs: dict = {
            "model": NEMOTRON_MODEL_ID,
            "file": ("audio.wav", wav_bytes, "audio/wav"),
            "response_format": "json",
        }
        if locale != "auto":
            req_kwargs["language"] = locale

        resp = self._openai_client.audio.transcriptions.create(**req_kwargs)
        if isinstance(resp, str):
            raw_text = resp.strip()
            resp_lang = None
        else:
            raw_text = (_get_field(resp, "text", "") or "").strip()
            resp_lang = _get_field(resp, "language", None)

        clean_text, tag_lang = strip_nemotron_lang_tag(raw_text)
        if not clean_text:
            return None

        if tag_lang:
            detected_lang = tag_lang
        elif resp_lang:
            detected_lang = normalize_iso_language(resp_lang)
        elif locale != "auto":
            detected_lang = locale.split("-", 1)[0].lower()
        else:
            detected_lang = "auto"

        return {
            "text": clean_text,
            "language": detected_lang,
            "language_name": LANGUAGE_NAMES.get(detected_lang, detected_lang),
        }

    def _transcribe_transformers(self, arr: np.ndarray, locale: str) -> dict | None:
        if self._model is None or self._processor is None:
            raise RuntimeError("Nemotron transformers model is not loaded")

        import torch

        audio_f32 = _to_mono_float32(arr)
        inputs = self._processor(
            audio_f32,
            sampling_rate=_SAMPLE_RATE,
            language=locale,
            return_tensors="pt",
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
                return_dict_in_generate=True,
            )

        sequences = getattr(outputs, "sequences", outputs)
        skip_special = locale != "auto"
        decoded = self._processor.batch_decode(
            sequences,
            skip_special_tokens=skip_special,
        )
        raw_text = (
            decoded[0]
            if isinstance(decoded, (list, tuple)) and decoded
            else str(decoded or "")
        )

        clean_text, tag_lang = strip_nemotron_lang_tag(raw_text)
        if not skip_special and clean_text:
            clean_text = _EXTRA_SPECIAL_TOKEN_RE.sub("", clean_text)
            clean_text = re.sub(r"[ \t]{2,}", " ", clean_text).strip()

        if not clean_text:
            return None

        if tag_lang:
            detected_lang = tag_lang
        elif locale != "auto":
            detected_lang = locale.split("-", 1)[0].lower()
        else:
            detected_lang = "auto"

        return {
            "text": clean_text,
            "language": detected_lang,
            "language_name": LANGUAGE_NAMES.get(detected_lang, detected_lang),
        }

    def _transcribe_sherpa_onnx(self, arr: np.ndarray, locale: str) -> dict | None:
        if self._recognizer is None:
            raise RuntimeError("Nemotron sherpa-onnx recognizer is not loaded")

        audio_f32 = _to_mono_float32(arr)
        stream = self._recognizer.create_stream()
        stream.accept_waveform(_SAMPLE_RATE, audio_f32)
        tail_padding = np.zeros(
            int(round(_SAMPLE_RATE * _SHERPA_TAIL_PAD_SECONDS)),
            dtype=np.float32,
        )
        stream.accept_waveform(_SAMPLE_RATE, tail_padding)
        if hasattr(stream, "input_finished"):
            stream.input_finished()
        while self._recognizer.is_ready(stream):
            self._recognizer.decode_stream(stream)

        raw = self._recognizer.get_result(stream)
        raw_text = (
            raw if isinstance(raw, str) else str(getattr(raw, "text", raw) or "")
        )
        clean_text, tag_lang = strip_nemotron_lang_tag(raw_text)
        if not clean_text:
            return None

        if tag_lang:
            detected_lang = tag_lang
        elif locale != "auto":
            detected_lang = locale.split("-", 1)[0].lower()
        else:
            detected_lang = "auto"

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
