"""Shared managed-subprocess and OpenAI-compatible server health helpers for ASR engines."""

from __future__ import annotations

import collections
import ctypes
import io
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
from urllib.parse import urlsplit, urlunsplit

import httpx

log = logging.getLogger("LiveTranslate.ASR.ProcessUtils")

_STRIPPED_ENDPOINT_SUFFIXES = (
    "/audio/transcriptions",
    "/chat/completions",
)

_HEALTH_STRIPPED_SUFFIXES = (
    "/v1/audio/transcriptions",
    "/v1/chat/completions",
    "/v1",
)


def allocate_free_port() -> int:
    """Bind an ephemeral TCP port on 127.0.0.1 and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def is_loopback_url(url: str) -> bool:
    """Return True when ``url`` is empty or targets loopback (127.0.0.1 / localhost / ::1)."""
    if not url:
        return True
    try:
        host = (urlsplit(url.strip()).hostname or "").lower()
    except ValueError:
        return False
    return host in ("", "127.0.0.1", "localhost", "::1")


def normalize_openai_server_url(
    server_url: str,
    default_url: str = "http://127.0.0.1:8080/v1",
) -> str:
    """Normalize an OpenAI-compatible base URL.

    Strips trailing slashes and pasted ``/audio/transcriptions`` or
    ``/chat/completions`` suffixes, and appends ``/v1`` when the URL path is empty.
    """
    url = (server_url or "").strip().rstrip("/")
    if not url:
        return (default_url or "").strip().rstrip("/")
    try:
        parsed = urlsplit(url)
    except ValueError:
        return url
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return url
    path = parsed.path or ""
    lower_path = path.lower()
    for suffix in _STRIPPED_ENDPOINT_SUFFIXES:
        if lower_path.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    if not path or path == "/":
        path = "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip("/")


def server_health_bases(server_url: str) -> list[str]:
    """Return candidate base URLs for probing ``/ready`` or ``/health`` endpoints."""
    base = (server_url or "").strip().rstrip("/")
    if not base:
        return []
    try:
        parsed = urlsplit(base)
    except ValueError:
        return []
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return []
    origin = f"{parsed.scheme}://{parsed.netloc}"
    bases: list[str] = []
    lower_base = base.lower()
    for suffix in _HEALTH_STRIPPED_SUFFIXES:
        if lower_base.endswith(suffix):
            trimmed = base[: -len(suffix)].rstrip("/")
            if trimmed and trimmed not in bases:
                bases.append(trimmed)
            break
    if origin not in bases:
        bases.append(origin)
    if base not in bases:
        bases.append(base)
    return [b for b in bases if b]


def make_probe_client(proxy: str = "none", timeout: float = 2.0) -> httpx.Client:
    """Construct a short-timeout httpx.Client respecting explicit/system/none proxy modes."""
    connect_cap = 0.5 if proxy in ("none", "", None) else 2.0
    timeout_cfg = httpx.Timeout(timeout, connect=min(float(timeout), connect_cap))
    if proxy == "system":
        return httpx.Client(timeout=timeout_cfg)
    if proxy in ("none", "", None):
        return httpx.Client(timeout=timeout_cfg, trust_env=False)
    return httpx.Client(timeout=timeout_cfg, proxy=proxy)


def probe_server_health(
    server_url: str,
    proxy: str = "none",
    timeout: float = 2.0,
    paths: tuple[str, ...] = ("/ready", "/health"),
) -> bool:
    """Probe an HTTP server for a 200 OK response on any candidate health path.

    Loopback targets always bypass proxies (``proxy="none"``). Once a TCP
    connection error proves an origin is unreachable, remaining path/base
    variants on that same origin are skipped immediately instead of repeating
    WinSock SYN-retry timeouts.
    """
    bases = server_health_bases(server_url)
    if not bases:
        return False
    effective_proxy = "none" if is_loopback_url(server_url) else proxy
    client = make_probe_client(proxy=effective_proxy, timeout=timeout)
    unreachable_origins: set[str] = set()
    try:
        for base in bases:
            parsed = urlsplit(base)
            origin = f"{parsed.scheme}://{parsed.netloc}".lower()
            if origin in unreachable_origins:
                continue
            for endpoint in paths:
                ep = endpoint if endpoint.startswith("/") else f"/{endpoint}"
                try:
                    resp = client.get(f"{base}{ep}")
                    if resp.status_code == 200:
                        return True
                except (
                    httpx.ConnectError,
                    httpx.ConnectTimeout,
                    OSError,
                ):
                    unreachable_origins.add(origin)
                    break
                except Exception:
                    continue
    finally:
        try:
            client.close()
        except Exception:
            pass
    return False


class SubprocessPrematureExit(RuntimeError):
    """Raised when a managed local server subprocess exits before becoming ready."""

    def __init__(
        self,
        message: str,
        returncode: int | None = None,
        stderr_tail: str = "",
    ):
        super().__init__(message)
        self.returncode = returncode
        self.stderr_tail = stderr_tail


def format_exit_code(returncode: int | None) -> str:
    """Format a subprocess exit code, adding hex notation for Windows NTSTATUS codes."""
    if returncode is None:
        return "unknown"
    try:
        code = int(returncode)
    except (TypeError, ValueError):
        return str(returncode)
    if code > 0xFFFF:
        return f"{code} (0x{code:08X})"
    if code < -1:
        unsigned = code & 0xFFFFFFFF
        return f"{code} (0x{unsigned:08X})"
    return str(code)


def build_managed_subprocess_env(
    exe_path: str, extra_env: dict[str, str] | None = None
) -> dict[str, str]:
    """Build a clean environment for native C++ ASR server subprocesses.

    On Windows, strips PyTorch wheel ``torch\\lib`` directories previously
    prepended to ``PATH`` by the ASR worker and places the executable's own
    directory first so bundled runtime DLLs are resolved cleanly.
    """
    env = dict(os.environ)
    if os.name == "nt":
        exe_dir = os.path.dirname(os.path.abspath(exe_path)) if exe_path else ""
        path_key = next((k for k in env if k.lower() == "path"), "PATH")
        raw_path = env.get(path_key, "")
        filtered: list[str] = []
        seen: set[str] = set()
        if exe_dir:
            norm_exe_dir = os.path.normcase(os.path.normpath(exe_dir))
            seen.add(norm_exe_dir)
            filtered.append(exe_dir)
        for entry in raw_path.split(os.pathsep):
            if not entry:
                continue
            norm = os.path.normcase(os.path.normpath(entry))
            lower_slash = norm.replace("\\", "/")
            if lower_slash.endswith("/torch/lib"):
                continue
            if norm in seen:
                continue
            seen.add(norm)
            filtered.append(entry)
        env[path_key] = os.pathsep.join(filtered)
    if extra_env:
        for key, value in extra_env.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = str(value)
    return env


def start_stderr_drain(
    proc: subprocess.Popen | None, max_lines: int = 80
) -> tuple[collections.deque[str], threading.Thread | None]:
    """Continuously drain ``proc.stderr`` into a bounded deque to prevent pipe stalls."""
    buf: collections.deque[str] = collections.deque(maxlen=max_lines)
    stream = getattr(proc, "stderr", None)
    if not isinstance(stream, io.IOBase):
        return buf, None

    def _drain():
        try:
            for raw in stream:
                if isinstance(raw, bytes):
                    line = raw.decode("utf-8", errors="replace").strip()
                else:
                    line = str(raw).strip()
                if line:
                    buf.append(line)
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    thread = threading.Thread(target=_drain, daemon=True)
    thread.start()
    return buf, thread


def format_stderr_tail(
    buf: collections.deque[str] | list[str] | None,
    drain_thread: threading.Thread | None = None,
    limit: int = 12,
    join_timeout: float = 0.5,
) -> str:
    """Wait briefly for the stderr drain thread and return the last ``limit`` lines."""
    if drain_thread is not None:
        try:
            drain_thread.join(timeout=join_timeout)
        except Exception:
            pass
    if not buf:
        return ""
    tail = list(buf)[-limit:]
    return " | ".join(line for line in tail if line)


def attach_windows_kill_on_close_job(proc: subprocess.Popen):
    """Bind a child process to a Win32 Job Object with KILL_ON_JOB_CLOSE.

    When the parent ASR worker process exits or is killed via TerminateProcess(),
    Windows closes the job handle and automatically reaps the child server so it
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
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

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
        log.debug("Failed to attach Windows Job Object to child process", exc_info=True)
        return None


def close_windows_handle(handle) -> None:
    """Safely close a Win32 handle on Windows; no-op elsewhere."""
    if os.name != "nt" or not handle:
        return
    try:
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(handle)
    except Exception:
        pass


def make_linux_pdeathsig_preexec():
    """Return a preexec_fn setting PR_SET_PDEATHSIG=SIGTERM on Linux, else None."""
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


def terminate_process(proc: subprocess.Popen | None) -> None:
    """Gracefully terminate a managed subprocess, escalating to kill on timeout."""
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
        log.debug("Failed terminating managed child process", exc_info=True)
