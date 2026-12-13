"""
LiveTranslate - Phase 0 Prototype
Real-time audio translation using WASAPI loopback + faster-whisper + LLM.
"""

import sys
import signal
import logging
import threading
import collections
import gc
from concurrent.futures import ThreadPoolExecutor, as_completed
import yaml
import time
from urllib.parse import urlsplit
import numpy as np
from pathlib import Path
from datetime import datetime

from model_manager import (
    DEFAULT_FUNASR_MODEL,
    DEFAULT_QWEN3_MODEL,
    apply_cache_env,
    funasr_display_name,
    funasr_supports_padding,
    get_missing_models,
    is_asr_cached,
    ASR_DISPLAY_NAMES,
    MODELS_DIR,
    local_faster_whisper_display_name,
    migrate_funasr_settings,
    normalize_asr_engine_selection,
    normalize_funasr_model_key,
    normalize_qwen3_model_size,
    qwen3_display_name,
    resolve_custom_whisper_model,
)

# Set cache env BEFORE importing torch so TORCH_HOME is respected
apply_cache_env()

import os

# torch must be imported before PyQt6 to avoid DLL conflicts on Windows
import torch  # noqa: F401

from audio_capture import AudioCapture
from vad_processor import VADProcessor
from asr_client import ASRClient, ASRWorkerError, ASRWorkerExited, ASRWorkerTimeout
from text_segmentation import (
    _segmenter_cache as _TEXT_SEGMENTER_CACHE,
    _infer_segmenter_lang,
    _normalize_yasbd_lang,
    _get_segmenter,
    _split_sentences,
    _is_short_utterance,
    _strip_committed_overlap,
    _is_noise_text,
)
from translator import Translator, RepetitionError
from transcript_writer import TranscriptWriter

from PyQt6.QtWidgets import QApplication, QSystemTrayIcon, QMenu, QDialog, QMessageBox
from PyQt6.QtGui import (
    QAction,
    QActionGroup,
    QIcon,
    QPixmap,
    QPainter,
    QColor,
    QFont,
    QFontDatabase,
)
from PyQt6.QtCore import QObject, QTimer, Qt, pyqtSignal

from subtitle_overlay import SubtitleOverlay
from subtitle_window import SubtitleWindow
from log_window import LogWindow
from control_panel import (
    ControlPanel,
    SETTINGS_FILE,
    _load_saved_settings,
    _save_settings,
)
from dialogs import (
    SetupWizardDialog,
    ModelDownloadDialog,
    _ModelLoadDialog,
)
from i18n import (
    t,
    set_lang,
    LANGUAGES,
    COMMON_LANG_CODES,
    TARGET_LANGUAGES,
    COMMON_TARGET_LANG_CODES,
    is_china_mainland_locale,
    is_same_language,
    normalize_lang_code,
)

_NO_PENDING = object()

_ASR_RELOAD_KEYS = (
    "asr_engine",
    "asr_device",
    "whisper_model_size",
    "model_size",
    "funasr_model",
    "hub",
    "download_proxy",
    "remote_asr_url",
    "nemotron_runtime",
    "nemotron_chunk_ms",
    "nemotron_server_url",
    "nemotron_api_key",
    "qwen3_model",
    "qwen3_runtime",
    "qwen3_server_url",
    "qwen3_api_key",
    "openai_asr_preset",
    "openai_asr_api_base",
    "openai_asr_api_key",
    "openai_asr_model",
    "openai_asr_proxy",
    "openai_asr_prompt",
)

_REDACTED_SETTINGS_KEYS = frozenset(
    {
        "api_key",
        "nemotron_api_key",
        "qwen3_api_key",
        "openai_asr_api_key",
    }
)


def _redact_settings_for_log(settings: dict) -> dict:
    """Return a copy of settings with API key fields redacted for safe logging."""
    redacted = {}
    for key, value in settings.items():
        if key in _REDACTED_SETTINGS_KEYS:
            redacted[key] = "***" if value else ""
        elif key == "models" and isinstance(value, list):
            redacted[key] = [
                _redact_settings_for_log(m) if isinstance(m, dict) else m
                for m in value
            ]
        else:
            redacted[key] = value
    return redacted


def _is_loopback_url(url: str) -> bool:
    if not url:
        return True
    try:
        host = (urlsplit(url.strip()).hostname or "").lower()
    except ValueError:
        return False
    return host in ("", "127.0.0.1", "localhost", "::1")


def _is_nemotron_server_reachable(server_url: str, proxy: str = "none") -> bool:
    """Return True if a running NeMo-Speech server responds on /ready or /health."""
    if not server_url:
        return False
    try:
        from asr_nemotron import _probe_nemo_speech_server

        if _is_loopback_url(server_url):
            return _probe_nemo_speech_server(server_url, proxy="none", timeout=0.5)
        return _probe_nemo_speech_server(server_url, proxy=proxy, timeout=1.5)
    except Exception:
        pass
    return False


def _should_skip_nemotron_download(
    runtime: str, server_url: str, proxy: str = "none"
) -> bool:
    """Return True when Nemotron should connect directly without forcing a local download."""
    rt = (runtime or "auto").strip().lower()
    if rt == "sherpa-onnx":
        return True
    if rt == "nemo-speech":
        if _is_nemotron_server_reachable(server_url, proxy=proxy):
            return True
        if server_url and not _is_loopback_url(server_url):
            return True
        return False
    if rt == "auto":
        return _is_nemotron_server_reachable(server_url, proxy=proxy)
    return False


def _is_qwen3_server_reachable(server_url: str, proxy: str = "none") -> bool:
    """Return True if a running Qwen3-ASR / llama-server responds on /health or /ready."""
    if not server_url or not str(server_url).strip():
        return False
    try:
        from asr_process_utils import is_loopback_url, probe_server_health

        if is_loopback_url(server_url):
            return probe_server_health(
                server_url,
                proxy="none",
                timeout=0.5,
                paths=("/health", "/ready"),
            )
        return probe_server_health(
            server_url,
            proxy=proxy,
            timeout=1.5,
            paths=("/health", "/ready"),
        )
    except Exception:
        pass
    return False


def _should_skip_qwen3_download(
    runtime: str, server_url: str, proxy: str = "none"
) -> bool:
    """Return True when Qwen3-ASR should connect directly without forcing a local download."""
    rt = (runtime or "auto").strip().lower()
    if rt == "sherpa-onnx":
        return True
    if rt == "llama-server":
        from asr_process_utils import is_loopback_url

        url = (server_url or "").strip()
        if url and not is_loopback_url(url):
            return True
        return _is_qwen3_server_reachable(url, proxy=proxy)
    if rt == "auto":
        return _is_qwen3_server_reachable(server_url, proxy=proxy)
    return False


def setup_logging():
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"livetrans_{datetime.now():%Y%m%d_%H%M%S}.log"

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler.setFormatter(fmt)
    console_handler.setFormatter(fmt)

    logging.basicConfig(level=logging.DEBUG, handlers=[file_handler, console_handler])

    for noisy in (
        "httpcore",
        "httpx",
        "openai",
        "filelock",
        "huggingface_hub",
        "funasr",
        "modelscope",
        "onnxruntime",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.info(f"Log file: {log_file}")

    # FunASR/ModelScope spam the root logger; suppress after our own init log
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("LiveTranslate").setLevel(logging.DEBUG)

    _logger = logging.getLogger("LiveTranslate")

    def _excepthook(exc_type, exc_value, exc_tb):
        _logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _excepthook

    def _thread_excepthook(args):
        _logger.critical(
            f"Uncaught exception in thread {args.thread}",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    threading.excepthook = _thread_excepthook

    return _logger


log = logging.getLogger("LiveTranslate")


def create_app_icon() -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(QColor(0, 0, 0, 0))
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(60, 130, 240))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(4, 4, 56, 56, 12, 12)
    p.setPen(QColor(255, 255, 255))
    p.setFont(QFont("Consolas", 28, QFont.Weight.Bold))
    p.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, "LT")
    p.end()
    return QIcon(pix)


def load_config():
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class LiveTranslateApp(QObject):
    _memory_warning_signal = pyqtSignal(str, str)
    _memory_warning_rss_signal = pyqtSignal(float)

    def __init__(self, config):
        super().__init__()
        self._config = config
        self._running = False
        self._paused = False
        self._asr_ready = False  # True when ASR model is loaded

        self._audio = AudioCapture(
            device=config["audio"].get("device"),
            sample_rate=config["audio"]["sample_rate"],
            chunk_duration=config["audio"]["chunk_duration"],
        )
        self._vad = VADProcessor(
            sample_rate=config["audio"]["sample_rate"],
            threshold=config["asr"]["vad_threshold"],
            min_speech_duration=config["asr"]["min_speech_duration"],
            max_speech_duration=config["asr"]["max_speech_duration"],
            chunk_duration=config["audio"]["chunk_duration"],
        )
        self._asr_type = None
        self._asr = None
        self._loading_client = None
        self._asr_signature = None
        self._asr_config = None
        self._asr_error_count = 0
        self._asr_device = config["asr"]["device"]
        self._whisper_model_size = config["asr"]["model_size"]
        self._funasr_model_key = normalize_funasr_model_key(
            config["asr"].get("funasr_model", DEFAULT_FUNASR_MODEL)
        )
        self._asr_lock = threading.RLock()
        # Serializes ASR worker teardown/creation across switch, recycle, and recovery
        # so two GPU models never load simultaneously on 8GB GPUs.
        self._asr_lifecycle_lock = threading.Lock()
        self._asr_wake_cond = threading.Condition()
        self._vad_lock = threading.Lock()
        # Settings changed from the Qt thread are deferred here and applied by the
        # ASR thread before its next transcribe, so the UI never blocks on the
        # worker pipe (which may be busy with an in-flight cross-process call).
        # Padding is keyed by engine_type because one settings save updates both
        # the funasr and whisper padding and they must not clobber each other.
        self._asr_pending_lock = threading.Lock()
        self._asr_pending_language = _NO_PENDING
        self._asr_pending_padding = {}
        # Auto-restart bookkeeping for a worker that dies mid-session. _asr_generation
        # is bumped on every (de)activation so a slow background (re)start can detect
        # that a newer engine switch superseded it and discard its stale worker.
        self._asr_restart_state = None
        self._asr_restart_count = 0
        self._asr_restart_max = 3
        self._asr_generation = 0
        self._asr_recycling = False
        # Proactively recycle the worker once its RSS grows this far past the
        # post-load baseline, to bound native-side (FunASR/CTranslate2) leaks that
        # accumulate in the long-lived worker process.
        self._asr_worker_baseline_mb = None
        self._asr_recycle_delta_mb = 2048
        self._asr_last_recycle_check = 0.0
        self._asr_recycle_check_interval = 60.0

        self._translator_lock = threading.RLock()
        self._stats_lock = threading.RLock()
        self._snapshot_lock = threading.Lock()
        self._subwin_enabled = False
        self._subwin_extra_langs: set[str] = set()
        self._settings_snapshot: dict = {}

        self._target_language = config["translation"]["target_language"]
        self._translator = Translator(
            api_base=config["translation"]["api_base"],
            api_key=config["translation"].get("api_key") or "not-needed",
            model=config["translation"]["model"],
            target_language=self._target_language,
            max_tokens=config["translation"]["max_tokens"],
            temperature=config["translation"]["temperature"],
            streaming=config["translation"]["streaming"],
            system_prompt=config["translation"].get("system_prompt"),
        )
        self._translator.set_context_turns(
            config["translation"].get("context_window", 0)
        )
        self._overlay = None
        self._subwin = None
        self._panel = None
        self._log_handler = None
        self._capture_thread = None
        self._asr_thread = None
        self._asr_queue_max = 16
        self._asr_queue: collections.deque = collections.deque()
        self._asr_queue_cond = threading.Condition()
        self._asr_queue_stopped = False
        self._tl_executor = ThreadPoolExecutor(
            max_workers=8, thread_name_prefix="tl-main"
        )
        self._extra_tl_executor = ThreadPoolExecutor(
            max_workers=8, thread_name_prefix="tl-extra"
        )

        self._transcript = TranscriptWriter(Path(__file__).parent / "transcripts")

        # Memory diagnostic state
        import psutil
        self._mem_proc = psutil.Process(os.getpid())
        self._mem_baseline_mb = self._mem_proc.memory_info().rss / 1024 / 1024
        self._mem_last_mb = self._mem_baseline_mb
        self._mem_asr_call_count = 0
        self._mem_periodic_timer = None
        # Memory ceiling: warn once when combined RSS (main + ASR worker) exceeds
        # threshold. The ASR backend now runs in a worker process and keeps
        # native-side workspaces/caches that Python GC cannot always reclaim, so the
        # ceiling must include the worker's RSS (see _mem_snapshot).
        self._mem_threshold_mb = 4096
        self._mem_lock = threading.Lock()
        self._mem_warned = False
        self._mem_warning_callback = None
        self._memory_warning_rss_signal.connect(self._dispatch_memory_warning_callback)

        self._asr_count = 0
        self._last_failed_asr_signature = None
        self._translate_count = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._input_price = 0.0
        self._output_price = 0.0
        self._msg_id = 0
        self._last_original = ""
        self._last_msg_id = 0

        # Incremental ASR state
        self._incremental_enabled = False
        self._interim_interval = 2.0
        self._interim_pending = ""
        self._interim_active = False
        self._last_interim_samples = 0
        self._last_interim_check_time = 0.0
        self._interim_committed_tail = ""

    def _reset_interim_state(self):
        self._interim_active = False
        self._interim_pending = ""
        self._last_interim_samples = 0
        self._last_interim_check_time = 0.0
        self._interim_committed_tail = ""

    def _notify_asr_wake(self):
        with self._asr_wake_cond:
            self._asr_wake_cond.notify_all()

    def get_asr_worker_pid(self) -> int | None:
        with self._asr_lock:
            client = self._asr
        if client is None:
            return None
        if hasattr(client, "worker_pid"):
            return client.worker_pid
        return getattr(client, "pid", None)

    def set_log_handler(self, handler):
        self._log_handler = handler

    def _detach_log_handler(self):
        handler = self._log_handler
        if handler is not None:
            self._log_handler = None
            try:
                logging.getLogger().removeHandler(handler)
            except Exception:
                pass
            try:
                handler.close()
            except Exception:
                pass

    def update_subwin_snapshot(
        self, enabled: bool | None = None, target_langs: set[str] | None = None
    ):
        """Update thread-safe subtitle window snapshot (call on Qt main thread)."""
        if enabled is None and self._subwin is not None:
            enabled = self._subwin.isVisible()
        if target_langs is None and self._subwin is not None:
            target_langs = set(self._subwin.get_target_languages())
        with self._snapshot_lock:
            if enabled is not None:
                self._subwin_enabled = bool(enabled)
            if target_langs is not None:
                self._subwin_extra_langs = set(target_langs)

    def _get_subwin_snapshot(self) -> tuple[bool, set[str]]:
        with self._snapshot_lock:
            return self._subwin_enabled, set(self._subwin_extra_langs)

    def update_settings_snapshot(self, settings: dict):
        """Update thread-safe settings snapshot (call on Qt main thread)."""
        with self._snapshot_lock:
            self._settings_snapshot = dict(settings)

    def _get_setting(self, key: str, default=None):
        with self._snapshot_lock:
            return self._settings_snapshot.get(key, default)

    def set_overlay(self, overlay: SubtitleOverlay):
        self._overlay = overlay
        if overlay is not None and hasattr(overlay, "set_worker_pid_provider"):
            overlay.set_worker_pid_provider(self.get_asr_worker_pid)

    def set_subtitle_window(self, subwin: SubtitleWindow):
        self._subwin = subwin
        if subwin is not None:
            self.update_subwin_snapshot(
                enabled=subwin.isVisible(),
                target_langs=set(subwin.get_target_languages()),
            )

    def set_panel(self, panel: ControlPanel):
        self._panel = panel
        self.update_settings_snapshot(panel.get_settings())
        panel.settings_changed.connect(self._on_settings_changed)
        panel.model_changed.connect(self._on_model_changed)
        panel.models_list_changed.connect(self._on_models_list_changed)
        if hasattr(panel, "set_before_cache_delete_callback"):
            panel.set_before_cache_delete_callback(self._stop_for_cache_delete)

    def _stop_for_cache_delete(self):
        """Stop capture and ASR worker before deleting cached model files (Win11 locks)."""
        log.info("Stopping pipeline and ASR worker before cache deletion...")
        self.stop()

    def _on_models_list_changed(self, models: list, active_idx: int):
        if self._overlay:
            self._overlay.set_models(models, active_idx)

    def _on_settings_changed(self, settings):
        self.update_settings_snapshot(settings)
        with self._vad_lock:
            self._vad.update_settings(settings)
        if "style" in settings and self._overlay:
            self._overlay.apply_style(settings["style"])
        if "asr_language" in settings:
            self._set_asr_language(settings["asr_language"])
        if "sensevoice_pad_seconds" in settings:
            self._set_asr_padding("funasr", settings["sensevoice_pad_seconds"])
        if "whisper_pad_seconds" in settings:
            self._set_asr_padding("whisper", settings["whisper_pad_seconds"])
        if "audio_device" in settings:
            old_device = self._audio._device_name
            self._audio.set_device(settings["audio_device"])
            if old_device != settings.get("audio_device"):
                with self._vad_lock:
                    self._vad.flush()
                    self._vad._reset()
                self._reset_interim_state()
                if self._overlay:
                    self._overlay.update_monitor(0.0, 0.0)
        if "mic_device" in settings:
            self._audio.set_mic_device(settings["mic_device"])
        if "incremental_asr" in settings:
            self._incremental_enabled = settings["incremental_asr"]
        if "interim_interval" in settings:
            self._interim_interval = settings["interim_interval"]
        if "target_language" in settings:
            with self._translator_lock:
                self._target_language = settings["target_language"]
                if self._translator:
                    self._translator.set_target_language(self._target_language)
            if self._overlay:
                self._overlay.set_target_language(self._target_language)
        if "timeout" in settings:
            with self._translator_lock:
                if self._translator:
                    self._translator.set_timeout(settings["timeout"])
        if "auto_save_transcript" in settings:
            self._transcript.set_enabled(settings["auto_save_transcript"])
        # Switch ASR engine LAST so lightweight settings are already applied even if
        # _switch_asr_engine spins a modal Qt event loop during download/load.
        if any(key in settings for key in _ASR_RELOAD_KEYS):
            effective_settings = (
                {**self._panel.get_settings(), **settings}
                if self._panel is not None
                else dict(settings)
            )
            force_retry = bool(settings.get("_force_asr_retry"))
            target_engine = effective_settings.get(
                "asr_engine",
                self._asr_type or self._config["asr"].get("asr_engine", "funasr"),
            )
            preview_cfg = self._build_asr_config(
                target_engine, settings=effective_settings
            )
            preview_sig = self._asr_signature_for_config(preview_cfg)
            if (
                not force_retry
                and self._last_failed_asr_signature is not None
                and preview_sig == self._last_failed_asr_signature
            ):
                log.debug(
                    f"Skipping repeated ASR switch for previously failed signature: {preview_sig}"
                )
            else:
                if force_retry:
                    self._last_failed_asr_signature = None
                self._switch_asr_engine(
                    target_engine,
                    settings=effective_settings,
                )

    def _mark_asr_unavailable(self, reason: str, client=None):
        with self._asr_lock:
            current = client or self._asr
            if client is not None and self._asr is not client:
                return
            self._asr_ready = False
            self._asr = None
            self._asr_type = None
            self._asr_signature = None
            self._asr_config = None
            self._asr_error_count = 0
            self._asr_restart_state = None
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1
        self._notify_asr_wake()
        if current is not None:
            try:
                current.shutdown()
            except Exception:
                try:
                    current.terminate()
                except Exception:
                    pass
        log.warning(f"ASR worker unavailable: {reason}")
        if self._overlay:
            self._overlay.update_asr_device("ASR unavailable")

    def _shutdown_asr_worker(self):
        with self._asr_lock:
            client = self._asr
            loading = self._loading_client
            self._asr = None
            self._asr_ready = False
            self._asr_type = None
            self._asr_signature = None
            self._asr_config = None
            self._asr_error_count = 0
            self._asr_restart_state = None
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1
        self._notify_asr_wake()
        for proc_client in (client, loading):
            if proc_client is None or (
                proc_client is loading and loading is client
            ):
                continue
            log.info(f"Shutting down ASR worker: pid={proc_client.pid}")
            try:
                proc_client.shutdown()
            except Exception:
                try:
                    proc_client.terminate()
                except Exception:
                    pass

    def _set_asr_language(self, language: str):
        with self._snapshot_lock:
            self._settings_snapshot["asr_language"] = language
        with self._asr_pending_lock:
            self._asr_pending_language = language

    def _set_asr_padding(self, engine_type: str, pad_seconds):
        with self._asr_pending_lock:
            self._asr_pending_padding[engine_type] = pad_seconds

    def _apply_pending_asr_settings(self, client, asr_type, funasr_key):
        """Apply deferred language/padding on the ASR thread, just before a transcribe.
        A pending value is cleared only once delivered; worker-death exceptions
        propagate with the pending intact so the restarted worker re-applies it. The
        applied value is written back into the restart config so an auto-restart or
        recycle does not revert a runtime override to the engine-switch-time value."""
        with self._asr_pending_lock:
            language = self._asr_pending_language
            pad_seconds = self._asr_pending_padding.get(asr_type, _NO_PENDING)
        if language is not _NO_PENDING:
            try:
                client.set_language(language)
            except ASRWorkerError as exc:
                log.warning(f"ASR language update failed: {exc}")
            self._update_restart_config(language=language)
            self._clear_pending_language(language)
        if pad_seconds is not _NO_PENDING:
            if not (asr_type == "funasr" and not funasr_supports_padding(funasr_key)):
                try:
                    client.set_input_padding(pad_seconds)
                except ASRWorkerError as exc:
                    log.warning(f"ASR padding update failed: {exc}")
                self._update_restart_config(pad_seconds=pad_seconds)
            self._clear_pending_padding(asr_type, pad_seconds)

    def _clear_pending_language(self, language):
        with self._asr_pending_lock:
            if self._asr_pending_language is language:
                self._asr_pending_language = _NO_PENDING

    def _clear_pending_padding(self, asr_type, pad_seconds):
        with self._asr_pending_lock:
            if self._asr_pending_padding.get(asr_type) == pad_seconds:
                del self._asr_pending_padding[asr_type]

    def _update_restart_config(self, **kwargs):
        with self._asr_lock:
            if self._asr_restart_state and self._asr_restart_state.get("config"):
                self._asr_restart_state["config"].update(kwargs)

    def _load_engine_client(self, config: dict):
        """Build the ASR backend for a worker config. Local engines run in an isolated
        worker subprocess (ASRClient); remote-whisper and openai-asr are thin in-process
        HTTP clients that need no subprocess isolation (no native deps, 0 VRAM)."""
        engine_type = config.get("engine_type")
        if engine_type in ("remote-whisper", "remote"):
            from asr_remote import RemoteASREngine

            url = config.get("remote_asr_url") or "http://127.0.0.1:8765"
            engine = RemoteASREngine(server_url=url)
            language = config.get("language")
            if language:
                engine.set_language(language)
            return engine
        if engine_type == "openai-asr":
            from asr_openai import OpenAIASREngine

            engine = OpenAIASREngine(
                api_base=config.get("openai_asr_api_base", ""),
                api_key=config.get("openai_asr_api_key", ""),
                model=config.get("openai_asr_model", "whisper-large-v3-turbo"),
                language=config.get("language", "auto"),
                proxy=config.get("openai_asr_proxy", "none"),
                prompt=config.get("openai_asr_prompt", ""),
            )
            try:
                engine.start()
            except Exception:
                engine.shutdown()
                raise
            return engine
        return self._load_asr_client(config)

    def _load_asr_client(self, worker_config: dict) -> ASRClient:
        # request_timeout bounds how long a hung worker can stall the realtime path
        # before it is killed and auto-restarted. VAD caps segments at a few seconds,
        # so 60s is generous for a healthy transcribe yet far below the old 120s.
        client = ASRClient(worker_config, request_timeout=60.0)
        with self._asr_lock:
            self._loading_client = client
        try:
            client.start()
            client.wait_ready()
            return client
        except Exception:
            client.shutdown()
            raise
        finally:
            with self._asr_lock:
                if self._loading_client is client:
                    self._loading_client = None

    def _on_target_language_changed(self, lang: str):
        with self._translator_lock:
            self._target_language = lang
            if self._translator:
                self._translator.set_target_language(lang)
        with self._snapshot_lock:
            self._settings_snapshot["target_language"] = lang
        log.info(f"Target language: {lang}")
        if self._panel:
            if hasattr(self._panel, "set_target_language"):
                self._panel.set_target_language(lang)
            else:
                self._panel._current_settings["target_language"] = lang
            settings = self._panel.get_settings()
            settings["target_language"] = lang
            _save_settings(settings)

    def _on_model_changed(self, model_config: dict):
        log.info(
            f"Switching translator: {model_config['name']} ({model_config['model']})"
        )
        panel_settings = self._panel.get_settings() if self._panel else {}
        prompt = panel_settings.get("system_prompt")
        if not prompt:
            prompt = self._config["translation"].get("system_prompt")
        timeout = panel_settings.get("timeout", 10)
        with self._translator_lock:
            target_lang = self._target_language
        new_translator = Translator(
            api_base=model_config["api_base"],
            api_key=model_config.get("api_key") or "not-needed",
            model=model_config["model"],
            target_language=target_lang,
            max_tokens=self._config["translation"]["max_tokens"],
            temperature=self._config["translation"]["temperature"],
            streaming=model_config.get("streaming", True),
            system_prompt=prompt,
            proxy=model_config.get("proxy", "none"),
            no_system_role=model_config.get("no_system_role", False),
            no_think=model_config.get("no_think", True),
            thinking_style=model_config.get("thinking_style"),
            json_response=model_config.get("json_response", False),
            timeout=timeout,
            overrides=model_config.get("overrides"),
            extra_body=model_config.get("extra_body"),
        )
        raw_context_turns = model_config.get("context_turns")
        if raw_context_turns is not None:
            context_turns = raw_context_turns
        else:
            context_turns = self._config["translation"].get("context_window", 0)
        new_translator.set_context_turns(context_turns)
        with self._translator_lock:
            old_translator = self._translator
            self._translator = new_translator
        with self._stats_lock:
            self._input_price = model_config.get("input_price", 0)
            self._output_price = model_config.get("output_price", 0)
        if old_translator is not None:
            try:
                old_translator.close()
            except Exception as e:
                log.debug(f"Error closing previous translator: {e}")

    @staticmethod
    def _format_asr_device_label(
        engine_type: str | None, config: dict | None
    ) -> str:
        cfg = config or {}
        if engine_type in ("remote-whisper", "remote"):
            return cfg.get("remote_asr_url") or "remote"
        if engine_type == "openai-asr":
            api_base = cfg.get("openai_asr_api_base") or ""
            if api_base:
                try:
                    parsed = urlsplit(api_base)
                    host = parsed.hostname or ""
                    if host:
                        return f"{host}:{parsed.port}" if parsed.port else host
                except ValueError:
                    pass
            return "API"
        if engine_type == "nemotron":
            rt = cfg.get("nemotron_runtime") or "auto"
            dev = cfg.get("device") or "cuda"
            return f"{dev} / {rt}"
        if engine_type == "qwen3-asr":
            rt = cfg.get("qwen3_runtime") or "auto"
            dev = cfg.get("device") or "cuda"
            return f"{dev} / {rt}"
        return cfg.get("device") or ""

    @staticmethod
    def _asr_signature_for_config(config: dict) -> tuple:
        engine_type = config.get("engine_type")
        if engine_type == "whisper":
            return (
                engine_type,
                config.get("model_size"),
                config.get("device"),
                config.get("hub"),
                config.get("compute_type"),
            )
        if engine_type == "funasr":
            return (
                engine_type,
                config.get("funasr_model"),
                config.get("device"),
                config.get("hub"),
                config.get("compute_type"),
            )
        if engine_type in ("remote-whisper", "remote"):
            return (
                "remote-whisper",
                config.get("remote_asr_url"),
            )
        if engine_type == "openai-asr":
            return (
                engine_type,
                config.get("openai_asr_api_base"),
                config.get("openai_asr_api_key"),
                config.get("openai_asr_model"),
                config.get("openai_asr_proxy"),
                config.get("openai_asr_prompt"),
            )
        if engine_type == "nemotron":
            return (
                engine_type,
                config.get("nemotron_runtime"),
                config.get("nemotron_chunk_ms"),
                config.get("nemotron_server_url"),
                config.get("nemotron_api_key"),
                config.get("device"),
                config.get("proxy"),
            )
        if engine_type == "qwen3-asr":
            return (
                engine_type,
                config.get("qwen3_model"),
                config.get("qwen3_runtime"),
                config.get("qwen3_server_url"),
                config.get("qwen3_api_key"),
                config.get("device"),
                config.get("hub"),
                config.get("proxy"),
            )
        return (
            engine_type,
            engine_type,
            config.get("device"),
            config.get("hub"),
            config.get("compute_type"),
        )

    @classmethod
    def _asr_config_changed(
        cls, old_config: dict | None, new_config: dict | None
    ) -> bool:
        if not old_config or not new_config:
            return old_config != new_config
        return cls._asr_signature_for_config(
            old_config
        ) != cls._asr_signature_for_config(new_config)

    def _build_asr_config(
        self, engine_type: str | dict | None = None, settings: dict | None = None
    ) -> dict:
        """Build the normalized ASR worker/client configuration dict from settings."""
        if isinstance(engine_type, dict) and settings is None:
            settings, engine_type = engine_type, None
        if settings is None:
            panel = getattr(self, "_panel", None)
            if panel is not None:
                settings = panel.get_settings()
            else:
                lock = getattr(self, "_snapshot_lock", None)
                if lock is not None:
                    with lock:
                        settings = dict(getattr(self, "_settings_snapshot", {}))
                else:
                    settings = dict(getattr(self, "_settings_snapshot", {}))
        asr_cfg = getattr(self, "_config", {}).get("asr", {})
        raw_engine = (
            engine_type
            if engine_type is not None
            else settings.get(
                "asr_engine",
                getattr(self, "_asr_type", None) or asr_cfg.get("asr_engine", "funasr"),
            )
        )
        norm_engine, funasr_model = normalize_asr_engine_selection(
            raw_engine,
            settings.get(
                "funasr_model",
                getattr(self, "_funasr_model_key", DEFAULT_FUNASR_MODEL),
            ),
        )
        if norm_engine == "remote":
            norm_engine = "remote-whisper"

        device = settings.get(
            "asr_device",
            getattr(self, "_asr_device", asr_cfg.get("device", "cuda")),
        )
        default_hub = "ms" if is_china_mainland_locale() else "hf"
        hub = settings.get("hub", default_hub)
        download_proxy = settings.get("download_proxy", "system")

        model_size = settings.get(
            "whisper_model_size",
            settings.get("model_size", asr_cfg.get("model_size", "medium")),
        )
        model_path = None
        cache_model_key = model_size
        if norm_engine == "whisper":
            model_path = resolve_custom_whisper_model(model_size)
            if model_path:
                cache_model_key = model_path
        elif norm_engine == "funasr":
            cache_model_key = funasr_model

        remote_asr_url = (
            settings.get(
                "remote_asr_url",
                asr_cfg.get("remote_asr_url", "http://127.0.0.1:8765"),
            )
            or "http://127.0.0.1:8765"
        ).strip()

        nemotron_runtime = (
            settings.get(
                "nemotron_runtime",
                asr_cfg.get("nemotron_runtime", "auto"),
            )
            or "auto"
        ).strip()
        if norm_engine == "nemotron":
            cache_model_key = nemotron_runtime
        try:
            nemotron_chunk_ms = int(
                settings.get(
                    "nemotron_chunk_ms",
                    asr_cfg.get("nemotron_chunk_ms", 560),
                )
            )
        except (TypeError, ValueError):
            nemotron_chunk_ms = 560
        nemotron_server_url = (
            settings.get(
                "nemotron_server_url",
                asr_cfg.get("nemotron_server_url", "http://127.0.0.1:8080/v1"),
            )
            or "http://127.0.0.1:8080/v1"
        ).strip()
        nemotron_api_key = (
            settings.get(
                "nemotron_api_key",
                asr_cfg.get("nemotron_api_key", ""),
            )
            or ""
        )

        qwen3_model = normalize_qwen3_model_size(
            settings.get(
                "qwen3_model",
                asr_cfg.get("qwen3_model", DEFAULT_QWEN3_MODEL),
            )
        )
        qwen3_runtime = (
            settings.get(
                "qwen3_runtime",
                asr_cfg.get("qwen3_runtime", "auto"),
            )
            or "auto"
        ).strip().lower()
        if qwen3_runtime not in ("auto", "llama-server", "transformers", "sherpa-onnx"):
            qwen3_runtime = "auto"
        qwen3_server_url = (
            settings.get(
                "qwen3_server_url",
                asr_cfg.get("qwen3_server_url", "http://127.0.0.1:8081/v1"),
            )
            or "http://127.0.0.1:8081/v1"
        ).strip()
        qwen3_api_key = (
            settings.get(
                "qwen3_api_key",
                asr_cfg.get("qwen3_api_key", ""),
            )
            or ""
        )
        if norm_engine == "qwen3-asr":
            cache_model_key = (qwen3_model, qwen3_runtime)

        openai_asr_preset = (
            settings.get(
                "openai_asr_preset",
                asr_cfg.get("openai_asr_preset", "groq"),
            )
            or "groq"
        ).strip()
        openai_asr_api_base = (
            settings.get(
                "openai_asr_api_base",
                asr_cfg.get("openai_asr_api_base", "https://api.groq.com/openai/v1"),
            )
            or ""
        ).strip()
        openai_asr_api_key = (
            settings.get(
                "openai_asr_api_key",
                asr_cfg.get("openai_asr_api_key", ""),
            )
            or ""
        )
        openai_asr_model = (
            settings.get(
                "openai_asr_model",
                asr_cfg.get("openai_asr_model", "whisper-large-v3-turbo"),
            )
            or ""
        ).strip()
        openai_asr_proxy = (
            settings.get(
                "openai_asr_proxy",
                asr_cfg.get("openai_asr_proxy", "none"),
            )
            or "none"
        ).strip()
        openai_asr_prompt = (
            settings.get(
                "openai_asr_prompt",
                asr_cfg.get("openai_asr_prompt", ""),
            )
            or ""
        )

        compute = asr_cfg.get("compute_type", "float16")
        display_name = ASR_DISPLAY_NAMES.get(norm_engine, norm_engine)
        if norm_engine == "whisper":
            display_model = (
                local_faster_whisper_display_name(model_size)
                if model_path
                else model_size
            ) or Path(model_size).name
            display_name = f"Whisper {display_model}"
        elif norm_engine == "funasr":
            display_name = funasr_display_name(funasr_model)
        elif norm_engine == "qwen3-asr":
            display_name = qwen3_display_name(qwen3_model)
        elif norm_engine == "openai-asr":
            display_name = (
                f"OpenAI API ({openai_asr_model})"
                if openai_asr_model
                else ASR_DISPLAY_NAMES.get("openai-asr", "OpenAI API ASR")
            )

        return {
            "engine_type": norm_engine,
            "funasr_model": funasr_model,
            "model_size": cache_model_key,
            "whisper_model_size": model_size,
            "device": device,
            "compute_type": compute,
            "hub": hub,
            "proxy": download_proxy,
            "language": settings.get(
                "asr_language", asr_cfg.get("language", "auto")
            ),
            "pad_seconds": (
                settings.get(
                    "sensevoice_pad_seconds",
                    asr_cfg.get("sensevoice_pad_seconds", 0.5),
                )
                if norm_engine == "funasr"
                else settings.get(
                    "whisper_pad_seconds",
                    asr_cfg.get("whisper_pad_seconds", 0.5),
                )
                if norm_engine == "whisper"
                else None
            ),
            "download_root": str((MODELS_DIR / "huggingface" / "hub").resolve()),
            "display_name": display_name,
            "remote_asr_url": remote_asr_url,
            "nemotron_runtime": nemotron_runtime,
            "nemotron_chunk_ms": nemotron_chunk_ms,
            "nemotron_server_url": nemotron_server_url,
            "nemotron_api_key": nemotron_api_key,
            "qwen3_model": qwen3_model,
            "qwen3_runtime": qwen3_runtime,
            "qwen3_server_url": qwen3_server_url,
            "qwen3_api_key": qwen3_api_key,
            "openai_asr_preset": openai_asr_preset,
            "openai_asr_api_base": openai_asr_api_base,
            "openai_asr_api_key": openai_asr_api_key,
            "openai_asr_model": openai_asr_model,
            "openai_asr_proxy": openai_asr_proxy,
            "openai_asr_prompt": openai_asr_prompt,
        }

    def _switch_asr_engine(self, engine_type: str, settings: dict | None = None):
        worker_config = self._build_asr_config(engine_type, settings=settings)
        engine_type = worker_config["engine_type"]
        funasr_model = worker_config["funasr_model"]
        device = worker_config["device"]
        hub = worker_config["hub"]
        download_proxy = worker_config["proxy"]
        cache_model_key = worker_config["model_size"]
        model_size = worker_config["whisper_model_size"]
        display_name = worker_config["display_name"]
        signature = self._asr_signature_for_config(worker_config)
        device_label = self._format_asr_device_label(engine_type, worker_config)

        with self._asr_lock:
            current_asr = self._asr
            current_ready = (
                self._asr_ready
                and current_asr is not None
                and current_asr.status == "ready"
            )
            same_config = (
                not self._asr_config_changed(self._asr_config, worker_config)
                if self._asr_config is not None
                else self._asr_signature == signature
            )
            if current_ready and same_config:
                return
            if not current_ready:
                self._asr_ready = False

        log.info(f"Switching ASR worker: {self._asr_type} -> {engine_type}")
        log.debug(f"ASR worker config: {_redact_settings_for_log(worker_config)}")
        # Reset interim state for the engine boundary. The active worker is
        # stopped before the target worker starts loading.
        self._reset_interim_state()
        with self._vad_lock:
            self._vad.flush()
            self._vad._reset()

        needs_local_download_check = engine_type not in (
            "openai-asr",
            "remote-whisper",
            "remote",
        )
        if engine_type == "nemotron" and _should_skip_nemotron_download(
            worker_config["nemotron_runtime"],
            worker_config["nemotron_server_url"],
            download_proxy,
        ):
            needs_local_download_check = False
        if engine_type == "qwen3-asr" and _should_skip_qwen3_download(
            worker_config["qwen3_runtime"],
            worker_config["qwen3_server_url"],
            download_proxy,
        ):
            needs_local_download_check = False

        cached = (
            is_asr_cached(engine_type, cache_model_key, hub)
            if needs_local_download_check
            else True
        )

        parent = (
            self._panel if self._panel and self._panel.isVisible() else self._overlay
        )

        target_state = {
            "type": engine_type,
            "signature": signature,
            "device": device,
            "funasr_model_key": funasr_model
            if engine_type == "funasr"
            else self._funasr_model_key,
            "whisper_model_size": model_size
            if engine_type == "whisper"
            else self._whisper_model_size,
            "config": worker_config,
            "display_name": display_name,
            "device_label": device_label,
        }

        if not cached:
            missing = get_missing_models(engine_type, cache_model_key, hub)
            missing = [m for m in missing if m["type"] != "silero-vad"]
            if missing:
                dlg = ModelDownloadDialog(
                    missing, hub=hub, proxy=download_proxy, parent=parent
                )
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    log.info(f"Download cancelled/failed: {engine_type}")
                    with self._asr_lock:
                        self._asr_ready = (
                            self._asr is not None and self._asr.status == "ready"
                        )
                    return

        with self._asr_lock:
            old_asr = self._asr
            prev_loading = self._loading_client
            old_config = dict(self._asr_config) if self._asr_config else None
            old_state = {
                "type": self._asr_type,
                "signature": self._asr_signature,
                "device": self._asr_device,
                "funasr_model_key": self._funasr_model_key,
                "whisper_model_size": self._whisper_model_size,
                "config": old_config,
                "display_name": (old_config or {}).get("display_name"),
                "device_label": (
                    self._format_asr_device_label(self._asr_type, old_config)
                    if old_config is not None
                    else self._asr_device
                ),
            }
            self._asr = None
            self._asr_ready = False
            self._asr_type = None
            self._asr_signature = None
            self._asr_config = None
            self._asr_error_count = 0
            self._asr_restart_state = None
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1
            switch_gen = self._asr_generation
        self._notify_asr_wake()

        dlg = _ModelLoadDialog(
            t("loading_model").format(name=display_name), parent=parent
        )

        new_asr = [None]
        restored_asr = [None]
        load_error = [None]
        restore_error = [None]
        cancelled = threading.Event()
        result_lock = threading.Lock()

        def _safe_shutdown(client):
            if client is None:
                return
            try:
                client.shutdown()
            except Exception:
                try:
                    client.terminate()
                except Exception:
                    pass

        def _is_aborted() -> bool:
            if cancelled.is_set():
                return True
            with self._asr_lock:
                return self._asr_generation != switch_gen

        def _load():
            # Abort any in-progress recovery/recycle worker before waiting for the
            # lifecycle lock so VRAM is freed immediately without dual-model loading.
            if prev_loading is not None and prev_loading is not old_asr:
                _safe_shutdown(prev_loading)
            with self._asr_lifecycle_lock:
                if old_asr is not None:
                    log.info(
                        f"Stopping old ASR worker before switch: pid={old_asr.pid}"
                    )
                    _safe_shutdown(old_asr)
                    self._release_memory_caches()
                if _is_aborted():
                    return
                try:
                    loaded = self._load_engine_client(worker_config)
                    with result_lock:
                        if _is_aborted():
                            _safe_shutdown(loaded)
                            self._release_memory_caches()
                        else:
                            new_asr[0] = loaded
                except Exception as e:
                    if _is_aborted():
                        return
                    load_error[0] = str(e)
                    # A remote server that is simply down or an invalid API URL is an expected,
                    # user-actionable condition, not a bug, so skip the noisy traceback for it.
                    expected = isinstance(e, (ConnectionError, ValueError))
                    log.error(
                        f"Failed to load ASR worker: {e}", exc_info=not expected
                    )
                    if old_config and not _is_aborted():
                        try:
                            log.info(
                                "Restoring previous ASR worker after switch failure"
                            )
                            restored = self._load_engine_client(old_config)
                            with result_lock:
                                if _is_aborted():
                                    _safe_shutdown(restored)
                                    self._release_memory_caches()
                                else:
                                    restored_asr[0] = restored
                        except Exception as restore_exc:
                            if not _is_aborted():
                                restore_error[0] = str(restore_exc)
                                log.error(
                                    f"Failed to restore previous ASR worker: {restore_exc}",
                                    exc_info=True,
                                )

        thread = threading.Thread(target=_load, daemon=True)
        thread.start()

        poll_timer = QTimer(dlg)

        def _check():
            if not thread.is_alive():
                poll_timer.stop()
                dlg.accept()

        poll_timer.setInterval(100)
        poll_timer.timeout.connect(_check)
        poll_timer.start()

        dlg.exec()
        poll_timer.stop()

        if thread.is_alive():
            log.warning(
                "Model load dialog dismissed while ASR worker load still active; cancelling"
            )
            with result_lock:
                cancelled.set()
                late_new, new_asr[0] = new_asr[0], None
                late_restored, restored_asr[0] = restored_asr[0], None
            with self._asr_lock:
                in_flight = self._loading_client
                if self._asr_generation == switch_gen:
                    self._asr_generation += 1
            self._notify_asr_wake()
            for c in (in_flight, late_new, late_restored):
                _safe_shutdown(c)
            if self._overlay:
                with self._asr_lock:
                    no_asr = self._asr is None
                if no_asr:
                    self._overlay.update_asr_device("ASR unavailable")
            return

        def _activate_asr(client, state) -> bool:
            with self._asr_lock:
                if self._asr_generation != switch_gen:
                    return False
                self._asr = client
                self._asr_type = state["type"]
                self._asr_signature = state["signature"]
                self._asr_device = state["device"]
                self._asr_config = dict(state["config"]) if state["config"] else None
                self._funasr_model_key = state["funasr_model_key"]
                self._whisper_model_size = state["whisper_model_size"]
                self._asr_ready = True
                self._asr_error_count = 0
                self._asr_restart_state = dict(state)
                self._asr_restart_count = 0
                self._asr_worker_baseline_mb = None
                self._asr_generation += 1
            self._capture_worker_baseline(client)
            return True

        with result_lock:
            loaded_client = new_asr[0]
            restored_client = restored_asr[0]

        if loaded_client is not None:
            if not _activate_asr(loaded_client, target_state):
                _safe_shutdown(loaded_client)
                return
            self._last_failed_asr_signature = None
            if self._overlay:
                self._overlay.update_asr_device(
                    f"{display_name} [{target_state['device_label']}]"
                )
            log.info(f"ASR worker ready: {engine_type} on {target_state['device_label']}")
            return

        if restored_client is not None:
            if not _activate_asr(restored_client, old_state):
                _safe_shutdown(restored_client)
                return
            self._last_failed_asr_signature = signature
            restored_name = old_state.get("display_name") or old_state.get("type")
            if self._overlay:
                self._overlay.update_asr_device(
                    f"{restored_name} [{old_state.get('device_label', old_state['device'])}]"
                )
            QMessageBox.warning(
                parent,
                t("error_title"),
                t("error_load_asr").format(
                    error=(
                        f"{load_error[0] or 'unknown error'}\n"
                        f"{t('asr_restore_succeeded')}"
                    )
                ),
            )
            log.info(
                f"Previous ASR worker restored: "
                f"{old_state.get('type')} on "
                f"{old_state.get('device_label', old_state.get('device'))}"
            )
            return

        with self._asr_lock:
            if self._asr_generation != switch_gen:
                return

        self._last_failed_asr_signature = signature
        error = load_error[0] or "unknown error"
        if restore_error[0]:
            error = (
                f"{error}\n"
                f"{t('asr_restore_failed').format(error=restore_error[0])}"
            )
        QMessageBox.warning(
            parent,
            t("error_title"),
            t("error_load_asr").format(error=error),
        )

        if self._overlay:
            self._overlay.update_asr_device("ASR unavailable")

    def _capture_worker_baseline(self, client):
        """Capture initial ASR worker RSS right after activation for leak recycling."""
        pid = (
            client.worker_pid
            if hasattr(client, "worker_pid")
            else getattr(client, "pid", None)
        )
        if pid is None:
            return
        try:
            import psutil

            rss = psutil.Process(pid).memory_info().rss / 1024 / 1024
        except Exception:
            return
        with self._asr_lock:
            if self._asr is client and self._asr_worker_baseline_mb is None:
                self._asr_worker_baseline_mb = rss

    def _mem_snapshot(self) -> dict:
        rss_mb = self._mem_proc.memory_info().rss / 1024 / 1024
        # The ASR model (and its native-side leak) lives in the worker process now,
        # so sample its RSS too; the main process holds only VAD + Qt.
        worker_rss_mb = 0.0
        worker_pid = self.get_asr_worker_pid()
        if worker_pid is not None:
            try:
                import psutil

                worker_rss_mb = (
                    psutil.Process(worker_pid).memory_info().rss / 1024 / 1024
                )
            except Exception:
                worker_rss_mb = 0.0
        gpu_alloc_mb = 0.0
        gpu_reserved_mb = 0.0
        try:
            if torch.cuda.is_available():
                gpu_alloc_mb = torch.cuda.memory_allocated() / 1024 / 1024
                gpu_reserved_mb = torch.cuda.memory_reserved() / 1024 / 1024
        except Exception:
            pass
        try:
            msgs = len(self._overlay._messages) if self._overlay else 0
        except Exception:
            msgs = 0
        with self._vad_lock:
            vad_buf = len(self._vad._speech_buffer)
        return {
            "rss": rss_mb,
            "worker_rss": worker_rss_mb,
            "total_rss": rss_mb + worker_rss_mb,
            "gpu_alloc": gpu_alloc_mb,
            "gpu_reserved": gpu_reserved_mb,
            "msgs": msgs,
            "vad_buf": vad_buf,
        }

    def _log_mem_after_asr(self, kind: str, audio_seconds: float, asr_ms: float):
        self._mem_asr_call_count += 1
        snap = self._mem_snapshot()
        delta = snap["rss"] - self._mem_last_mb
        total_delta = snap["rss"] - self._mem_baseline_mb
        self._mem_last_mb = snap["rss"]
        with self._stats_lock:
            asr_count = self._asr_count
        log.info(
            f"MEM[asr#{self._mem_asr_call_count}:{kind}] RSS={snap['rss']:.1f}MB "
            f"(Δ{delta:+.2f} since last, {total_delta:+.1f} since start) "
            f"worker_rss={snap['worker_rss']:.0f}MB "
            f"GPU(main alloc/reserved)={snap['gpu_alloc']:.0f}/{snap['gpu_reserved']:.0f}MB "
            f"audio={audio_seconds:.1f}s asr={asr_ms:.0f}ms "
            f"outputs={asr_count} msgs={snap['msgs']} vad_buf={snap['vad_buf']}"
        )
        self._check_memory_threshold(snap["total_rss"])

    def _release_memory_caches(self):
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _run_asr(self, audio: np.ndarray, kind: str, **kwargs):
        audio_seconds = len(audio) / 16000
        asr_start = time.perf_counter()
        # Snapshot the active client under the lock, then release it: the blocking
        # cross-process transcribe must not hold _asr_lock, or a slow/hung worker
        # would freeze the Qt thread on every settings change. ASRClient serializes
        # its own pipe access, and only this (single) ASR thread calls transcribe.
        with self._asr_lock:
            if not self._asr_ready or self._asr is None:
                return None, 0.0
            client = self._asr
            asr_type = self._asr_type
            funasr_key = self._funasr_model_key
        try:
            self._apply_pending_asr_settings(client, asr_type, funasr_key)
            result = client.transcribe(audio, **kwargs)
        except (ASRWorkerExited, ASRWorkerTimeout) as exc:
            asr_ms = (time.perf_counter() - asr_start) * 1000
            self._log_mem_after_asr(f"{kind}:error", audio_seconds, asr_ms)
            self._recover_asr_worker(client, str(exc))
            raise
        except ASRWorkerError as exc:
            asr_ms = (time.perf_counter() - asr_start) * 1000
            self._log_mem_after_asr(f"{kind}:error", audio_seconds, asr_ms)
            fatal = False
            with self._asr_lock:
                if self._asr is client:
                    self._asr_error_count += 1
                    fatal = not exc.recoverable or self._asr_error_count >= 3
            if fatal:
                self._mark_asr_unavailable(str(exc), client)
            raise
        except Exception:
            asr_ms = (time.perf_counter() - asr_start) * 1000
            self._log_mem_after_asr(f"{kind}:error", audio_seconds, asr_ms)
            raise
        with self._asr_lock:
            if self._asr is client:
                self._asr_error_count = 0
                self._asr_restart_count = 0
        asr_ms = (time.perf_counter() - asr_start) * 1000
        self._log_mem_after_asr(kind, audio_seconds, asr_ms)
        return result, asr_ms

    def _wait_recovery_backoff(self, seconds: float, expected_gen: int) -> bool:
        """Sleep up to `seconds`, returning False early if stopping or superseded."""
        deadline = time.monotonic() + seconds
        while True:
            with self._asr_lock:
                if not self._running or self._asr_generation != expected_gen:
                    return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True
            with self._asr_wake_cond:
                self._asr_wake_cond.wait(timeout=min(0.2, remaining))

    def _start_worker_from_state(self, state: dict, expected_gen: int) -> bool:
        """Load a worker from a saved state and activate it only if no newer engine
        switch happened in the meantime (generation guard). Caller MUST hold
        self._asr_lifecycle_lock so two GPU workers never load concurrently."""
        with self._asr_lock:
            if self._asr_generation != expected_gen or not self._running:
                return False
        try:
            client = self._load_engine_client(state["config"])
        except Exception as e:
            log.error(f"ASR worker (re)start failed: {e}", exc_info=True)
            return False
        stale = None
        with self._asr_lock:
            if self._asr_generation != expected_gen or not self._running:
                stale = client
            else:
                self._asr = client
                self._asr_type = state["type"]
                self._asr_signature = state["signature"]
                self._asr_device = state["device"]
                self._asr_config = dict(state["config"]) if state["config"] else None
                self._funasr_model_key = state["funasr_model_key"]
                self._whisper_model_size = state["whisper_model_size"]
                self._asr_ready = True
                self._asr_error_count = 0
                self._asr_restart_state = dict(state)
                self._asr_worker_baseline_mb = None
                self._asr_generation += 1
        if stale is not None:
            log.info("Discarding superseded ASR worker (newer switch won the race)")
            try:
                stale.shutdown()
            except Exception:
                try:
                    stale.terminate()
                except Exception:
                    pass
            self._release_memory_caches()
            return False
        self._capture_worker_baseline(client)
        name = state.get("display_name") or state.get("type")
        if self._overlay:
            self._overlay.update_asr_device(
                f"{name} [{state.get('device_label', state['device'])}]"
            )
        return True

    def _recover_asr_worker(self, dead_client, reason: str):
        """Auto-restart a worker that died mid-session with bounded backoff retries.
        Serialized via _asr_lifecycle_lock so concurrent engine switches cannot
        co-load two GPU models on an 8GB card."""
        with self._asr_lifecycle_lock:
            with self._asr_lock:
                if self._asr is not dead_client:
                    return  # an engine switch already replaced/cleared it
                state = (
                    dict(self._asr_restart_state) if self._asr_restart_state else None
                )
                start_attempt = self._asr_restart_count + 1
                self._asr = None
                self._asr_ready = False
                self._asr_type = None
                self._asr_signature = None
                self._asr_config = None
                self._asr_error_count = 0
                self._asr_worker_baseline_mb = None
                self._asr_generation += 1
                gen = self._asr_generation
            try:
                dead_client.shutdown()
            except Exception:
                try:
                    dead_client.terminate()
                except Exception:
                    pass
            self._release_memory_caches()

        if not self._running:
            return  # shutting down; do not spawn a replacement worker
        if (
            state is None
            or not state.get("config")
            or start_attempt > self._asr_restart_max
        ):
            log.error(
                f"ASR worker died and auto-restart gave up after "
                f"{self._asr_restart_max} attempts: {reason}"
            )
            if self._overlay:
                self._overlay.update_asr_device("ASR unavailable")
            return

        for attempt in range(start_attempt, self._asr_restart_max + 1):
            if attempt > start_attempt:
                backoff = 1.0 if (attempt - start_attempt) == 1 else 3.0
                log.info(
                    f"Waiting {backoff:.1f}s before ASR auto-restart attempt "
                    f"{attempt}/{self._asr_restart_max}"
                )
                if not self._wait_recovery_backoff(backoff, gen):
                    return
            with self._asr_lifecycle_lock:
                with self._asr_lock:
                    if not self._running or self._asr_generation != gen:
                        return  # superseded by engine switch or shutdown
                    self._asr_restart_count = attempt
                log.warning(
                    f"ASR worker died ({reason}); auto-restart attempt "
                    f"{attempt}/{self._asr_restart_max}"
                )
                self._release_memory_caches()
                if self._start_worker_from_state(state, gen):
                    log.info(
                        f"ASR worker auto-restarted: {state.get('type')} on "
                        f"{state.get('device_label', state.get('device'))}"
                    )
                    return
                with self._asr_lock:
                    if not self._running or self._asr_generation != gen:
                        return

        with self._asr_lock:
            still_down = (
                self._asr is None
                and self._asr_generation == gen
                and self._running
            )
        if still_down:
            log.error(
                f"ASR worker died and auto-restart gave up after "
                f"{self._asr_restart_max} attempts: {reason}"
            )
            if self._overlay:
                self._overlay.update_asr_device("ASR unavailable")

    def _maybe_recycle_asr_worker(self, force_check: bool = False):
        """Recycle the worker once its RSS grows well past the post-load baseline, to
        bound native-side leaks that accumulate in the long-lived worker process.
        Runs both on idle pauses and on a wall-clock interval at clean segment
        boundaries so continuous live streams cannot starve recycling."""
        if not self._running:
            return
        now = time.monotonic()
        if (
            not force_check
            and (now - self._asr_last_recycle_check) < self._asr_recycle_check_interval
        ):
            return
        self._asr_last_recycle_check = now
        with self._asr_lock:
            client = self._asr
            if not self._asr_ready or client is None or self._asr_recycling:
                return
            state = dict(self._asr_restart_state) if self._asr_restart_state else None
        if state is None or not state.get("config"):
            return
        worker_pid = (
            client.worker_pid
            if hasattr(client, "worker_pid")
            else getattr(client, "pid", None)
        )
        if worker_pid is None:
            return
        try:
            import psutil

            rss = psutil.Process(worker_pid).memory_info().rss / 1024 / 1024
        except Exception:
            return
        with self._asr_lock:
            if self._asr is not client:
                return
            if self._asr_worker_baseline_mb is None:
                self._asr_worker_baseline_mb = rss
                return
            baseline = self._asr_worker_baseline_mb
        if rss < baseline + self._asr_recycle_delta_mb:
            return
        log.warning(
            f"ASR worker RSS={rss:.0f}MB grew "
            f"{rss - baseline:.0f}MB over baseline; recycling"
        )
        self._recycle_asr_worker(client, state)

    def _recycle_asr_worker(self, old_client, state: dict):
        # Graceful stop-then-start serialized by _asr_lifecycle_lock (no VRAM doubling).
        # The generation guard makes a concurrent engine switch win over this recycle.
        with self._asr_lifecycle_lock:
            with self._asr_lock:
                if self._asr is not old_client or not self._running:
                    return
                self._asr = None
                self._asr_ready = False
                self._asr_recycling = True
                self._asr_worker_baseline_mb = None
                self._asr_generation += 1
                gen = self._asr_generation
            try:
                old_client.shutdown()
            except Exception:
                try:
                    old_client.terminate()
                except Exception:
                    pass
            self._release_memory_caches()
            if not self._running:
                with self._asr_lock:
                    self._asr_recycling = False
                return
            started = self._start_worker_from_state(state, gen)

        # One bounded backoff retry if initial reload hit a transient GPU reclaim hiccup
        if not started and self._running:
            if self._wait_recovery_backoff(1.0, gen):
                with self._asr_lifecycle_lock:
                    with self._asr_lock:
                        still_mine = self._running and self._asr_generation == gen
                    if still_mine:
                        self._release_memory_caches()
                        started = self._start_worker_from_state(state, gen)

        with self._asr_lock:
            self._asr_recycling = False
            still_down = (
                self._asr is None
                and self._asr_generation == gen
                and self._running
            )
        if started:
            log.info(
                f"ASR worker recycled: {state.get('type')} on "
                f"{state.get('device_label', state.get('device'))}"
            )
        elif still_down:
            log.error("ASR worker recycle failed to restart")
            if self._overlay:
                self._overlay.update_asr_device("ASR unavailable")

    def _check_memory_threshold(self, rss_mb: float):
        with self._mem_lock:
            if self._mem_warned or rss_mb < self._mem_threshold_mb:
                return
            self._mem_warned = True
        log.warning(
            f"Memory ceiling reached: combined RSS (main+worker)={rss_mb:.0f}MB "
            f"(threshold {self._mem_threshold_mb}MB). "
            f"Recommend restarting LiveTranslate to free C-side allocator caches."
        )
        title = "LiveTranslate"
        msg = t("mem_warning_msg").format(rss=int(rss_mb))
        self._memory_warning_signal.emit(title, msg)
        if self._mem_warning_callback is not None:
            self._memory_warning_rss_signal.emit(rss_mb)

    def _dispatch_memory_warning_callback(self, rss_mb: float):
        cb = self._mem_warning_callback
        if cb is not None:
            try:
                cb(rss_mb)
            except Exception as e:
                log.warning(f"Memory warning callback failed: {e}")

    def set_memory_warning_callback(self, callback):
        self._mem_warning_callback = callback

    def _log_mem_periodic(self):
        snap = self._mem_snapshot()
        total_delta = snap["rss"] - self._mem_baseline_mb
        with self._stats_lock:
            asr_count = self._asr_count
            tl_count = self._translate_count
        log.info(
            f"MEM[tick] RSS={snap['rss']:.1f}MB ({total_delta:+.1f} since start) "
            f"worker_rss={snap['worker_rss']:.0f}MB "
            f"GPU(main alloc/reserved)={snap['gpu_alloc']:.0f}/{snap['gpu_reserved']:.0f}MB "
            f"msgs={snap['msgs']} asr_calls={self._mem_asr_call_count} "
            f"asr_count={asr_count} tl_count={tl_count}"
        )
        self._check_memory_threshold(snap["total_rss"])

    def _compute_cost_locked(self):
        if self._input_price > 0 or self._output_price > 0:
            return (
                self._total_prompt_tokens * self._input_price
                + self._total_completion_tokens * self._output_price
            ) / 1_000_000
        return 0.0

    def _compute_cost(self):
        with self._stats_lock:
            return self._compute_cost_locked()

    def _snapshot_stats(self):
        with self._stats_lock:
            return (
                self._asr_count,
                self._translate_count,
                self._total_prompt_tokens,
                self._total_completion_tokens,
                self._compute_cost_locked(),
            )

    def _translate_async(
        self, msg_id, text, source_lang, extra_langs=None, subwin_langs=None
    ):
        """Translate text and update UI with streaming display."""
        try:
            with self._translator_lock:
                translator = self._translator
                target_lang = self._target_language
            if translator is None:
                self._transcript.finalize_no_translation(msg_id)
                return
            tl_start = time.perf_counter()
            translated = None
            for partial in translator.translate_iter(text, source_lang):
                translated = partial
                if self._overlay:
                    self._overlay.update_streaming(msg_id, partial)
            tl_ms = (time.perf_counter() - tl_start) * 1000
            pt, ct = translator.last_usage
            with self._stats_lock:
                self._translate_count += 1
                self._total_prompt_tokens += pt
                self._total_completion_tokens += ct
                asr_c = self._asr_count
                tl_c = self._translate_count
                pt_tot = self._total_prompt_tokens
                ct_tot = self._total_completion_tokens
                cost = self._compute_cost_locked()
            log.info(f"Translate ({tl_ms:.0f}ms): {translated}")
            if translated:
                self._transcript.write_translation(msg_id, translated)
            else:
                self._transcript.finalize_no_translation(msg_id)
            if self._overlay:
                self._overlay.update_translation(msg_id, translated, tl_ms)
                self._overlay.update_stats(asr_c, tl_c, pt_tot, ct_tot, cost)
            subwin_visible, current_subwin_langs = self._get_subwin_snapshot()
            if self._subwin and subwin_visible and translated:
                tl_dict = {target_lang: translated}
                eff_subwin_langs = (
                    subwin_langs if subwin_langs is not None else current_subwin_langs
                )
                for lang in eff_subwin_langs:
                    if is_same_language(lang, target_lang):
                        tl_dict[lang] = translated
                    elif is_same_language(lang, source_lang):
                        tl_dict[lang] = text
                needed_extra = (
                    {
                        lang
                        for lang in extra_langs
                        if lang not in tl_dict
                        and not is_same_language(lang, target_lang)
                    }
                    if extra_langs
                    else set()
                )
                if needed_extra:
                    self._translate_extra_langs(
                        text,
                        source_lang,
                        needed_extra,
                        tl_dict,
                        translator=translator,
                    )
                self._subwin.update_text(text, tl_dict)
        except RepetitionError:
            log.warning(
                "Repetition loop detected, model may not support structured output well"
            )
            self._transcript.finalize_no_translation(msg_id)
            if self._overlay:
                self._overlay.update_translation(
                    msg_id, f"[{t('error_repetition')}]", 0
                )
        except Exception as e:
            import openai

            if isinstance(
                e,
                (
                    openai.APIConnectionError,
                    openai.APITimeoutError,
                    openai.AuthenticationError,
                    openai.APIStatusError,
                    TimeoutError,
                    ConnectionError,
                ),
            ):
                log.warning(f"Translate error: {e}")
            else:
                log.error(f"Translate error: {e}", exc_info=True)
            self._transcript.finalize_no_translation(msg_id)
            if self._overlay:
                self._overlay.update_translation(msg_id, f"[error: {e}]", 0)

    def _translate_extra_langs(
        self, text, source_lang, extra_langs, tl_dict, translator=None
    ):
        """Translate into additional languages for subtitle window (parallel).
        Uses dedicated _extra_tl_executor so nested waits can never starve
        and deadlock _tl_executor workers."""
        if translator is None:
            with self._translator_lock:
                translator = self._translator
        if translator is None:
            return
        executor = self._extra_tl_executor
        if executor is None:
            return

        def _do_translate(lang):
            lang_translator = translator.with_target_language(lang)
            return lang, lang_translator.translate(text, source_lang)

        futures = []
        for lang in extra_langs:
            try:
                futures.append(executor.submit(_do_translate, lang))
            except RuntimeError:
                log.warning("Extra translation executor shut down, skipping")
                break

        for future in as_completed(futures):
            try:
                lang, result = future.result()
                tl_dict[lang] = result
                log.info(f"Extra translate [{lang}]: {result}")
            except Exception as e:
                import openai

                if isinstance(
                    e,
                    (
                        openai.APIConnectionError,
                        openai.APITimeoutError,
                        openai.AuthenticationError,
                        openai.APIStatusError,
                        TimeoutError,
                        ConnectionError,
                    ),
                ):
                    log.warning(f"Extra translate error: {e}")
                else:
                    log.error(f"Extra translate error: {e}", exc_info=True)

    def _translate_subwin_only(
        self, text, source_lang, extra_langs, target_lang=None, subwin_langs=None
    ):
        """Translate only for subtitle window when primary target == source language."""
        with self._translator_lock:
            translator = self._translator
            snap_target = self._target_language
        eff_target = target_lang or snap_target
        tl_dict = {eff_target: text}  # same language, use original
        for lang in subwin_langs or ():
            if is_same_language(lang, source_lang) or is_same_language(
                lang, eff_target
            ):
                tl_dict[lang] = text
        self._translate_extra_langs(
            text, source_lang, extra_langs, tl_dict, translator=translator
        )
        subwin_visible, _ = self._get_subwin_snapshot()
        if self._subwin and subwin_visible:
            self._subwin.update_text(text, tl_dict)

    def start(self):
        if self._running:
            return
        self.update_subwin_snapshot()
        _, subwin_langs = self._get_subwin_snapshot()
        n = max(1, len(subwin_langs))
        old_tl = self._tl_executor
        old_extra = self._extra_tl_executor
        self._tl_executor = ThreadPoolExecutor(
            max_workers=max(8, n + 1), thread_name_prefix="tl-main"
        )
        self._extra_tl_executor = ThreadPoolExecutor(
            max_workers=max(8, n * 2), thread_name_prefix="tl-extra"
        )
        if old_tl is not None:
            old_tl.shutdown(wait=False)
        if old_extra is not None:
            old_extra.shutdown(wait=False)
        with self._asr_queue_cond:
            self._asr_queue.clear()
            self._asr_queue_stopped = False
        self._running = True
        self._paused = False
        try:
            self._audio.start()
        except Exception:
            self._running = False
            raise
        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True
        )
        self._asr_thread = threading.Thread(
            target=self._asr_loop, daemon=True
        )
        self._capture_thread.start()
        self._asr_thread.start()
        # Periodic memory snapshot every 30s
        if self._mem_periodic_timer is None:
            self._mem_periodic_timer = QTimer(self)
            self._mem_periodic_timer.timeout.connect(self._log_mem_periodic)
            self._mem_periodic_timer.start(30000)
        snap = self._mem_snapshot()
        log.info(
            f"MEM[start] RSS={snap['rss']:.1f}MB "
            f"GPU(alloc/reserved)={snap['gpu_alloc']:.0f}/{snap['gpu_reserved']:.0f}MB "
            f"(baseline for delta tracking)"
        )
        log.info("Pipeline started (capture + ASR threads)")

    def stop(self):
        was_running = self._running
        self._running = False
        self._notify_asr_wake()
        try:
            self._audio.stop()
            if self._capture_thread:
                self._capture_thread.join(timeout=3)
                self._capture_thread = None
            with self._asr_queue_cond:
                self._asr_queue.clear()
                self._asr_queue_stopped = True
                self._asr_queue_cond.notify_all()
            asr_thread_hung = False
            if self._asr_thread:
                self._asr_thread.join(timeout=10)
                if self._asr_thread.is_alive():
                    asr_thread_hung = True
                    log.warning(
                        "ASR thread still running after timeout, terminating worker"
                    )
                    self._shutdown_asr_worker()
                    self._asr_thread.join(timeout=2)
                self._asr_thread = None
            # Flush remaining VAD buffer after pipeline threads are done
            if was_running and not asr_thread_hung:
                with self._vad_lock:
                    if self._interim_active:
                        remaining = self._vad.force_flush()
                    else:
                        remaining = self._vad.flush()
                if remaining is not None and self._asr_ready:
                    if self._interim_active:
                        self._process_interim_final(remaining)
                    else:
                        self._process_segment(remaining)
            self._reset_interim_state()
            tl_exec, self._tl_executor = self._tl_executor, None
            extra_exec, self._extra_tl_executor = self._extra_tl_executor, None
            if tl_exec is not None:
                tl_exec.shutdown(wait=True)
            if extra_exec is not None:
                extra_exec.shutdown(wait=True)
            with self._translator_lock:
                translator = self._translator
            if translator is not None:
                try:
                    translator.close()
                except Exception as e:
                    log.debug(f"Error closing translator on stop: {e}")
            self._transcript.close()
            if self._mem_periodic_timer is not None:
                try:
                    self._mem_periodic_timer.stop()
                except Exception:
                    pass
                self._mem_periodic_timer = None
            if was_running:
                snap = self._mem_snapshot()
                total_delta = snap["rss"] - self._mem_baseline_mb
                with self._stats_lock:
                    asr_count = self._asr_count
                log.info(
                    f"MEM[stop] RSS={snap['rss']:.1f}MB ({total_delta:+.1f} since start) "
                    f"GPU(alloc/reserved)={snap['gpu_alloc']:.0f}/{snap['gpu_reserved']:.0f}MB "
                    f"asr_calls={self._mem_asr_call_count} outputs={asr_count}"
                )
            self._shutdown_asr_worker()
            if was_running:
                log.info("Pipeline stopped")
        finally:
            self._detach_log_handler()

    def pause(self):
        self._paused = True
        with self._vad_lock:
            self._vad._reset()
        self._reset_interim_state()
        if self._overlay:
            self._overlay.update_monitor(0.0, 0.0)
        log.info("Pipeline paused")

    def resume(self):
        self._paused = False
        log.info("Pipeline resumed")

    def _emit_recognized_text(
        self, original_text: str, source_lang: str, asr_ms: float = 0, interim: bool = False
    ):
        """Filter by ASR language, record transcript/overlay, and dispatch translation."""
        asr_lang_setting = self._get_setting("asr_language", "auto") or "auto"
        if asr_lang_setting != "auto" and (
            normalize_lang_code(source_lang) != normalize_lang_code(asr_lang_setting)
        ):
            log.info(
                f"Language filter: expected '{asr_lang_setting}' but got '{source_lang}', "
                f"discarding: {original_text[:60]}"
            )
            return

        with self._stats_lock:
            self._asr_count += 1
            self._msg_id += 1
            msg_id = self._msg_id
        timestamp = datetime.now().strftime("%H:%M:%S")
        tag = ", interim" if interim else ""
        log.info(f"ASR [{source_lang}] ({asr_ms:.0f}ms{tag}): {original_text}")

        if self._overlay:
            self._overlay.add_message(
                msg_id, timestamp, original_text, source_lang, asr_ms
            )
        self._transcript.write_original(msg_id, timestamp, original_text)

        # Store for subtitle window (translation will be added later)
        self._last_original = original_text
        self._last_msg_id = msg_id

        with self._translator_lock:
            target_lang = self._target_language

        # Collect extra languages needed by subtitle window (beyond primary target & source)
        subwin_visible, subwin_langs = self._get_subwin_snapshot()
        extra_langs = set()
        if self._subwin and subwin_visible:
            extra_langs = {
                lang
                for lang in subwin_langs
                if not is_same_language(lang, target_lang)
                and not is_same_language(lang, source_lang)
            }

        if is_same_language(source_lang, target_lang):
            log.info(f"Same language ({source_lang} -> {target_lang}), no translation")
            self._transcript.finalize_no_translation(msg_id)
            if self._overlay:
                self._overlay.update_translation(msg_id, "", 0)
                asr_c, tl_c, pt_tot, ct_tot, cost = self._snapshot_stats()
                self._overlay.update_stats(asr_c, tl_c, pt_tot, ct_tot, cost)
            if self._subwin and subwin_visible:
                # Primary is same language; still need to translate extra langs
                if extra_langs:
                    executor = self._tl_executor
                    if executor is not None:
                        try:
                            executor.submit(
                                self._translate_subwin_only,
                                original_text,
                                source_lang,
                                extra_langs,
                                target_lang,
                                subwin_langs,
                            )
                        except RuntimeError:
                            pass
                else:
                    tl_dict = {target_lang: original_text}
                    for lang in subwin_langs:
                        if is_same_language(lang, source_lang) or is_same_language(
                            lang, target_lang
                        ):
                            tl_dict[lang] = original_text
                    self._subwin.update_text(original_text, tl_dict)
        else:
            executor = self._tl_executor
            if executor is None:
                log.warning("Translation executor shut down, skipping")
                return
            try:
                executor.submit(
                    self._translate_async,
                    msg_id,
                    original_text,
                    source_lang,
                    extra_langs or None,
                    subwin_langs if (self._subwin and subwin_visible) else None,
                )
            except RuntimeError:
                log.warning("Translation executor shut down, skipping")

    def _process_segment(self, speech_segment):
        """Run ASR + translation on a speech segment. Called from ASR thread and stop()."""
        seg_len = len(speech_segment) / 16000
        log.info(f"Speech segment: {seg_len:.1f}s")

        try:
            result, asr_ms = self._run_asr(speech_segment, "segment")
        except Exception as e:
            log.error(f"ASR error: {e}", exc_info=True)
            return
        if asr_ms == 0:
            return
        if asr_ms > 10000:
            log.warning(f"ASR took {asr_ms:.0f}ms, possible hang")
        if result is None:
            return

        original_text = result["text"].strip()
        if _is_noise_text(original_text, seg_len):
            log.debug(
                f"Noise filter: {seg_len:.1f}s segment produced '{result['text']}', skipping"
            )
            return

        self._emit_recognized_text(
            original_text, result["language"], asr_ms, interim=False
        )

    # ── Incremental ASR ──

    _segmenter_cache = _TEXT_SEGMENTER_CACHE
    _infer_segmenter_lang = staticmethod(_infer_segmenter_lang)
    _normalize_yasbd_lang = staticmethod(_normalize_yasbd_lang)
    _is_short_utterance = staticmethod(_is_short_utterance)
    _is_noise_text = staticmethod(_is_noise_text)

    @staticmethod
    def _get_segmenter(lang: str, text: str = ""):
        return _get_segmenter(lang, text, cache=LiveTranslateApp._segmenter_cache)

    def _split_sentences(self, text: str, lang: str = "en") -> list[str]:
        """Split text into sentences using yasbd, with comma fallback for long text."""
        return _split_sentences(text, lang, cache=self._segmenter_cache)

    def _strip_committed_overlap(self, text: str) -> str:
        """Remove text that overlaps with previously committed content."""
        return _strip_committed_overlap(text, self._interim_committed_tail)

    def _do_interim_asr(self) -> bool:
        """Run ASR on current VAD buffer, output complete sentences, trim consumed audio.
        Returns True if any sentences were committed."""
        with self._vad_lock:
            audio, epoch = self._vad.peek_buffer_with_epoch()
            sample_rate = self._vad.sample_rate
        if len(audio) == 0:
            return False
        duration = len(audio) / sample_rate

        # Don't bother with very short buffers
        if duration < 1.5:
            return False

        # Word timestamp alignment is expensive for repeated interim passes.
        # The proportional trim path below is less exact but keeps long runs stable.
        use_word_ts = False

        try:
            result, asr_ms = (
                self._run_asr(audio, "interim", word_timestamps=use_word_ts)
                if use_word_ts
                else self._run_asr(audio, "interim")
            )
        except Exception as e:
            log.error(f"Interim ASR error: {e}", exc_info=True)
            return False

        if asr_ms == 0:
            return False

        if result is None:
            return False

        full_text = result["text"].strip()
        if _is_noise_text(full_text):
            return False

        # Strip echo from previous commit's overlap
        full_text = self._strip_committed_overlap(full_text)
        if not full_text:
            return False

        split_start = time.perf_counter()
        sentences = self._split_sentences(full_text, result["language"])
        split_ms = (time.perf_counter() - split_start) * 1000
        if len(sentences) <= 1:
            return False
        log.debug(
            f"Interim split [{result['language']}] ({split_ms:.1f}ms): "
            f"{len(sentences)} parts -> {sentences}"
        )

        # All but last are complete; last is still being spoken
        complete = sentences[:-1]

        committed_text = "".join(complete)
        if not committed_text.strip():
            return False

        # Stage sentences locally without mutating self._interim_pending yet:
        # if nothing is long enough to commit, we leave audio untrimmed and
        # _interim_pending untouched so the next pass will not duplicate short text.
        emitted_texts = []
        next_pending = self._interim_pending
        for sent in complete:
            text = sent.strip()
            if not text:
                continue
            if next_pending:
                sep = (
                    " "
                    if next_pending[-1].isascii() and text[0].isascii()
                    else ""
                )
                candidate = f"{next_pending}{sep}{text}"
            else:
                candidate = text
            if self._is_short_utterance(candidate):
                next_pending = candidate
                log.debug(
                    f"Interim short utterance staged: '{text}', candidate='{candidate}'"
                )
                continue
            emitted_texts.append(candidate)
            next_pending = ""

        if not emitted_texts:
            return False

        # Determine trim point
        total_samples = len(audio)
        if use_word_ts and result.get("words"):
            words = result["words"]
            committed_lower = committed_text.lower().rstrip()
            char_pos = 0
            last_word_end = 0.0
            for w in words:
                word_text = w["word"].strip()
                idx = committed_lower.find(word_text.lower(), char_pos)
                if idx >= 0:
                    char_pos = idx + len(word_text)
                    last_word_end = w["end"]
                if char_pos >= len(committed_lower):
                    break
            trim_samples = int(last_word_end * sample_rate)
        else:
            # Proportional trim with safety margin to reduce echo
            ratio = len(committed_text) / max(len(full_text), 1)
            margin = int(0.3 * sample_rate)  # 0.3s extra trim to avoid re-recognition
            trim_samples = int(ratio * total_samples) + margin
            # Don't over-trim: keep at least 0.5s for the remaining sentence
            max_trim = total_samples - int(0.5 * sample_rate)
            trim_samples = min(trim_samples, max(max_trim, 0))
            # Minimum trim to prevent re-recognition loops
            min_trim = int(0.3 * sample_rate)
            if trim_samples < min_trim and trim_samples > 0:
                trim_samples = min(min_trim, total_samples // 2)

        if trim_samples <= 0:
            return False

        trim_seconds = trim_samples / sample_rate
        # Atomically verify VAD buffer epoch and trim BEFORE committing sentences.
        # If _capture_loop flushed, split, or reset the buffer while ASR was running,
        # trim_front returns False so we abort cleanly without trimming the new
        # utterance or duplicating the already-queued vad_flush segment.
        with self._vad_lock:
            trimmed = self._vad.trim_front(trim_seconds, expected_epoch=epoch)
        if not trimmed:
            log.debug(
                f"Interim ASR skipped commit: VAD buffer epoch changed or empty (epoch={epoch})"
            )
            return False

        self._interim_pending = next_pending
        for text in emitted_texts:
            self._process_segment_text(text, result["language"], asr_ms)

        # Track committed text tail for echo dedup
        self._interim_committed_tail = (
            committed_text[-50:] if len(committed_text) > 50 else committed_text
        )

        self._interim_active = True
        log.info(
            f"Interim ASR: committed {len(emitted_texts)} sentence(s), "
            f"trimmed {trim_seconds:.2f}s"
        )
        return True

    def _process_segment_text(self, text: str, source_lang: str, asr_ms: float = 0):
        """Output a text result (from interim or final) — similar to _process_segment but skips ASR."""
        original_text = text.strip()
        if _is_noise_text(original_text):
            return
        self._emit_recognized_text(original_text, source_lang, asr_ms, interim=True)

    def _process_interim_final(self, speech_segment):
        """Handle VAD flush after interim outputs were already made."""
        seg_len = len(speech_segment) / 16000
        log.info(f"Interim final segment: {seg_len:.1f}s")

        try:
            result, asr_ms = self._run_asr(speech_segment, "interim_final")
        except Exception as e:
            log.error(f"Interim final ASR error: {e}", exc_info=True)
            return
        if asr_ms == 0:
            return

        if result is None:
            # Flush any remaining pending
            if self._interim_pending:
                text = self._interim_pending
                self._interim_pending = ""
                lang = self._get_setting("asr_language", "auto") or "auto"
                if lang == "auto":
                    lang = "unknown"
                self._process_segment_text(text, lang)
            return

        original_text = result["text"].strip()

        # Strip echo from previous commit's overlap
        original_text = self._strip_committed_overlap(original_text)

        # Prepend any remaining pending short utterances
        if self._interim_pending:
            sep = (
                " "
                if original_text
                and self._interim_pending[-1].isascii()
                and original_text[0].isascii()
                else ""
            )
            original_text = f"{self._interim_pending}{sep}{original_text}".strip()
            self._interim_pending = ""

        if _is_noise_text(original_text, seg_len):
            log.debug(
                f"Noise filter: {seg_len:.1f}s segment produced '{original_text}', skipping"
            )
            return

        self._process_segment_text(original_text, result["language"], asr_ms)

    def _capture_loop(self):
        silence_chunk = np.zeros(
            int(
                self._config["audio"]["sample_rate"]
                * self._config["audio"]["chunk_duration"]
            ),
            dtype=np.float32,
        )
        while self._running:
            item = self._audio.get_audio(timeout=1.0)
            if item is None:
                if not self._paused:
                    with self._vad_lock:
                        is_speaking = self._vad._is_speaking
                        n = (
                            self._vad._get_effective_silence_limit() + 1
                            if is_speaking
                            else 0
                        )
                    if is_speaking:
                        for _ in range(n):
                            with self._vad_lock:
                                if not self._vad._is_speaking:
                                    break
                                seg = self._vad.process_chunk(silence_chunk)
                            if seg is not None and self._asr_ready:
                                self._enqueue_asr("vad_flush", seg)
                                break
                continue

            chunk, mic_rms = item

            if self._paused:
                continue

            rms = float(np.sqrt(np.mean(chunk**2)))

            with self._vad_lock:
                speech_segment = self._vad.process_chunk(chunk)
                vad_conf = self._vad.last_confidence
                is_speaking = self._vad._is_speaking
                buf_samples = self._vad._speech_samples

            if self._overlay:
                self._overlay.update_monitor(rms, vad_conf, mic_rms)

            if speech_segment is None:
                # Still accumulating — check for interim ASR
                if self._incremental_enabled and self._asr_ready and is_speaking:
                    total_dur = buf_samples / 16000
                    elapsed = (buf_samples - self._last_interim_samples) / 16000
                    now = time.perf_counter()
                    cooldown = now - self._last_interim_check_time
                    if (
                        total_dur >= self._interim_interval
                        and elapsed >= self._interim_interval
                        and cooldown >= 1.0
                    ):
                        self._last_interim_check_time = now
                        self._enqueue_asr("interim", None)
                continue

            if not self._asr_ready:
                log.debug("ASR not ready, dropping segment")
                continue

            self._enqueue_asr("vad_flush", speech_segment)

    def _enqueue_asr(self, seg_type: str, segment):
        with self._asr_queue_cond:
            if self._asr_queue_stopped:
                return
            if seg_type == "interim" and any(
                item is not None and item[0] == "interim" for item in self._asr_queue
            ):
                return
            if len(self._asr_queue) >= self._asr_queue_max:
                dropped = self._asr_queue.popleft()
                log.warning(f"ASR queue full, dropped {dropped[0]} segment")
            self._asr_queue.append((seg_type, segment))
            self._asr_queue_cond.notify()

    def _dequeue_asr(self, timeout: float = 1.0):
        """Wait for next ASR queue item. Returns (has_item, item); (True, None) on stop."""
        deadline = time.monotonic() + timeout
        with self._asr_queue_cond:
            while not self._asr_queue and not self._asr_queue_stopped:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, None
                self._asr_queue_cond.wait(timeout=remaining)
            if self._asr_queue_stopped:
                return True, None
            return True, self._asr_queue.popleft()

    def _asr_loop(self):
        while self._running:
            has_item, item = self._dequeue_asr(timeout=1.0)
            if not has_item:
                # Idle moment: recycle a bloated worker while no audio is waiting.
                # Guarded so an unexpected error can never kill this thread (which
                # would itself silence ASR permanently).
                if not self._interim_active:
                    try:
                        self._maybe_recycle_asr_worker(force_check=True)
                    except Exception:
                        log.error("ASR worker recycle check failed", exc_info=True)
                continue

            if item is None:
                break

            seg_type, segment = item

            if seg_type == "vad_flush":
                if self._interim_active:
                    self._process_interim_final(segment)
                else:
                    self._process_segment(segment)
                self._reset_interim_state()
                # Safe segment boundary: run wall-clock periodic recycle check so
                # continuous live streams cannot starve native leak recycling.
                try:
                    self._maybe_recycle_asr_worker(force_check=False)
                except Exception:
                    log.error("ASR worker recycle check failed", exc_info=True)
            elif seg_type == "interim":
                self._drain_interim_duplicates()
                self._do_interim_asr()
                with self._vad_lock:
                    self._last_interim_samples = self._vad._speech_samples

    def _drain_interim_duplicates(self):
        """Drop any immediately queued duplicate interim tokens without disturbing FIFO order."""
        with self._asr_queue_cond:
            while (
                self._asr_queue
                and self._asr_queue[0] is not None
                and self._asr_queue[0][0] == "interim"
            ):
                self._asr_queue.popleft()


def main():
    setup_logging()
    log.info("LiveTranslate starting...")
    config = load_config()
    config.setdefault("asr", {})
    config["asr"].setdefault("asr_engine", "funasr")
    config["asr"].setdefault("funasr_model", DEFAULT_FUNASR_MODEL)
    saved = _load_saved_settings()
    migrate_funasr_settings(saved)

    # Log actual effective config
    _asr_eng = (saved or {}).get("asr_engine", config["asr"].get("asr_engine", "funasr"))
    _funasr_model = (saved or {}).get(
        "funasr_model", config["asr"].get("funasr_model", DEFAULT_FUNASR_MODEL)
    )
    _active_idx = (saved or {}).get("active_model", 0)
    _models = (saved or {}).get("models", [])
    if 0 <= _active_idx < len(_models):
        _m = _models[_active_idx]
        _model_info = f"{_m.get('name', '?')} ({_m.get('model', '?')})"
    else:
        _model_info = f"{config['translation']['model']} (default)"
    if _asr_eng == "funasr":
        log.info(
            f"Config loaded: ASR={_asr_eng}/{_funasr_model}, "
            f"Translator={_model_info}"
        )
    elif _asr_eng == "openai-asr":
        _oai_model = (saved or {}).get(
            "openai_asr_model",
            config["asr"].get("openai_asr_model", "whisper-large-v3-turbo"),
        )
        log.info(
            f"Config loaded: ASR={_asr_eng}/{_oai_model}, "
            f"Translator={_model_info}"
        )
    elif _asr_eng == "nemotron":
        _nemo_rt = (saved or {}).get(
            "nemotron_runtime",
            config["asr"].get("nemotron_runtime", "auto"),
        )
        log.info(
            f"Config loaded: ASR={_asr_eng}/{_nemo_rt}, "
            f"Translator={_model_info}"
        )
    elif _asr_eng == "qwen3-asr":
        _qwen3_model = normalize_qwen3_model_size(
            (saved or {}).get(
                "qwen3_model",
                config["asr"].get("qwen3_model", DEFAULT_QWEN3_MODEL),
            )
        )
        _qwen3_rt = (
            (saved or {}).get(
                "qwen3_runtime",
                config["asr"].get("qwen3_runtime", "auto"),
            )
            or "auto"
        ).strip()
        log.info(
            f"Config loaded: ASR={_asr_eng}/{_qwen3_model}/{_qwen3_rt}, "
            f"Translator={_model_info}"
        )
    else:
        log.info(f"Config loaded: ASR={_asr_eng}, Translator={_model_info}")

    # Apply UI language before creating any widgets
    if saved and saved.get("ui_lang"):
        set_lang(saved["ui_lang"])

    os.environ["QT_LOGGING_RULES"] = (
        "qt.text.font.db=false;qt.qpa.fonts.warning=false"
    )
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    # Pin a guaranteed TrueType UI font to avoid DirectWrite failures on the
    # legacy "MS Sans Serif" bitmap font Windows may resolve as the default
    if "Segoe UI" in QFontDatabase.families():
        app.setFont(QFont("Segoe UI", 9))
    _app_icon = create_app_icon()
    app.setWindowIcon(_app_icon)

    # First launch → setup wizard (hub + download) → configure translation API
    default_hub = "ms" if is_china_mainland_locale() else "hf"
    if not SETTINGS_FILE.exists():
        wizard = SetupWizardDialog()
        if wizard.exec() != QDialog.DialogCode.Accepted:
            sys.exit(0)
        saved = _load_saved_settings() or {}
        log.info("Setup wizard completed")

        # Prompt user to configure translation API
        from dialogs import ModelEditDialog

        info = QMessageBox(
            QMessageBox.Icon.Information,
            t("window_setup"),
            t("setup_api_hint"),
        )
        info.exec()

        dlg = ModelEditDialog(None, {
            "name": "hunyuan-mt-chimera-7b",
            "api_base": "http://127.0.0.1:1234/v1",
            "api_key": "",
            "model": "hunyuan-mt-chimera-7b",
        })
        dlg.setWindowTitle(t("setup_api_title"))
        if dlg.exec() == QDialog.DialogCode.Accepted:
            data = dlg.get_data()
            if data.get("api_base") and data.get("model"):
                if not data.get("name"):
                    data["name"] = data["model"]
                saved["models"] = [data]
                saved["active_model"] = 0
                _save_settings(saved)
                log.info(f"Translation API configured: {data['name']}")
        # If user skips, ControlPanel will create default placeholder from config.yaml

    # Non-first launch but models missing → download dialog
    else:
        saved = saved or {}
        current_engine = saved.get("asr_engine", config["asr"].get("asr_engine", "funasr"))
        saved_hub = saved.get("hub", default_hub)
        if current_engine in ("openai-asr", "remote", "remote-whisper"):
            missing = [
                m
                for m in get_missing_models(current_engine, "", saved_hub)
                if m["type"] == "silero-vad"
            ]
        else:
            _qwen3_model = normalize_qwen3_model_size(
                saved.get(
                    "qwen3_model",
                    config["asr"].get("qwen3_model", DEFAULT_QWEN3_MODEL),
                )
            )
            _qwen3_runtime = (
                saved.get(
                    "qwen3_runtime",
                    config["asr"].get("qwen3_runtime", "auto"),
                )
                or "auto"
            ).strip().lower()
            if _qwen3_runtime not in (
                "auto",
                "llama-server",
                "transformers",
                "sherpa-onnx",
            ):
                _qwen3_runtime = "auto"
            missing = get_missing_models(
                current_engine,
                (
                    saved.get("funasr_model", config["asr"].get("funasr_model"))
                    if current_engine == "funasr"
                    else saved.get(
                        "nemotron_runtime",
                        config["asr"].get("nemotron_runtime", "auto"),
                    )
                    if current_engine == "nemotron"
                    else (_qwen3_model, _qwen3_runtime)
                    if current_engine == "qwen3-asr"
                    else saved.get("whisper_model_size", config["asr"]["model_size"])
                ),
                saved_hub,
            )
            if current_engine == "nemotron" and _should_skip_nemotron_download(
                saved.get(
                    "nemotron_runtime",
                    config["asr"].get("nemotron_runtime", "auto"),
                ),
                saved.get(
                    "nemotron_server_url",
                    config["asr"].get(
                        "nemotron_server_url", "http://127.0.0.1:8080/v1"
                    ),
                ),
                saved.get("download_proxy", "system"),
            ):
                missing = [
                    m for m in missing if not m["type"].startswith("nemotron")
                ]
            if current_engine == "qwen3-asr" and _should_skip_qwen3_download(
                _qwen3_runtime,
                saved.get(
                    "qwen3_server_url",
                    config["asr"].get(
                        "qwen3_server_url", "http://127.0.0.1:8081/v1"
                    ),
                ),
                saved.get("download_proxy", "system"),
            ):
                missing = [
                    m for m in missing if not m["type"].startswith("qwen3-asr")
                ]
        if missing:
            log.info(f"Missing models: {[m['name'] for m in missing]}")
            dlg = ModelDownloadDialog(
                missing,
                hub=saved_hub,
                proxy=saved.get("download_proxy", "system"),
            )
            if dlg.exec() != QDialog.DialogCode.Accepted:
                sys.exit(0)

    log_window = LogWindow()
    log_handler = log_window.get_handler()
    logging.getLogger().addHandler(log_handler)

    panel = ControlPanel(config, saved_settings=saved)

    overlay = SubtitleOverlay(config["subtitle"])
    if saved:
        ox = saved.get("overlay_x")
        oy = saved.get("overlay_y")
        ow = saved.get("overlay_w")
        oh = saved.get("overlay_h")
        if ox is not None and oy is not None:
            if SubtitleWindow._is_pos_visible(ox, oy):
                overlay.move(ox, oy)
            else:
                screen = QApplication.primaryScreen()
                geo = screen.availableGeometry()
                overlay.move(geo.right() - overlay.width() - 20, geo.bottom() - overlay.height() - 60)
        if ow and oh:
            overlay.resize(ow, oh)
    overlay.show()

    # Subtitle window
    subwin_cfg = (saved or {}).get("subtitle_mode")
    subwin = SubtitleWindow(subwin_cfg)
    subwin_was_enabled = (subwin_cfg or {}).get("enabled", False)

    live_trans = LiveTranslateApp(config)
    live_trans.set_log_handler(log_handler)
    live_trans.set_overlay(overlay)
    live_trans.set_subtitle_window(subwin)
    live_trans.set_panel(panel)

    def _set_panel_current_settings(updates: dict):
        lock = getattr(panel, "_settings_lock", None)
        if lock is not None:
            with lock:
                panel._current_settings.update(updates)
        else:
            panel._current_settings.update(updates)

    def _sync_subtitle_widget_runtime(sm: dict):
        w = getattr(panel, "_subtitle_widget", None)
        if w is None:
            return
        runtime_keys = {
            k: sm[k] for k in ("enabled", "window_x", "window_y") if k in sm
        }
        if hasattr(w, "sync_runtime_state"):
            w.sync_runtime_state(runtime_keys)
        elif hasattr(w, "_settings"):
            w._settings.update(runtime_keys)

    tray = QSystemTrayIcon()
    tray.setToolTip(t("tray_tooltip"))
    tray.setIcon(_app_icon)

    menu = QMenu()

    # --- Pause / Resume toggle ---
    pause_action = QAction(t("tray_pause"))
    _is_running = [False]  # mutable for closure

    def on_start():
        try:
            live_trans.start()
            overlay.set_running(True)
            _is_running[0] = True
            pause_action.setText(t("tray_pause"))
        except Exception as e:
            overlay.set_running(False)
            _is_running[0] = False
            pause_action.setText(t("tray_resume"))
            log.error(f"Start error: {e}", exc_info=True)

    def on_pause():
        live_trans.pause()
        overlay.set_running(False)
        _is_running[0] = False
        pause_action.setText(t("tray_resume"))

    def on_resume():
        if not live_trans._running:
            on_start()
            return
        live_trans.resume()
        overlay.set_running(True)
        _is_running[0] = True
        pause_action.setText(t("tray_pause"))

    def on_toggle_pause():
        if _is_running[0]:
            on_pause()
        else:
            on_resume()

    pause_action.triggered.connect(on_toggle_pause)
    menu.addAction(pause_action)
    menu.addSeparator()

    # --- Show/hide overlay ---
    overlay_toggle_action = QAction(t("tray_hide_overlay"))

    _hide_notified = [False]

    def on_toggle_overlay():
        if overlay.isVisible():
            overlay.hide()
            overlay_toggle_action.setText(t("tray_show_overlay"))
            if not _hide_notified[0]:
                _hide_notified[0] = True
                tray.showMessage(
                    "LiveTranslate",
                    t("hide_tray_hint"),
                    QSystemTrayIcon.MessageIcon.Information,
                    3000,
                )
        else:
            overlay.show()
            overlay.raise_()
            overlay_toggle_action.setText(t("tray_hide_overlay"))

    overlay_toggle_action.triggered.connect(on_toggle_overlay)
    menu.addAction(overlay_toggle_action)

    # --- Subtitle window toggle ---
    def _save_overlay_pos():
        settings = panel.get_settings()
        pos = overlay.pos()
        size = overlay.size()
        pos_updates = {
            "overlay_x": pos.x(),
            "overlay_y": pos.y(),
            "overlay_w": size.width(),
            "overlay_h": size.height(),
        }
        settings.update(pos_updates)
        _set_panel_current_settings(pos_updates)
        _save_settings(settings)

    overlay.position_changed.connect(_save_overlay_pos)

    subwin_toggle_action = QAction(t("subwin_show"), checkable=True)

    _init_sm = subwin_cfg or {}
    _last_saved_subwin_state = [
        (
            bool(_init_sm.get("enabled", False)),
            _init_sm.get("window_x"),
            _init_sm.get("window_y"),
        )
        if ("window_x" in _init_sm and "window_y" in _init_sm)
        else None
    ]

    def _save_subwin_state(force: bool = False):
        visible = subwin.isVisible()
        pos = subwin.pos()
        live_trans.update_subwin_snapshot(enabled=visible)
        state_tuple = (visible, pos.x(), pos.y())
        if not force and _last_saved_subwin_state[0] == state_tuple:
            return
        _last_saved_subwin_state[0] = state_tuple
        settings = panel.get_settings()
        sm = dict(settings.get("subtitle_mode") or {})
        sm["enabled"] = visible
        sm["window_x"] = pos.x()
        sm["window_y"] = pos.y()
        settings["subtitle_mode"] = sm
        _set_panel_current_settings({"subtitle_mode": dict(sm)})
        _sync_subtitle_widget_runtime(sm)
        _save_settings(settings)

    _subwin_notified = [False]

    def on_toggle_subwin(checked):
        if checked:
            subwin.show()
            subwin.raise_()
            if not _subwin_notified[0]:
                _subwin_notified[0] = True
                tray.showMessage(
                    "LiveTranslate",
                    t("subwin_drag_hint"),
                    QSystemTrayIcon.MessageIcon.Information,
                    3000,
                )
        else:
            subwin.hide()
        overlay.set_subtitle_checked(checked)
        _save_subwin_state()

    subwin_toggle_action.toggled.connect(on_toggle_subwin)
    subwin.position_changed.connect(_save_subwin_state)

    # Sync when subtitle window is manually closed (e.g. Alt+F4)
    def _on_subwin_closed():
        subwin_toggle_action.blockSignals(True)
        subwin_toggle_action.setChecked(False)
        subwin_toggle_action.blockSignals(False)
        overlay.set_subtitle_checked(False)
        _save_subwin_state()

    subwin.window_closed.connect(_on_subwin_closed)

    # Restore subtitle window visibility from saved state
    if subwin_was_enabled:
        subwin_toggle_action.setChecked(True)

    menu.addAction(subwin_toggle_action)

    # Quick toggle for subtitle-window click-through (mirrors the settings checkbox).
    subwin_ct_action = QAction(t("subwin_click_through_tray"), checkable=True)
    _subwin_init = panel.get_settings().get("subtitle_mode") or {}
    subwin_ct_action.setChecked(bool(_subwin_init.get("click_through", False)))

    def on_toggle_subwin_ct(checked):
        subwin.set_click_through(checked)
        settings = panel.get_settings()
        sm = dict(settings.get("subtitle_mode") or {})
        sm["click_through"] = checked
        settings["subtitle_mode"] = sm
        _set_panel_current_settings({"subtitle_mode": dict(sm)})
        _save_settings(settings)
        w = panel._subtitle_widget
        w._click_through_check.blockSignals(True)
        w._click_through_check.setChecked(checked)
        w._click_through_check.blockSignals(False)
        w._settings["click_through"] = checked

    subwin_ct_action.toggled.connect(on_toggle_subwin_ct)
    menu.addAction(subwin_ct_action)

    # Connect overlay subtitle button
    def _on_overlay_subtitle_toggle():
        subwin_toggle_action.setChecked(not subwin_toggle_action.isChecked())

    overlay.subtitle_toggled.connect(_on_overlay_subtitle_toggle)

    # Connect panel subtitle settings changes (merge with saved enabled/window_x/window_y)
    def _on_subtitle_settings_changed(s):
        settings = panel.get_settings()
        existing_sm = settings.get("subtitle_mode") or {}
        merged = dict(existing_sm)
        merged.update(s)
        merged["enabled"] = subwin.isVisible()
        if _last_saved_subwin_state[0] is not None:
            _, saved_x, saved_y = _last_saved_subwin_state[0]
            if saved_x is not None:
                merged["window_x"] = saved_x
            if saved_y is not None:
                merged["window_y"] = saved_y
        else:
            for key in ("window_x", "window_y"):
                if key in existing_sm:
                    merged[key] = existing_sm[key]
        settings["subtitle_mode"] = merged
        _set_panel_current_settings({"subtitle_mode": dict(merged)})
        _sync_subtitle_widget_runtime(merged)
        _save_settings(settings)
        subwin.apply_settings(merged)
        live_trans.update_subwin_snapshot(
            enabled=subwin.isVisible(),
            target_langs=set(subwin.get_target_languages()),
        )
        subwin_ct_action.blockSignals(True)
        subwin_ct_action.setChecked(bool(merged.get("click_through", False)))
        subwin_ct_action.blockSignals(False)

    panel.subtitle_settings_changed.connect(_on_subtitle_settings_changed)

    def _on_reset_positions():
        screen = QApplication.primaryScreen()
        geo = screen.availableGeometry()
        subwin.move(100, 100)
        _save_subwin_state(force=True)
        ow, oh = overlay.width(), overlay.height()
        overlay.move(geo.right() - ow - 50, geo.bottom() - oh - 100)
        _save_overlay_pos()

    panel.reset_positions.connect(_on_reset_positions)

    menu.addSeparator()

    # --- Show log / panel ---
    log_action = QAction(t("tray_show_log"))
    panel_action = QAction(t("tray_show_panel"))

    def on_toggle_log():
        if log_window.isVisible():
            log_window.hide()
        else:
            log_window.show()
            log_window.raise_()

    def on_toggle_panel():
        if panel.isVisible():
            panel.hide()
        else:
            panel.show()
            panel.raise_()

    log_action.triggered.connect(on_toggle_log)
    panel_action.triggered.connect(on_toggle_panel)
    menu.addAction(panel_action)
    menu.addAction(log_action)
    menu.addSeparator()

    # --- Overlay submenu (click-through, topmost, auto-scroll, taskbar) ---
    overlay_menu = QMenu(t("tray_menu_overlay"))

    ct_action = QAction(t("click_through"), checkable=True)
    topmost_action = QAction(t("top_most"), checkable=True)
    topmost_action.setChecked(True)
    autoscroll_action = QAction(t("auto_scroll"), checkable=True)
    autoscroll_action.setChecked(True)
    taskbar_action = QAction(t("taskbar"), checkable=True)

    # Tray → overlay sync
    ct_action.toggled.connect(lambda v: overlay._handle._ct_check.setChecked(v))
    topmost_action.toggled.connect(
        lambda v: overlay._handle._topmost_check.setChecked(v)
    )
    autoscroll_action.toggled.connect(
        lambda v: overlay._handle._auto_scroll.setChecked(v)
    )
    taskbar_action.toggled.connect(
        lambda v: overlay._handle._taskbar_check.setChecked(v)
    )

    # Overlay → tray sync
    overlay._handle.click_through_toggled.connect(lambda v: ct_action.setChecked(v))
    overlay._handle.topmost_toggled.connect(lambda v: topmost_action.setChecked(v))
    overlay._handle.auto_scroll_toggled.connect(
        lambda v: autoscroll_action.setChecked(v)
    )
    overlay._handle.taskbar_toggled.connect(lambda v: taskbar_action.setChecked(v))

    overlay_menu.addAction(ct_action)
    overlay_menu.addAction(topmost_action)
    overlay_menu.addAction(autoscroll_action)
    overlay_menu.addAction(taskbar_action)
    menu.addMenu(overlay_menu)

    # --- Model submenu ---
    model_menu = QMenu(t("tray_menu_model"))
    model_action_group = QActionGroup(model_menu)
    model_action_group.setExclusive(True)

    def _rebuild_model_menu():
        for a in model_action_group.actions():
            model_action_group.removeAction(a)
        model_menu.clear()
        settings = panel.get_settings()
        models = settings.get("models", [])
        active = settings.get("active_model", 0)
        for i, m in enumerate(models):
            name = m.get("name", m.get("model", "?"))
            action = QAction(name, checkable=True)
            if i == active:
                action.setChecked(True)
            model_action_group.addAction(action)
            action.triggered.connect(lambda checked, idx=i: _on_tray_model_switch(idx))
            model_menu.addAction(action)

    def _on_tray_model_switch(index):
        models = panel.get_settings().get("models", [])
        if 0 <= index < len(models):
            settings = panel.get_settings()
            settings["active_model"] = index
            _set_panel_current_settings({"active_model": index})
            _save_settings(settings)
            panel._refresh_model_list()
            live_trans._on_model_changed(models[index])
            overlay.set_models(models, index)

    def on_overlay_model_switch(index):
        models = panel.get_settings().get("models", [])
        if 0 <= index < len(models):
            settings = panel.get_settings()
            settings["active_model"] = index
            _set_panel_current_settings({"active_model": index})
            _save_settings(settings)
            panel._refresh_model_list()
            live_trans._on_model_changed(models[index])
        _rebuild_model_menu()

    model_menu.aboutToShow.connect(_rebuild_model_menu)
    menu.addMenu(model_menu)

    # --- Target language submenu ---
    lang_menu = QMenu(t("tray_menu_target_lang"))
    lang_action_group = QActionGroup(lang_menu)
    lang_action_group.setExclusive(True)
    _lang_actions = {}
    lang_more_menu = QMenu(t("tray_more_langs"))

    for code, native in TARGET_LANGUAGES:
        if code == "auto":
            continue
        action = QAction(f"{code} - {native}", checkable=True)
        lang_action_group.addAction(action)
        action.triggered.connect(lambda checked, lc=code: _on_tray_lang_switch(lc))
        if code in COMMON_TARGET_LANG_CODES:
            lang_menu.addAction(action)
        else:
            lang_more_menu.addAction(action)
        _lang_actions[code] = action

    lang_menu.addMenu(lang_more_menu)

    def _find_tray_target_action(lang_code: str):
        if not lang_code:
            return None
        if lang_code in _lang_actions:
            return _lang_actions[lang_code]
        norm = normalize_lang_code(lang_code)
        for code, act in _lang_actions.items():
            if normalize_lang_code(code) == norm:
                return act
        return None

    current_target = panel.get_settings().get(
        "target_language", config["translation"].get("target_language", "zh")
    )
    _init_target_act = _find_tray_target_action(current_target)
    if _init_target_act is not None:
        _init_target_act.setChecked(True)

    def _on_tray_lang_switch(lang_code):
        overlay.set_target_language(lang_code)
        live_trans._on_target_language_changed(lang_code)

    # Overlay → tray lang sync
    def _on_overlay_lang_changed(lang_code):
        act = _find_tray_target_action(lang_code)
        if act is not None:
            act.setChecked(True)

    overlay.target_language_changed.connect(_on_overlay_lang_changed)

    menu.addMenu(lang_menu)

    # --- ASR language hint submenu ---
    asr_lang_menu = QMenu(t("tray_menu_asr_lang"))
    asr_lang_action_group = QActionGroup(asr_lang_menu)
    asr_lang_action_group.setExclusive(True)
    _asr_lang_actions = {}
    asr_more_menu = QMenu(t("tray_more_langs"))

    for code, native in LANGUAGES:
        label = t("asr_lang_auto") if code == "auto" else native
        action = QAction(f"{code} - {label}", checkable=True)
        asr_lang_action_group.addAction(action)
        action.triggered.connect(lambda checked, c=code: _on_tray_asr_lang(c))
        if code in COMMON_LANG_CODES:
            asr_lang_menu.addAction(action)
        else:
            asr_more_menu.addAction(action)
        _asr_lang_actions[code] = action

    asr_lang_menu.addMenu(asr_more_menu)

    current_asr_lang = panel.get_settings().get("asr_language", "auto")
    if current_asr_lang in _asr_lang_actions:
        _asr_lang_actions[current_asr_lang].setChecked(True)

    def _on_tray_asr_lang(code):
        live_trans._set_asr_language(code)
        settings = panel.get_settings()
        settings["asr_language"] = code
        _set_panel_current_settings({"asr_language": code})
        _save_settings(settings)
        if code in _asr_lang_actions:
            _asr_lang_actions[code].setChecked(True)
        # Sync control panel combo
        idx = panel._asr_lang.findData(code)
        if idx >= 0:
            panel._asr_lang.blockSignals(True)
            panel._asr_lang.setCurrentIndex(idx)
            panel._asr_lang.blockSignals(False)

    menu.addMenu(asr_lang_menu)
    menu.addSeparator()

    # --- Export submenu ---
    export_menu = QMenu(t("export_menu"))
    export_orig_action = QAction(t("export_original"))
    export_trans_action = QAction(t("export_translation"))
    export_all_action = QAction(t("export_all"))
    export_orig_action.triggered.connect(lambda: overlay.export_messages("original", parent=panel))
    export_trans_action.triggered.connect(lambda: overlay.export_messages("translation", parent=panel))
    export_all_action.triggered.connect(lambda: overlay.export_messages("both", parent=panel))
    export_menu.addAction(export_orig_action)
    export_menu.addAction(export_trans_action)
    export_menu.addAction(export_all_action)
    menu.addMenu(export_menu)
    menu.addSeparator()

    # --- Quit (one-shot idempotent + safe log handler detach) ---
    quit_action = QAction(t("quit"))
    _quitting = [False]
    _sigint_requested = [False]

    def _cleanup_on_quit():
        if _quitting[0]:
            return
        _quitting[0] = True
        try:
            live_trans.stop()
        finally:
            try:
                from dialogs import shutdown_connection_test_threads

                shutdown_connection_test_threads(timeout_ms=500)
            except Exception:
                pass
            try:
                logging.getLogger().removeHandler(log_handler)
            except Exception:
                pass
            try:
                log_handler.close()
            except Exception:
                pass

    def on_quit():
        if _quitting[0]:
            return
        _cleanup_on_quit()
        app.quit()

    app.aboutToQuit.connect(_cleanup_on_quit)
    quit_action.triggered.connect(on_quit)
    menu.addAction(quit_action)

    # --- Connect overlay signals ---
    overlay.settings_requested.connect(on_toggle_panel)
    overlay.target_language_changed.connect(live_trans._on_target_language_changed)

    def _on_overlay_source_lang(code):
        """Overlay source language combo → sync to panel + ASR engine + tray."""
        _on_tray_asr_lang(code)
        overlay.set_source_language(code)

    def _on_panel_asr_lang_changed(_index):
        """Panel ASR language combo → sync to overlay."""
        code = panel._asr_lang.currentData() or "auto"
        overlay.set_source_language(code)
        if code in _asr_lang_actions:
            _asr_lang_actions[code].setChecked(True)

    overlay.source_language_changed.connect(_on_overlay_source_lang)
    panel._asr_lang.currentIndexChanged.connect(_on_panel_asr_lang_changed)
    overlay.model_switch_requested.connect(on_overlay_model_switch)
    overlay.start_requested.connect(on_resume)
    overlay.stop_requested.connect(on_pause)
    overlay.hide_requested.connect(on_toggle_overlay)
    overlay.quit_requested.connect(on_quit)

    tray.setContextMenu(menu)
    tray.show()

    # Main-thread slot for memory warnings emitted from background threads
    def _on_memory_warning(title: str, msg: str):
        tray.showMessage(
            title,
            msg,
            QSystemTrayIcon.MessageIcon.Warning,
            10000,
        )

    live_trans._memory_warning_signal.connect(_on_memory_warning)

    # Start pipeline strictly AFTER _deferred_init finishes applying settings & models
    def _deferred_init():
        if _quitting[0]:
            return
        panel._apply_settings()
        if _quitting[0]:
            return
        cur_settings = panel.get_settings()
        models = cur_settings.get("models", [])
        active_idx = cur_settings.get("active_model", 0)
        overlay.set_models(models, active_idx)
        target = cur_settings.get(
            "target_language", config["translation"].get("target_language", "zh")
        )
        overlay.set_target_language(target)
        target_act = _find_tray_target_action(target)
        if target_act is not None:
            target_act.setChecked(True)
        asr_lang = cur_settings.get("asr_language", "auto")
        overlay.set_source_language(asr_lang)
        if asr_lang in _asr_lang_actions:
            _asr_lang_actions[asr_lang].setChecked(True)
        style = cur_settings.get("style")
        if style:
            overlay.apply_style(style)
        active_model = panel.get_active_model()
        if active_model:
            live_trans._on_model_changed(active_model)
        if not _quitting[0]:
            on_start()

    QTimer.singleShot(100, _deferred_init)

    # Async-signal-safe SIGINT: only set a flag in the signal frame and let
    # the Qt main-thread timer invoke on_quit() outside any lock/signal context.
    def _handle_sigint(_signum, _frame):
        _sigint_requested[0] = True

    signal.signal(signal.SIGINT, _handle_sigint)
    timer = QTimer()

    def _poll_sigint():
        if _sigint_requested[0]:
            _sigint_requested[0] = False
            on_quit()

    timer.timeout.connect(_poll_sigint)
    timer.start(200)

    sys.exit(app.exec())


if __name__ == "__main__":
    import multiprocessing as _multiprocessing

    _multiprocessing.freeze_support()
    main()
