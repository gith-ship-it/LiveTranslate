import json
import logging
import re
import sys
import threading
from pathlib import Path

from PyQt6.QtCore import QObject, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QMessageBox,
    QScrollArea,
    QSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import model_manager
from model_manager import download_asr, download_nemotron, download_silero
from translator import OPENAI_LLM_PRESETS, test_openai_chat_connection
import i18n
from i18n import t, is_china_mainland_locale

log = logging.getLogger("LiveTranslate.Dialogs")


def _is_traditional_chinese_locale() -> bool:
    """Return True when active locale is Traditional Chinese (zh_TW/zh_HK/zh_MO)."""
    if is_china_mainland_locale():
        return False
    try:
        loc = i18n._get_system_locale_name()
        if loc:
            return i18n._is_chinese_locale(loc)
    except Exception:
        pass
    return False


def available_screen_height(widget: QWidget) -> int:
    """Usable vertical space on the widget's screen, minus a margin for
    the title bar and taskbar. Keeps windows fully on-screen at high DPI
    scaling (issue #39: 150% on FHD leaves only ~688 logical px)."""
    screen = widget.screen() or QApplication.primaryScreen()
    if screen is None:
        return 600
    return screen.availableGeometry().height() - 60


class _ContentSizedScrollArea(QScrollArea):
    """QScrollArea whose sizeHint tracks the content, bypassing the
    built-in 36x24 font-height cap, so windows open at their natural
    size on large screens and only scroll when the screen is small."""

    def sizeHint(self) -> QSize:
        content = self.widget()
        if content is None:
            return super().sizeHint()
        frame = 2 * self.frameWidth()
        hint = content.sizeHint() + QSize(frame, frame)
        hint.setWidth(hint.width() + self.verticalScrollBar().sizeHint().width())
        return hint


def make_scroll_area(content: QWidget) -> QScrollArea:
    """Wrap content in a borderless vertical scroll area whose sizeHint
    tracks the content, so windows keep their natural size on large
    screens but become scrollable instead of overflowing on small ones."""
    area = _ContentSizedScrollArea()
    area.setWidget(content)
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return area


_ACTIVE_TEST_THREADS_LOCK = threading.Lock()
_ACTIVE_TEST_THREADS: set["ConnectionTestThread"] = set()


class ConnectionTestThread(QObject):
    """Daemon-thread connection probe with Qt signal marshaling.

    Using a daemon Python thread instead of a raw QThread avoids Qt's fatal
    "QThread: Destroyed while thread is still running" abort if the user quits
    while an unreachable host is still timing out.
    """

    result_ready = pyqtSignal(int, bool, str, list)
    finished = pyqtSignal()

    def __init__(
        self,
        request_id: int,
        probe_fn,
        api_base: str,
        api_key: str = "",
        model: str = "",
        proxy: str = "none",
        timeout: float = 8.0,
    ):
        super().__init__()
        self._request_id = request_id
        self._probe_fn = probe_fn
        self._api_base = api_base
        self._api_key = api_key
        self._model = model
        self._proxy = proxy
        self._timeout = timeout
        self._interrupted = threading.Event()
        self._worker: threading.Thread | None = None

    def requestInterruption(self):
        self._interrupted.set()

    def isInterruptionRequested(self) -> bool:
        return self._interrupted.is_set()

    def isRunning(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def wait(self, msecs: int = 0) -> bool:
        worker = self._worker
        if worker is None:
            return True
        timeout = None if msecs <= 0 else msecs / 1000.0
        worker.join(timeout=timeout)
        return not worker.is_alive()

    def start(self):
        self._worker = threading.Thread(
            target=self._run,
            name=f"ConnectionTest-{self._request_id}",
            daemon=True,
        )
        self._worker.start()

    def _run(self):
        try:
            ok, msg, models = self._probe_fn(
                self._api_base,
                api_key=self._api_key,
                model=self._model,
                proxy=self._proxy,
                timeout=self._timeout,
            )
            models_list = list(models) if models else []
        except Exception as exc:
            ok, msg, models_list = False, str(exc), []
        try:
            if not self._interrupted.is_set():
                self.result_ready.emit(
                    self._request_id, bool(ok), str(msg or ""), models_list
                )
        except RuntimeError:
            pass
        finally:
            try:
                self.finished.emit()
            except RuntimeError:
                pass
            with _ACTIVE_TEST_THREADS_LOCK:
                _ACTIVE_TEST_THREADS.discard(self)


def start_connection_test_thread(
    request_id: int,
    probe_fn,
    api_base: str,
    api_key: str = "",
    model: str = "",
    proxy: str = "none",
    timeout: float = 8.0,
    on_result=None,
) -> ConnectionTestThread:
    """Create, retain until finished, and start a ConnectionTestThread."""
    thread = ConnectionTestThread(
        request_id=request_id,
        probe_fn=probe_fn,
        api_base=api_base,
        api_key=api_key,
        model=model,
        proxy=proxy,
        timeout=timeout,
    )
    if on_result is not None:
        thread.result_ready.connect(on_result, Qt.ConnectionType.QueuedConnection)
    with _ACTIVE_TEST_THREADS_LOCK:
        _ACTIVE_TEST_THREADS.add(thread)
    thread.finished.connect(thread.deleteLater, Qt.ConnectionType.QueuedConnection)
    thread.start()
    return thread


def shutdown_connection_test_threads(timeout_ms: int = 500) -> None:
    """Interrupt all active connection test threads and wait briefly on app exit."""
    with _ACTIVE_TEST_THREADS_LOCK:
        active = list(_ACTIVE_TEST_THREADS)
    for t_obj in active:
        try:
            t_obj.requestInterruption()
        except Exception:
            pass
    for t_obj in active:
        try:
            if t_obj.isRunning():
                t_obj.wait(timeout_ms)
        except Exception:
            pass


def format_connection_status(ok: bool, message: str, models: list[str]) -> str:
    """Format a concise inline status string for connection tests."""
    if ok:
        if models:
            preview = ", ".join(models[:5])
            suffix = f" (+{len(models) - 5})" if len(models) > 5 else ""
            return f"{t('connection_ok')} ({len(models)}): {preview}{suffix}"
        ok_label = t("connection_ok")
        cleaned = (message or "").strip()
        if cleaned:
            if cleaned.lower().startswith(ok_label.strip().lower()):
                return cleaned
            return f"{ok_label}: {cleaned}"
        return ok_label
    fail_label = t("connection_failed")
    cleaned = (message or "").strip()
    return f"{fail_label}: {cleaned}" if cleaned else fail_label

SETTINGS_FILE = None  # set by control_panel on import
_save_settings = None  # set by control_panel on import


class _LogCapture(logging.Handler):
    """Captures log output and emits via callback."""

    def __init__(self, callback):
        super().__init__()
        self._callback = callback
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record):
        try:
            self._callback(self.format(record))
        except Exception:
            pass


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class _StderrCapture:
    """Captures stderr (tqdm) and forwards cleaned lines via callback."""

    def __init__(self, callback, original):
        self._cb = callback
        self._orig = original
        self._active = True

    def close(self):
        self._active = False
        self._cb = None

    def write(self, text):
        if self._orig:
            try:
                self._orig.write(text)
            except Exception:
                pass
        if not text:
            return 0
        if not self._active or self._cb is None:
            return len(text)
        cleaned = _ANSI_RE.sub("", text)
        for line in cleaned.splitlines():
            line = line.strip()
            if line:
                cb = self._cb
                if cb is None or not self._active:
                    break
                try:
                    cb(line)
                except RuntimeError:
                    # Target Qt widget was already destroyed
                    self._active = False
                    self._cb = None
                    break
                except Exception:
                    pass
        return len(text)

    def flush(self):
        if self._orig:
            try:
                self._orig.flush()
            except Exception:
                pass

    def isatty(self):
        return False

    def __getattr__(self, name):
        if self._orig is not None:
            return getattr(self._orig, name)
        raise AttributeError(name)


class _ModelLoadDialog(QDialog):
    """Modal dialog shown during model download/loading with live log."""

    _log_signal = pyqtSignal(str)

    def __init__(self, message, parent=None):
        super().__init__(parent)
        self.setWindowTitle("LiveTranslate")
        self.setMinimumWidth(500)
        self.setMinimumHeight(300)
        self.setModal(True)
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.MSWindowsFixedSizeDialogHint
        )

        self._loading = True
        self._handler_removed = False

        layout = QVBoxLayout(self)
        self._label = QLabel(message)
        self._label.setWordWrap(True)
        layout.addWidget(self._label)

        self._log_view = QTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.document().setMaximumBlockCount(1000)
        self._log_view.setFont(QFont("Consolas", 8))
        self._log_view.setStyleSheet(
            "background: #1e1e2e; color: #cdd6f4; border: 1px solid #444;"
        )
        layout.addWidget(self._log_view)

        self._log_signal.connect(self._append_log)
        self._log_handler = _LogCapture(self._log_signal.emit)
        self._log_handler.setLevel(logging.INFO)
        logging.getLogger().addHandler(self._log_handler)

    def _append_log(self, text):
        self._log_view.append(text)
        self._log_view.verticalScrollBar().setValue(
            self._log_view.verticalScrollBar().maximum()
        )

    def keyPressEvent(self, event):
        if self._loading and event.key() == Qt.Key.Key_Escape:
            event.ignore()
            return
        super().keyPressEvent(event)

    def reject(self):
        if self._loading:
            return
        super().reject()

    def closeEvent(self, event):
        if self._loading:
            event.ignore()
            return
        self._cleanup()
        super().closeEvent(event)

    def accept(self):
        self._loading = False
        super().accept()

    def _cleanup(self):
        if not self._handler_removed:
            self._handler_removed = True
            logging.getLogger().removeHandler(self._log_handler)

    def done(self, result):
        self._loading = False
        try:
            self._cleanup()
        finally:
            super().done(result)


class SetupWizardDialog(QDialog):
    """First-launch wizard: choose hub, download models."""

    _log_signal = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(t("window_setup"))
        self.setMinimumWidth(520)
        self.setMinimumHeight(400)
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.MSWindowsFixedSizeDialogHint
        )

        layout = QVBoxLayout(self)

        hub_group = QGroupBox(t("group_download_source"))
        hub_layout = QVBoxLayout(hub_group)
        self._hub_combo = QComboBox()
        self._hub_combo.addItems(
            [
                t("hub_modelscope_full"),
                t("hub_huggingface_full"),
            ]
        )
        # Default source by locale: Mainland/SG Simplified Chinese -> ModelScope,
        # Taiwan/HK/MO Traditional Chinese and all other locales -> HuggingFace
        _is_mainland = is_china_mainland_locale()
        self._hub_combo.setCurrentIndex(0 if _is_mainland else 1)
        log.info(
            f"Default hub by locale (mainland_cn={_is_mainland}): "
            f"{'ms (ModelScope)' if _is_mainland else 'hf (HuggingFace)'}"
        )
        hub_layout.addWidget(self._hub_combo)
        layout.addWidget(hub_group)

        proxy_group = QGroupBox(t("group_download_proxy"))
        proxy_form = QFormLayout(proxy_group)
        self._proxy_mode = QComboBox()
        self._proxy_mode.addItems(
            [t("proxy_none"), t("proxy_system"), t("proxy_custom")]
        )
        # Default to following the system proxy for model downloads
        self._proxy_mode.setCurrentIndex(1)
        self._proxy_mode.currentIndexChanged.connect(self._on_proxy_mode_changed)
        self._proxy_url = QLineEdit()
        self._proxy_url.setPlaceholderText("http://127.0.0.1:7890")
        self._proxy_url.setEnabled(False)
        self._proxy_url.textEdited.connect(self._reset_countdown)
        proxy_form.addRow(t("label_proxy"), self._proxy_mode)
        proxy_form.addRow(t("label_proxy_url"), self._proxy_url)
        layout.addWidget(proxy_group)

        self._download_btn = QPushButton(t("btn_start_download"))
        self._download_btn.clicked.connect(self._start_download)
        layout.addWidget(self._download_btn)

        self._log_view = QTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setFont(QFont("Consolas", 8))
        self._log_view.setStyleSheet(
            "background: #1e1e2e; color: #cdd6f4; border: 1px solid #444;"
        )
        self._log_view.hide()
        layout.addWidget(self._log_view)

        self._error = None
        self._download_thread = None
        self._orig_stderr = None
        self._stderr_capture = None
        self._log_handler_attached = False
        self._poll_timer = None
        self._completing = False
        self._accept_timer = QTimer(self)
        self._accept_timer.setSingleShot(True)
        self._accept_timer.setInterval(500)
        self._accept_timer.timeout.connect(self.accept)

        self._log_signal.connect(self._append_log)
        self._log_handler = _LogCapture(self._log_signal.emit)

        # Auto-start countdown
        self._countdown = 15
        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(1000)
        self._auto_timer.timeout.connect(self._tick_countdown)
        self._auto_timer.start()
        self._update_btn_countdown()

        self._hub_combo.currentIndexChanged.connect(self._reset_countdown)

    def _is_downloading(self) -> bool:
        return bool(
            self._completing
            or (self._download_thread is not None and self._download_thread.is_alive())
        )

    def _restore_capture(self):
        if self._poll_timer is not None:
            self._poll_timer.stop()
        if self._stderr_capture is not None:
            self._stderr_capture.close()
            if sys.stderr is self._stderr_capture and self._orig_stderr is not None:
                sys.stderr = self._orig_stderr
            self._stderr_capture = None
            self._orig_stderr = None
        if self._log_handler_attached:
            logging.getLogger().removeHandler(self._log_handler)
            self._log_handler_attached = False

    def keyPressEvent(self, event):
        if self._is_downloading() and event.key() == Qt.Key.Key_Escape:
            event.ignore()
            return
        super().keyPressEvent(event)

    def reject(self):
        if self._is_downloading():
            return
        super().reject()

    def closeEvent(self, event):
        if self._is_downloading():
            event.ignore()
            return
        try:
            self._auto_timer.stop()
            self._accept_timer.stop()
            self._restore_capture()
        finally:
            super().closeEvent(event)

    def done(self, result):
        self._completing = False
        try:
            self._auto_timer.stop()
            self._accept_timer.stop()
            self._restore_capture()
        finally:
            super().done(result)

    def _update_btn_countdown(self):
        self._download_btn.setText(
            f"{t('btn_start_download')} ({self._countdown}s)"
        )

    def _reset_countdown(self):
        self._countdown = 15
        self._auto_timer.start()
        self._update_btn_countdown()

    def _on_proxy_mode_changed(self, index):
        self._proxy_url.setEnabled(index == 2)
        self._reset_countdown()

    def _download_proxy(self) -> str:
        index = self._proxy_mode.currentIndex()
        if index == 1:
            return "system"
        if index == 2:
            return self._proxy_url.text().strip() or "system"
        return "none"

    def _tick_countdown(self):
        self._countdown -= 1
        if self._countdown <= 0:
            self._auto_timer.stop()
            self._start_download()
        else:
            self._update_btn_countdown()

    def _append_log(self, text):
        self._log_view.append(text)
        self._log_view.verticalScrollBar().setValue(
            self._log_view.verticalScrollBar().maximum()
        )

    def _start_download(self):
        self._auto_timer.stop()
        self._download_btn.setText(t("btn_start_download"))
        self._download_btn.setEnabled(False)
        self._hub_combo.setEnabled(False)
        self._proxy_mode.setEnabled(False)
        self._proxy_url.setEnabled(False)
        self._log_view.show()

        hub = "ms" if self._hub_combo.currentIndex() == 0 else "hf"
        self._proxy = self._download_proxy()

        self._restore_capture()
        logging.getLogger().addHandler(self._log_handler)
        self._log_handler_attached = True
        self._orig_stderr = sys.stderr
        self._stderr_capture = _StderrCapture(self._log_signal.emit, self._orig_stderr)
        sys.stderr = self._stderr_capture

        self._error = None
        try:
            self._download_thread = threading.Thread(
                target=self._download_worker, args=(hub, self._proxy), daemon=True
            )
            self._download_thread.start()
        except Exception:
            self._restore_capture()
            raise

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(200)
        self._poll_timer.timeout.connect(self._check_done)
        self._poll_timer.start()

    def _download_worker(self, hub, proxy):
        try:
            download_silero(proxy=proxy)
            download_asr("funasr", model_size="sensevoice-small", hub=hub, proxy=proxy)
        except Exception as e:
            self._error = str(e)
            log.error(f"Download failed: {e}", exc_info=True)

    def _check_done(self):
        if self._download_thread is not None and self._download_thread.is_alive():
            return
        self._restore_capture()

        if self._error:
            self._append_log(f"\n{t('download_failed').format(error=self._error)}")
            self._download_btn.setEnabled(True)
            self._download_btn.setText(t("btn_retry"))
            self._hub_combo.setEnabled(True)
            self._proxy_mode.setEnabled(True)
            self._proxy_url.setEnabled(self._proxy_mode.currentIndex() == 2)
            return

        self._append_log(f"\n{t('download_complete')}")
        hub = "ms" if self._hub_combo.currentIndex() == 0 else "hf"
        from control_panel import _save_settings

        settings = {
            "hub": hub,
            "download_proxy": self._proxy,
            "asr_engine": "funasr",
            "funasr_model": "sensevoice-small",
            "vad_mode": "silero",
            "vad_threshold": 0.3,
            "energy_threshold": 0.02,
            "min_speech_duration": 1.0,
            "max_speech_duration": 8.0,
            "silence_mode": "auto",
            "silence_duration": 0.8,
            "asr_language": "auto",
            "target_language": "zh-TW" if _is_traditional_chinese_locale() else "zh",
        }
        _save_settings(settings)
        self._completing = True
        self._accept_timer.start()


class ModelDownloadDialog(QDialog):
    """Download missing models (non-first-launch) with live log."""

    _log_signal = pyqtSignal(str)

    def __init__(self, missing_models, hub="ms", proxy="system", parent=None):
        super().__init__(parent)
        self.setWindowTitle(t("window_download"))
        self.setMinimumWidth(520)
        self.setMinimumHeight(300)
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.MSWindowsFixedSizeDialogHint
        )

        layout = QVBoxLayout(self)

        names = ", ".join(m["name"] for m in missing_models)
        info = QLabel(t("downloading_models").format(names=names))
        info.setWordWrap(True)
        layout.addWidget(info)

        self._log_view = QTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setFont(QFont("Consolas", 8))
        self._log_view.setStyleSheet(
            "background: #1e1e2e; color: #cdd6f4; border: 1px solid #444;"
        )
        layout.addWidget(self._log_view)

        self._close_btn = QPushButton(t("btn_close"))
        self._close_btn.clicked.connect(self.reject)
        self._close_btn.hide()
        layout.addWidget(self._close_btn)

        self._missing = missing_models
        self._hub = hub
        self._proxy = proxy
        self._error = None
        self._busy = True
        self._download_thread = None
        self._orig_stderr = None
        self._stderr_capture = None
        self._log_handler_attached = False
        self._poll_timer = None

        self._log_signal.connect(self._append_log)
        self._log_handler = _LogCapture(self._log_signal.emit)

        self._start_timer = QTimer(self)
        self._start_timer.setSingleShot(True)
        self._start_timer.setInterval(100)
        self._start_timer.timeout.connect(self._start_download)
        self._start_timer.start()

        self._accept_timer = QTimer(self)
        self._accept_timer.setSingleShot(True)
        self._accept_timer.setInterval(500)
        self._accept_timer.timeout.connect(self.accept)

    def _is_downloading(self) -> bool:
        return bool(
            self._busy
            or (self._download_thread is not None and self._download_thread.is_alive())
        )

    def _restore_capture(self):
        if self._poll_timer is not None:
            self._poll_timer.stop()
        if self._stderr_capture is not None:
            self._stderr_capture.close()
            if sys.stderr is self._stderr_capture and self._orig_stderr is not None:
                sys.stderr = self._orig_stderr
            self._stderr_capture = None
            self._orig_stderr = None
        if self._log_handler_attached:
            logging.getLogger().removeHandler(self._log_handler)
            self._log_handler_attached = False

    def keyPressEvent(self, event):
        if self._is_downloading() and event.key() == Qt.Key.Key_Escape:
            event.ignore()
            return
        super().keyPressEvent(event)

    def reject(self):
        if self._is_downloading():
            return
        super().reject()

    def closeEvent(self, event):
        if self._is_downloading():
            event.ignore()
            return
        try:
            self._start_timer.stop()
            self._accept_timer.stop()
            self._restore_capture()
        finally:
            super().closeEvent(event)

    def accept(self):
        self._busy = False
        super().accept()

    def done(self, result):
        self._busy = False
        try:
            self._start_timer.stop()
            self._accept_timer.stop()
            self._restore_capture()
        finally:
            super().done(result)

    def _append_log(self, text):
        self._log_view.append(text)
        self._log_view.verticalScrollBar().setValue(
            self._log_view.verticalScrollBar().maximum()
        )

    def _start_download(self):
        self._restore_capture()
        logging.getLogger().addHandler(self._log_handler)
        self._log_handler_attached = True
        self._orig_stderr = sys.stderr
        self._stderr_capture = _StderrCapture(self._log_signal.emit, self._orig_stderr)
        sys.stderr = self._stderr_capture

        try:
            self._download_thread = threading.Thread(
                target=self._download_worker, daemon=True
            )
            self._download_thread.start()
        except Exception:
            self._busy = False
            self._restore_capture()
            raise

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(200)
        self._poll_timer.timeout.connect(self._check_done)
        self._poll_timer.start()

    def _make_download_progress_cb(self):
        state = {"last_msg": None, "last_bucket": -1}

        def _cb(message: str, fraction: float | None = None):
            if not message:
                return
            if fraction is not None:
                pct = max(0, min(100, int(round(fraction * 100))))
                bucket = pct // 10
                if message == state["last_msg"] and bucket == state["last_bucket"]:
                    return
                state["last_msg"] = message
                state["last_bucket"] = bucket
                line = f"{message} ({pct}%)"
            else:
                if message == state["last_msg"]:
                    return
                state["last_msg"] = message
                state["last_bucket"] = -1
                line = message
            try:
                self._log_signal.emit(line)
            except (RuntimeError, AttributeError):
                pass

        return _cb

    def _download_worker(self):
        progress_cb = self._make_download_progress_cb()
        try:
            for m in self._missing:
                if m["type"] == "silero-vad":
                    download_silero(proxy=self._proxy)
                elif m["type"] in (
                    "sensevoice",
                    "funasr-nano",
                    "funasr-mlt-nano",
                    "anime-whisper",
                ):
                    download_asr(m["type"], hub=self._hub, proxy=self._proxy)
                elif m["type"].startswith("funasr:"):
                    model_key = m["type"].split(":", 1)[1]
                    download_asr(
                        "funasr",
                        model_size=model_key,
                        hub=self._hub,
                        proxy=self._proxy,
                    )
                elif m["type"].startswith("whisper-"):
                    size = m["type"].replace("whisper-", "")
                    download_asr(
                        "whisper", model_size=size, hub=self._hub, proxy=self._proxy
                    )
                elif m["type"] == "nemotron":
                    variant = m.get("variant", "gguf")
                    download_nemotron(
                        variant=variant,
                        hub=self._hub,
                        proxy=self._proxy,
                        progress_cb=progress_cb,
                    )
                elif m["type"] == "nemotron-gguf":
                    download_nemotron(
                        variant="gguf",
                        hub=self._hub,
                        proxy=self._proxy,
                        progress_cb=progress_cb,
                    )
                elif m["type"] in ("nemotron-hf", "nemotron-transformers"):
                    download_nemotron(
                        variant="transformers",
                        hub=self._hub,
                        proxy=self._proxy,
                        progress_cb=progress_cb,
                    )
                elif m["type"] == "qwen3-gguf":
                    model_size = model_manager.normalize_qwen3_model_size(
                        m.get("model_size")
                    )
                    model_manager.download_qwen3(
                        model_size=model_size,
                        variant="gguf",
                        hub=self._hub,
                        proxy=self._proxy,
                        progress_cb=progress_cb,
                    )
                elif m["type"] in ("qwen3-hf", "qwen3-transformers"):
                    model_size = model_manager.normalize_qwen3_model_size(
                        m.get("model_size")
                    )
                    model_manager.download_qwen3(
                        model_size=model_size,
                        variant="transformers",
                        hub=self._hub,
                        proxy=self._proxy,
                        progress_cb=progress_cb,
                    )
                elif m["type"] == "qwen3-asr" or m["type"].startswith("qwen3-asr-"):
                    raw_type = m["type"]
                    default_size = "1.7b" if "1.7b" in raw_type.lower() else "0.6b"
                    model_size = model_manager.normalize_qwen3_model_size(
                        m.get("model_size") or default_size
                    )
                    if m.get("variant"):
                        variant = m["variant"]
                    elif raw_type.lower().endswith(("-hf", "-transformers")):
                        variant = "transformers"
                    else:
                        variant = "gguf"
                    model_manager.download_qwen3(
                        model_size=model_size,
                        variant=variant,
                        hub=self._hub,
                        proxy=self._proxy,
                        progress_cb=progress_cb,
                    )
        except Exception as e:
            self._error = str(e)
            log.error(f"Download failed: {e}", exc_info=True)

    def _check_done(self):
        if self._download_thread is not None and self._download_thread.is_alive():
            return
        self._restore_capture()

        if self._error:
            self._busy = False
            self._append_log(f"\n{t('download_failed').format(error=self._error)}")
            self._close_btn.show()
            return

        self._append_log(f"\n{t('download_complete')}")
        self._accept_timer.start()


class ModelEditDialog(QDialog):
    """Dialog for adding/editing a model configuration."""

    def __init__(self, parent=None, model_data=None):
        super().__init__(parent)
        self.setWindowTitle(
            t("dialog_edit_model") if model_data else t("dialog_add_model")
        )
        self.setMinimumWidth(500)

        self._test_thread: ConnectionTestThread | None = None
        self._test_request_id = 0
        self._closing = False
        self._last_preset_name = ""

        root = QVBoxLayout(self)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)

        # --- Basic section ---
        basic_group = QGroupBox()
        basic_group.setFlat(True)
        layout = QFormLayout(basic_group)

        self._preset_combo = QComboBox()
        self._preset_combo.setToolTip(t("llm_preset_apply_hint"))
        for preset in OPENAI_LLM_PRESETS:
            self._preset_combo.addItem(preset["label"], preset["id"])
        custom_preset_idx = self._preset_combo.findData("custom")
        if custom_preset_idx >= 0:
            self._preset_combo.setCurrentIndex(custom_preset_idx)

        self._name = QLineEdit()
        self._api_base = QLineEdit()
        self._api_key = QLineEdit()
        self._api_key.setEchoMode(QLineEdit.EchoMode.Password)

        self._model = QComboBox()
        self._model.setEditable(True)
        self._model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._model.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._test_btn = QPushButton(t("btn_fetch_models"))
        self._test_btn.clicked.connect(self._test_and_fetch_models)
        model_row = QHBoxLayout()
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.addWidget(self._model, 1)
        model_row.addWidget(self._test_btn)

        self._conn_status = QLabel("")
        self._conn_status.setWordWrap(True)
        self._conn_status.setStyleSheet("color: #888; font-size: 11px;")
        self._conn_status.hide()

        self._proxy_mode = QComboBox()
        self._proxy_mode.addItems(
            [t("proxy_none"), t("proxy_system"), t("proxy_custom")]
        )
        self._proxy_mode.currentIndexChanged.connect(self._on_proxy_mode_changed)
        self._proxy_url = QLineEdit()
        self._proxy_url.setPlaceholderText("http://127.0.0.1:7890")
        self._proxy_url.setEnabled(False)

        self._no_system_role = QCheckBox(t("no_system_role"))
        self._no_system_role.setToolTip(t("no_system_role_hint"))
        self._thinking_style = QComboBox()
        for style_key in ("auto", "deepseek", "qwen", "vllm", "openai", "off"):
            self._thinking_style.addItem(t(f"thinking_style_{style_key}"), style_key)
        self._thinking_style.setToolTip(t("thinking_style_hint"))
        self._streaming = QCheckBox(t("streaming"))
        self._streaming.setToolTip(t("streaming_hint"))
        self._streaming.setChecked(True)
        self._json_response = QCheckBox(t("json_response"))
        self._json_response.setToolTip(t("json_response_hint"))
        self._context_turns = QSpinBox()
        self._context_turns.setRange(0, 20)
        self._context_turns.setValue(0)
        self._context_turns.setToolTip(t("context_turns_hint"))

        price_suffix = t("price_suffix")
        self._input_price = QDoubleSpinBox()
        self._input_price.setRange(0, 999)
        self._input_price.setDecimals(2)
        self._input_price.setSuffix(price_suffix)
        self._input_price.setSpecialValueText("—")
        self._output_price = QDoubleSpinBox()
        self._output_price.setRange(0, 999)
        self._output_price.setDecimals(2)
        self._output_price.setSuffix(price_suffix)
        self._output_price.setSpecialValueText("—")

        price_row = QHBoxLayout()
        price_row.addWidget(QLabel(t("label_input_price")))
        price_row.addWidget(self._input_price)
        price_row.addWidget(QLabel(t("label_output_price")))
        price_row.addWidget(self._output_price)

        layout.addRow(t("llm_preset"), self._preset_combo)
        layout.addRow(t("label_display_name"), self._name)
        layout.addRow(t("label_api_base"), self._api_base)
        layout.addRow(t("label_api_key"), self._api_key)
        layout.addRow(t("label_model"), model_row)
        layout.addRow("", self._conn_status)
        layout.addRow(t("label_proxy"), self._proxy_mode)
        layout.addRow(t("label_proxy_url"), self._proxy_url)
        layout.addRow(t("label_pricing"), price_row)
        layout.addRow(t("label_context_turns"), self._context_turns)
        layout.addRow(t("label_thinking"), self._thinking_style)
        layout.addRow("", self._streaming)
        layout.addRow("", self._json_response)
        layout.addRow("", self._no_system_role)

        content_layout.addWidget(basic_group)

        # --- Advanced section ---
        adv_group = QGroupBox(t("label_advanced_params"))
        adv_layout = QFormLayout(adv_group)
        adv_group.setToolTip(t("override_hint"))

        self._adv_temperature = QDoubleSpinBox()
        self._adv_temperature.setRange(0.0, 2.0)
        self._adv_temperature.setDecimals(2)
        self._adv_temperature.setSingleStep(0.1)
        self._adv_temperature.setValue(0.3)

        self._adv_top_p = QDoubleSpinBox()
        self._adv_top_p.setRange(0.0, 1.0)
        self._adv_top_p.setDecimals(2)
        self._adv_top_p.setSingleStep(0.05)
        self._adv_top_p.setValue(1.0)

        self._adv_max_tokens = QSpinBox()
        self._adv_max_tokens.setRange(1, 32768)
        self._adv_max_tokens.setValue(256)

        self._adv_freq_penalty = QDoubleSpinBox()
        self._adv_freq_penalty.setRange(-2.0, 2.0)
        self._adv_freq_penalty.setDecimals(2)
        self._adv_freq_penalty.setSingleStep(0.1)

        self._adv_presence_penalty = QDoubleSpinBox()
        self._adv_presence_penalty.setRange(-2.0, 2.0)
        self._adv_presence_penalty.setDecimals(2)
        self._adv_presence_penalty.setSingleStep(0.1)

        self._adv_seed = QSpinBox()
        self._adv_seed.setRange(0, 2_000_000_000)

        self._adv_rows = {
            "temperature": self._make_override_row(self._adv_temperature),
            "top_p": self._make_override_row(self._adv_top_p),
            "max_tokens": self._make_override_row(self._adv_max_tokens),
            "frequency_penalty": self._make_override_row(self._adv_freq_penalty),
            "presence_penalty": self._make_override_row(self._adv_presence_penalty),
            "seed": self._make_override_row(self._adv_seed),
        }
        adv_layout.addRow(t("label_temperature"), self._adv_rows["temperature"][1])
        adv_layout.addRow(t("label_top_p"), self._adv_rows["top_p"][1])
        adv_layout.addRow(t("label_max_tokens"), self._adv_rows["max_tokens"][1])
        adv_layout.addRow(
            t("label_frequency_penalty"), self._adv_rows["frequency_penalty"][1]
        )
        adv_layout.addRow(
            t("label_presence_penalty"), self._adv_rows["presence_penalty"][1]
        )
        adv_layout.addRow(t("label_seed"), self._adv_rows["seed"][1])

        self._adv_extra_body = QTextEdit()
        self._adv_extra_body.setPlaceholderText(
            '{"thinking": {"type": "disabled"}}'
        )
        self._adv_extra_body.setToolTip(t("extra_body_hint"))
        self._adv_extra_body.setFixedHeight(70)
        adv_layout.addRow(t("label_extra_body"), self._adv_extra_body)

        content_layout.addWidget(adv_group)
        root.addWidget(make_scroll_area(content), 1)

        # --- Populate from model_data ---
        if model_data:
            self._name.setText(model_data.get("name") or "")
            api_base_val = model_data.get("api_base") or ""
            self._api_base.setText(api_base_val)
            self._api_key.setText(model_data.get("api_key") or "")
            self._model.setCurrentText(model_data.get("model") or "")
            matched_preset_id = self._match_preset_id(api_base_val)
            matched_idx = self._preset_combo.findData(matched_preset_id)
            if matched_idx >= 0:
                self._preset_combo.setCurrentIndex(matched_idx)
                if matched_preset_id != "custom":
                    self._last_preset_name = self._preset_combo.currentText()
            proxy = model_data.get("proxy", "none")
            if proxy == "system":
                self._proxy_mode.setCurrentIndex(1)
            elif proxy not in ("none", "system") and proxy:
                self._proxy_mode.setCurrentIndex(2)
                self._proxy_url.setText(proxy)
            else:
                self._proxy_mode.setCurrentIndex(0)
            self._no_system_role.setChecked(model_data.get("no_system_role", False))
            style = model_data.get("thinking_style")
            if style is None:
                # Migrate the legacy no_think bool
                style = "auto" if model_data.get("no_think", True) else "off"
            style_idx = self._thinking_style.findData(style)
            if style_idx >= 0:
                self._thinking_style.setCurrentIndex(style_idx)
            self._streaming.setChecked(model_data.get("streaming", True))
            self._json_response.setChecked(model_data.get("json_response", False))
            self._context_turns.setValue(model_data.get("context_turns", 0))
            self._input_price.setValue(model_data.get("input_price", 0))
            self._output_price.setValue(model_data.get("output_price", 0))

            overrides = model_data.get("overrides") or {}
            for key, (cb, _row, widget) in self._adv_rows.items():
                if key in overrides and overrides[key] is not None:
                    cb.setChecked(True)
                    if isinstance(widget, QSpinBox):
                        widget.setValue(int(overrides[key]))
                    else:
                        widget.setValue(float(overrides[key]))
            extra_body = model_data.get("extra_body")
            if extra_body:
                try:
                    self._adv_extra_body.setPlainText(
                        json.dumps(extra_body, ensure_ascii=False, indent=2)
                    )
                except (TypeError, ValueError):
                    pass

        self._preset_combo.currentIndexChanged.connect(self._on_preset_changed)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        hint = self.sizeHint()
        self.resize(hint.width(), min(hint.height(), available_screen_height(self)))

    @staticmethod
    def _match_preset_id(api_base: str) -> str:
        norm = (api_base or "").strip().rstrip("/").lower()
        if not norm:
            return "custom"
        for preset in OPENAI_LLM_PRESETS:
            if preset.get("id") == "custom":
                continue
            preset_base = (preset.get("api_base") or "").strip().rstrip("/").lower()
            if preset_base and preset_base == norm:
                return preset["id"]
        return "custom"

    def _on_preset_changed(self, _index: int):
        # Invalidate any in-flight connection test so stale responses cannot overwrite the new preset
        self._test_request_id += 1
        self._detach_test_thread(mark_closing=False)
        self._test_btn.setEnabled(True)
        self._test_btn.setText(t("btn_fetch_models"))

        preset_id = self._preset_combo.currentData()
        if not preset_id or preset_id == "custom":
            return
        preset = next(
            (p for p in OPENAI_LLM_PRESETS if p.get("id") == preset_id), None
        )
        if not preset:
            return

        preset_names = {
            p["label"] for p in OPENAI_LLM_PRESETS if p.get("id") != "custom"
        }
        preset_names.update(
            p["model"] for p in OPENAI_LLM_PRESETS if p.get("model")
        )
        if self._last_preset_name:
            preset_names.add(self._last_preset_name)
        cur_name = self._name.text().strip()
        if not cur_name or cur_name in preset_names:
            self._name.setText(preset["label"])
            self._last_preset_name = preset["label"]

        self._api_base.setText(preset.get("api_base", ""))
        self._model.blockSignals(True)
        self._model.clear()
        self._model.setCurrentText(preset.get("model", ""))
        self._model.blockSignals(False)
        self._conn_status.hide()
        style_idx = self._thinking_style.findData(
            preset.get("thinking_style", "auto")
        )
        if style_idx >= 0:
            self._thinking_style.setCurrentIndex(style_idx)

    def _current_proxy(self) -> str:
        proxy_idx = self._proxy_mode.currentIndex()
        if proxy_idx == 1:
            return "system"
        if proxy_idx == 2:
            return self._proxy_url.text().strip() or "none"
        return "none"

    def _test_and_fetch_models(self):
        api_base = self._api_base.text().strip()
        api_key = self._api_key.text().strip()
        model = self._model.currentText().strip()
        proxy = self._current_proxy()

        self._test_request_id += 1
        req_id = self._test_request_id
        self._detach_test_thread(mark_closing=False)

        self._test_btn.setEnabled(False)
        self._test_btn.setText(t("testing_connection"))
        self._conn_status.setText(t("testing_connection"))
        self._conn_status.setStyleSheet("color: #888; font-size: 11px;")
        self._conn_status.show()

        self._test_thread = start_connection_test_thread(
            request_id=req_id,
            probe_fn=test_openai_chat_connection,
            api_base=api_base,
            api_key=api_key,
            model=model,
            proxy=proxy,
            on_result=self._on_test_result,
        )

    def _on_test_result(
        self, req_id: int, ok: bool, message: str, models: list[str]
    ):
        if self._closing or req_id != self._test_request_id:
            return
        self._test_thread = None
        self._test_btn.setEnabled(True)
        self._test_btn.setText(t("btn_fetch_models"))
        self._conn_status.setText(format_connection_status(ok, message, models))
        self._conn_status.setStyleSheet(
            "color: #4a4; font-size: 11px;"
            if ok
            else "color: #d66; font-size: 11px;"
        )
        self._conn_status.show()
        if ok and models:
            current_text = self._model.currentText().strip()
            self._model.blockSignals(True)
            self._model.clear()
            self._model.addItems(models)
            if current_text:
                idx = self._model.findText(current_text)
                if idx >= 0:
                    self._model.setCurrentIndex(idx)
                else:
                    self._model.setCurrentText(current_text)
            else:
                self._model.setCurrentIndex(0)
            self._model.blockSignals(False)

    def _detach_test_thread(self, mark_closing: bool = True):
        if mark_closing:
            self._closing = True
            self._test_request_id += 1
        thread = self._test_thread
        self._test_thread = None
        if thread is not None:
            try:
                thread.result_ready.disconnect(self._on_test_result)
            except (TypeError, RuntimeError):
                pass
            thread.requestInterruption()
            if thread.isRunning():
                thread.wait(50)

    def closeEvent(self, event):
        self._detach_test_thread(mark_closing=True)
        super().closeEvent(event)

    def done(self, result):
        self._detach_test_thread(mark_closing=True)
        super().done(result)

    def _make_override_row(self, widget):
        """Build a [checkbox + widget] row that disables the widget when unchecked."""
        cb = QCheckBox(t("override_enable"))
        widget.setEnabled(False)
        cb.toggled.connect(widget.setEnabled)
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(cb)
        h.addWidget(widget, 1)
        return cb, row, widget

    def _on_proxy_mode_changed(self, index):
        self._proxy_url.setEnabled(index == 2)

    def _parse_extra_body(self):
        """Return (ok, data_or_error_msg). Empty text → (True, None)."""
        text = self._adv_extra_body.toPlainText().strip()
        if not text:
            return True, None
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            return False, f"{e}"
        if not isinstance(data, dict):
            return False, "extra_body must be a JSON object"
        return True, data

    def _on_accept(self):
        ok, _ = self._parse_extra_body()
        if not ok:
            QMessageBox.warning(
                self, t("error_title"), t("extra_body_invalid")
            )
            return
        self.accept()

    def get_data(self) -> dict:
        proxy = self._current_proxy()
        result = {
            "name": self._name.text().strip(),
            "api_base": self._api_base.text().strip(),
            "api_key": self._api_key.text().strip(),
            "model": self._model.currentText().strip(),
            "proxy": proxy,
        }
        if self._no_system_role.isChecked():
            result["no_system_role"] = True
        thinking_style = self._thinking_style.currentData()
        if thinking_style != "auto":
            result["thinking_style"] = thinking_style
        if not self._streaming.isChecked():
            result["streaming"] = False
        if self._json_response.isChecked():
            result["json_response"] = True
        result["context_turns"] = int(self._context_turns.value())
        if self._input_price.value() > 0:
            result["input_price"] = self._input_price.value()
        if self._output_price.value() > 0:
            result["output_price"] = self._output_price.value()

        overrides = {}
        for key, (cb, _row, widget) in self._adv_rows.items():
            if cb.isChecked():
                val = widget.value()
                if isinstance(widget, QDoubleSpinBox):
                    val = round(val, 2)
                overrides[key] = val
        if overrides:
            result["overrides"] = overrides

        ok, data = self._parse_extra_body()
        if ok and data:
            result["extra_body"] = data
        return result


_I18N_DIR = Path(__file__).parent / "i18n"


def _changelog_to_html(text: str) -> str:
    """Convert CHANGELOG.md subset to HTML (headings, bold, lists)."""
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("### "):
            lines.append(f"<h3>{stripped[4:]}</h3>")
        elif stripped.startswith("## "):
            lines.append(f"<h2>{stripped[3:]}</h2>")
        elif stripped.startswith("# "):
            continue  # skip file title
        elif stripped.startswith("- "):
            item = stripped[2:]
            item = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", item)
            item = re.sub(r"`(.+?)`", r"<code>\1</code>", item)
            lines.append(f"<li>{item}</li>")
        elif stripped:
            lines.append(f"<p>{stripped}</p>")
    return "\n".join(lines)


def _load_latest_changelog() -> tuple[str, str]:
    """Return (first_h2_title, html) for the latest changelog. Uses i18n lang."""
    from i18n import get_lang
    lang = get_lang()
    path = _I18N_DIR / f"CHANGELOG_{lang}.md"
    if not path.exists():
        path = _I18N_DIR / "CHANGELOG_en.md"
    if not path.exists():
        return "", ""
    text = path.read_text("utf-8")
    # First H2 (## date) is the latest entry and serves as the tracking key
    m = re.search(r"^## (.+)$", text, re.MULTILINE)
    if not m:
        return "", ""
    title = m.group(1).strip()
    # Drop the top-level file heading (# Title) — keep everything from first H2 onwards
    body = text[m.start():]
    return title, _changelog_to_html(body)


