import collections
import ctypes
import logging
import queue
import sys
import threading
import time
import numpy as np
import pyaudiowpatch as pyaudio

log = logging.getLogger("LiveTranslate.Audio")

DEVICE_CHECK_INTERVAL = 2.0  # seconds
RESTART_BACKOFF_INITIAL = 0.5  # seconds
RESTART_BACKOFF_MAX = 5.0  # seconds
MIC_BUFFER_MAX_SECONDS = 2.0  # cap mic ring buffer to prevent drift/silence growth

_win32_com_error_logged = False


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


# Core Audio COM identifiers (mmdeviceapi.h)
_CLSID_MMDeviceEnumerator = _GUID(
    0xBCDE0395,
    0xE52F,
    0x467C,
    (ctypes.c_ubyte * 8)(0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E),
)
_IID_IMMDeviceEnumerator = _GUID(
    0xA95664D2,
    0x9614,
    0x4F35,
    (ctypes.c_ubyte * 8)(0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6),
)

_CLSCTX_ALL = 23
_COINIT_MULTITHREADED = 0x0
_S_OK = 0
_S_FALSE = 1
_RPC_E_CHANGED_MODE = -2147417850  # 0x80010106
_E_RENDER = 0
_E_CONSOLE = 0


def _get_win32_default_output_endpoint_id() -> str | None:
    """Query the live Windows default audio render endpoint ID via Core Audio COM.

    Uses IMMDeviceEnumerator::GetDefaultAudioEndpoint(eRender, eConsole) and
    IMMDevice::GetId() directly through ctypes without relying on PortAudio's
    cached device table or third-party COM libraries.
    """
    global _win32_com_error_logged
    if sys.platform != "win32":
        return None

    ole32 = None
    com_initialized = False
    p_enum = ctypes.c_void_p()
    p_device = ctypes.c_void_p()
    p_id = ctypes.c_void_p()

    try:
        ole32 = ctypes.windll.ole32
        ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        ole32.CoInitializeEx.restype = ctypes.c_long
        ole32.CoUninitialize.argtypes = []
        ole32.CoUninitialize.restype = None
        ole32.CoCreateInstance.argtypes = [
            ctypes.POINTER(_GUID),
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(_GUID),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        ole32.CoCreateInstance.restype = ctypes.c_long
        ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        ole32.CoTaskMemFree.restype = None

        hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        if hr in (_S_OK, _S_FALSE):
            com_initialized = True
        elif hr != _RPC_E_CHANGED_MODE:
            return None

        hr = ole32.CoCreateInstance(
            ctypes.byref(_CLSID_MMDeviceEnumerator),
            None,
            _CLSCTX_ALL,
            ctypes.byref(_IID_IMMDeviceEnumerator),
            ctypes.byref(p_enum),
        )
        if hr < 0 or not p_enum.value:
            return None

        # IMMDeviceEnumerator vtable:
        # [0] QueryInterface, [1] AddRef, [2] Release,
        # [3] EnumAudioEndpoints, [4] GetDefaultAudioEndpoint
        enum_vtbl = ctypes.cast(
            p_enum, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))
        )[0]
        get_default_endpoint = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        )(enum_vtbl[4])

        hr = get_default_endpoint(
            p_enum, _E_RENDER, _E_CONSOLE, ctypes.byref(p_device)
        )
        if hr < 0 or not p_device.value:
            return None

        # IMMDevice vtable:
        # [0] QueryInterface, [1] AddRef, [2] Release,
        # [3] Activate, [4] OpenPropertyStore, [5] GetId
        dev_vtbl = ctypes.cast(
            p_device, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))
        )[0]
        get_id = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(dev_vtbl[5])

        hr = get_id(p_device, ctypes.byref(p_id))
        if hr < 0 or not p_id.value:
            return None

        return ctypes.wstring_at(p_id.value)
    except Exception as e:
        if not _win32_com_error_logged:
            _win32_com_error_logged = True
            log.warning(f"Core Audio default endpoint query failed: {e}")
        return None
    finally:
        if p_id.value and ole32 is not None:
            try:
                ole32.CoTaskMemFree(p_id)
            except Exception:
                pass
        release_fn_type = getattr(ctypes, "WINFUNCTYPE", None)
        if release_fn_type is not None:
            for iface in (p_device, p_enum):
                if iface.value:
                    try:
                        vtbl = ctypes.cast(
                            iface, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))
                        )[0]
                        release_fn = release_fn_type(ctypes.c_ulong, ctypes.c_void_p)(
                            vtbl[2]
                        )
                        release_fn(iface)
                    except Exception:
                        pass
        if com_initialized and ole32 is not None:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def list_output_devices():
    """Return list of WASAPI output device names."""
    pa = pyaudio.PyAudio()
    devices = []
    try:
        wasapi_idx = None
        for i in range(pa.get_host_api_count()):
            info = pa.get_host_api_info_by_index(i)
            if "WASAPI" in info["name"]:
                wasapi_idx = info["index"]
                break
        if wasapi_idx is not None:
            for i in range(pa.get_device_count()):
                dev = pa.get_device_info_by_index(i)
                if (
                    dev["hostApi"] == wasapi_idx
                    and dev["maxOutputChannels"] > 0
                    and not dev.get("isLoopbackDevice", False)
                ):
                    devices.append(dev["name"])
    finally:
        pa.terminate()
    return devices


def list_input_devices():
    """Return list of WASAPI input (microphone) device names."""
    pa = pyaudio.PyAudio()
    devices = []
    try:
        wasapi_idx = None
        for i in range(pa.get_host_api_count()):
            info = pa.get_host_api_info_by_index(i)
            if "WASAPI" in info["name"]:
                wasapi_idx = info["index"]
                break
        if wasapi_idx is not None:
            for i in range(pa.get_device_count()):
                dev = pa.get_device_info_by_index(i)
                if (
                    dev["hostApi"] == wasapi_idx
                    and dev["maxInputChannels"] > 0
                    and not dev.get("isLoopbackDevice", False)
                ):
                    devices.append(dev["name"])
    finally:
        pa.terminate()
    return devices


class AudioCapture:
    """Capture system audio via WASAPI loopback using pyaudiowpatch."""

    def __init__(self, device=None, sample_rate=16000, chunk_duration=0.5):
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.audio_queue = queue.Queue(maxsize=100)
        self._stream = None
        self._running = False
        self._device_name = device
        self._pa = pyaudio.PyAudio()
        self._read_thread = None
        self._native_channels = 2
        self._native_rate = 44100
        self._current_device_name = None
        self._current_default_id = None
        self._loopback_disabled = False
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._restart_event = threading.Event()
        # Microphone input
        self._mic_device_name = None
        self._mic_stream = None
        self._mic_native_rate = 44100
        self._mic_native_channels = 1
        self._mic_restart_event = threading.Event()
        self._mic_buf = collections.deque()
        self._mic_buf_samples = 0
        self._mic_buf_max_samples = max(
            1, int(self.sample_rate * MIC_BUFFER_MAX_SECONDS)
        )

    def _get_wasapi_info(self):
        for i in range(self._pa.get_host_api_count()):
            info = self._pa.get_host_api_info_by_index(i)
            if "WASAPI" in info["name"]:
                return info
        return None

    def _get_default_output_name(self):
        wasapi_info = self._get_wasapi_info()
        if wasapi_info is None:
            return None
        default_idx = wasapi_info["defaultOutputDevice"]
        default_dev = self._pa.get_device_info_by_index(default_idx)
        return default_dev["name"]

    @staticmethod
    def _query_current_default():
        """Query the OS default render output endpoint ID via Windows Core Audio COM."""
        return _get_win32_default_output_endpoint_id()

    def _find_loopback_device(self):
        """Find WASAPI loopback device for the default output."""
        wasapi_info = self._get_wasapi_info()
        if wasapi_info is None:
            raise RuntimeError("WASAPI host API not found")

        default_output_idx = wasapi_info["defaultOutputDevice"]
        default_output = self._pa.get_device_info_by_index(default_output_idx)
        log.info(f"Default output: {default_output['name']}")

        target_name = self._device_name or default_output["name"]

        for i in range(self._pa.get_device_count()):
            dev = self._pa.get_device_info_by_index(i)
            if dev["hostApi"] == wasapi_info["index"] and dev.get(
                "isLoopbackDevice", False
            ):
                if target_name in dev["name"]:
                    return dev

        # Fallback: any loopback device
        for i in range(self._pa.get_device_count()):
            dev = self._pa.get_device_info_by_index(i)
            if dev.get("isLoopbackDevice", False):
                return dev

        raise RuntimeError("No WASAPI loopback device found")

    def _open_stream(self):
        """Open stream for current default loopback device."""
        loopback_dev = self._find_loopback_device()
        self._native_channels = loopback_dev["maxInputChannels"]
        self._native_rate = int(loopback_dev["defaultSampleRate"])
        self._current_device_name = loopback_dev["name"]

        log.info(f"Loopback device: {loopback_dev['name']}")
        log.info(
            f"Native: {self._native_rate}Hz, {self._native_channels}ch -> {self.sample_rate}Hz mono"
        )

        native_chunk = int(self._native_rate * self.chunk_duration)

        self._stream = self._pa.open(
            format=pyaudio.paFloat32,
            channels=self._native_channels,
            rate=self._native_rate,
            input=True,
            input_device_index=loopback_dev["index"],
            frames_per_buffer=native_chunk,
        )
        if self._device_name is None:
            self._current_default_id = self._query_current_default()

    def _close_stream(self):
        if self._stream:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _find_mic_device(self):
        """Find WASAPI input device matching _mic_device_name, or system default."""
        wasapi_info = self._get_wasapi_info()
        if wasapi_info is None:
            raise RuntimeError("WASAPI host API not found")
        if self._mic_device_name in ("__default__", "default"):
            default_idx = wasapi_info["defaultInputDevice"]
            dev = self._pa.get_device_info_by_index(default_idx)
            if dev["maxInputChannels"] > 0:
                return dev
            raise RuntimeError("Default input device has no input channels")
        for i in range(self._pa.get_device_count()):
            dev = self._pa.get_device_info_by_index(i)
            if (
                dev["hostApi"] == wasapi_info["index"]
                and dev["maxInputChannels"] > 0
                and not dev.get("isLoopbackDevice", False)
                and dev["name"] == self._mic_device_name
            ):
                return dev
        raise RuntimeError(f"Mic device not found: {self._mic_device_name}")

    def _open_mic_stream(self):
        """Open microphone input stream."""
        dev = self._find_mic_device()
        self._mic_native_channels = dev["maxInputChannels"]
        self._mic_native_rate = int(dev["defaultSampleRate"])
        native_chunk = int(self._mic_native_rate * self.chunk_duration)
        log.info(
            f"Mic device: {dev['name']} ({self._mic_native_rate}Hz, {self._mic_native_channels}ch)"
        )
        self._mic_stream = self._pa.open(
            format=pyaudio.paFloat32,
            channels=self._mic_native_channels,
            rate=self._mic_native_rate,
            input=True,
            input_device_index=dev["index"],
            frames_per_buffer=native_chunk,
        )

    def _close_mic_stream(self):
        if self._mic_stream:
            try:
                self._mic_stream.stop_stream()
                self._mic_stream.close()
            except Exception:
                pass
            self._mic_stream = None

    def _clear_mic_buf(self):
        self._mic_buf.clear()
        self._mic_buf_samples = 0

    def _append_mic_samples(self, samples: np.ndarray):
        """Append 16kHz mono mic samples into bounded deque, dropping oldest excess."""
        n = len(samples)
        if n == 0:
            return
        max_samples = self._mic_buf_max_samples
        if n >= max_samples:
            self._mic_buf.clear()
            self._mic_buf.append(samples[-max_samples:])
            self._mic_buf_samples = max_samples
            return
        self._mic_buf.append(samples)
        self._mic_buf_samples += n
        while self._mic_buf_samples > max_samples and self._mic_buf:
            excess = self._mic_buf_samples - max_samples
            head = self._mic_buf[0]
            if len(head) <= excess:
                self._mic_buf.popleft()
                self._mic_buf_samples -= len(head)
            else:
                self._mic_buf[0] = head[excess:]
                self._mic_buf_samples -= excess

    def _pop_mic_samples(self, n: int) -> np.ndarray:
        """Pop up to n samples from bounded mic deque, zero-padding any shortfall."""
        out = np.zeros(n, dtype=np.float32)
        pos = 0
        while pos < n and self._mic_buf:
            head = self._mic_buf[0]
            need = n - pos
            if len(head) <= need:
                out[pos : pos + len(head)] = head
                pos += len(head)
                self._mic_buf.popleft()
                self._mic_buf_samples -= len(head)
            else:
                out[pos:n] = head[:need]
                self._mic_buf[0] = head[need:]
                self._mic_buf_samples -= need
                pos = n
        return out

    def _drain_audio_queue(self):
        while True:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    def _wait_interruptible(self, seconds: float, wake_on_restart: bool = True):
        """Sleep up to `seconds` without holding _lock, waking on stop/restart."""
        deadline = time.monotonic() + seconds
        while self._running:
            if wake_on_restart and (
                self._restart_event.is_set() or self._mic_restart_event.is_set()
            ):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._stop_event.wait(timeout=min(0.05, remaining))

    def set_mic_device(self, device_name):
        """Change mic device at runtime. None = disabled."""
        if device_name == self._mic_device_name:
            return
        log.info(f"Mic device changed: {self._mic_device_name} -> {device_name}")
        self._mic_device_name = device_name
        if self._running:
            self._mic_restart_event.set()

    def set_device(self, device_name):
        """Change capture device at runtime. None = system default, '__disabled__' = off."""
        if device_name == self._device_name:
            return
        log.info(f"Audio device changed: {self._device_name} -> {device_name}")
        self._device_name = device_name
        self._loopback_disabled = device_name == "__disabled__"
        if self._running:
            self._restart_event.set()

    def _resample_to_mono(self, data, native_channels, native_rate):
        """Convert raw bytes to mono float32 at self.sample_rate."""
        audio = np.frombuffer(data, dtype=np.float32)
        if len(audio) == 0:
            return np.array([], dtype=np.float32)
        if native_channels > 1:
            audio = audio.reshape(-1, native_channels).mean(axis=1)
        if len(audio) == 0:
            return np.array([], dtype=np.float32)
        if native_rate != self.sample_rate:
            ratio = self.sample_rate / native_rate
            n_out = int(len(audio) * ratio)
            if n_out == 0:
                return np.array([], dtype=np.float32)
            indices = np.arange(n_out) / ratio
            indices = np.clip(indices, 0, len(audio) - 1)
            idx_floor = indices.astype(np.int64)
            idx_ceil = np.minimum(idx_floor + 1, len(audio) - 1)
            frac = (indices - idx_floor).astype(np.float32)
            audio = audio[idx_floor] * (1 - frac) + audio[idx_ceil] * frac
        return audio.astype(np.float32, copy=False)

    def _restart_stream(self):
        """Restart stream(s) with fresh PortAudio instance."""
        with self._lock:
            # Close BOTH loopback and mic streams before terminating PortAudio
            # so no dangling PaStream* handle remains if terminate/reopen fails.
            self._close_stream()
            self._close_mic_stream()
            self._clear_mic_buf()
            if self._pa is not None:
                try:
                    self._pa.terminate()
                except Exception as e:
                    log.debug(f"PyAudio terminate error during restart: {e}")
                self._pa = None
            self._pa = pyaudio.PyAudio()
            if not self._loopback_disabled:
                self._open_stream()
            else:
                self._current_device_name = None
                self._current_default_id = None
                log.info("Loopback disabled (mic-only mode)")
            # Re-open mic if active
            if self._mic_device_name:
                try:
                    self._open_mic_stream()
                except Exception as e:
                    log.warning(f"Failed to re-open mic after restart: {e}")

    def _read_loop(self):
        """Synchronous read loop in a background thread."""
        last_device_check = time.monotonic()
        last_loopback_time = time.monotonic()
        retry_backoff = RESTART_BACKOFF_INITIAL
        next_retry_at = 0.0
        chunk_samples = max(1, int(self.sample_rate * self.chunk_duration))
        silence_emit_delay = max(0.1, self.chunk_duration * 3.0)

        while self._running:
            # Handle pending loopback restart request
            if self._restart_event.is_set():
                self._restart_event.clear()
                retry_backoff = RESTART_BACKOFF_INITIAL
                next_retry_at = 0.0
                try:
                    self._restart_stream()
                    self._drain_audio_queue()
                    last_loopback_time = time.monotonic()
                    log.info(f"Audio capture restarted on: {self._current_device_name}")
                except Exception as e:
                    log.error(
                        f"Restart after device change failed "
                        f"(retrying in {retry_backoff:.1f}s): {e}"
                    )
                    next_retry_at = time.monotonic() + retry_backoff
                    retry_backoff = min(retry_backoff * 2.0, RESTART_BACKOFF_MAX)
                continue

            # Handle mic device change
            if self._mic_restart_event.is_set():
                self._mic_restart_event.clear()
                with self._lock:
                    self._close_mic_stream()
                    self._clear_mic_buf()
                    if self._mic_device_name and self._pa is not None:
                        try:
                            self._open_mic_stream()
                            log.info(f"Mic stream opened: {self._mic_device_name}")
                        except Exception as e:
                            log.error(f"Failed to open mic: {e}")
                    elif not self._mic_device_name:
                        log.info("Mic disabled")

            # Recover automatically with bounded exponential backoff if loopback stream is down
            if not self._loopback_disabled:
                with self._lock:
                    stream_missing = self._stream is None
                if stream_missing:
                    now = time.monotonic()
                    if now >= next_retry_at:
                        try:
                            self._restart_stream()
                            self._drain_audio_queue()
                            retry_backoff = RESTART_BACKOFF_INITIAL
                            next_retry_at = 0.0
                            last_loopback_time = time.monotonic()
                            log.info(
                                f"Audio capture recovered on: {self._current_device_name}"
                            )
                        except Exception as e:
                            log.error(
                                f"Stream restart retry failed "
                                f"(next retry in {retry_backoff:.1f}s): {e}"
                            )
                            next_retry_at = time.monotonic() + retry_backoff
                            retry_backoff = min(
                                retry_backoff * 2.0, RESTART_BACKOFF_MAX
                            )
                    else:
                        self._wait_interruptible(min(0.1, next_retry_at - now))
                    continue

            # Auto-switch only when using system default
            now = time.monotonic()
            if (
                not self._loopback_disabled
                and now - last_device_check > DEVICE_CHECK_INTERVAL
            ):
                last_device_check = now
                if self._device_name is None:
                    try:
                        current_default = self._query_current_default()
                        if current_default:
                            if self._current_default_id is None:
                                self._current_default_id = current_default
                            elif current_default != self._current_default_id:
                                log.info(
                                    f"System default output changed: "
                                    f"{self._current_default_id} -> {current_default}"
                                )
                                log.info("Restarting audio capture for new device...")
                                self._restart_stream()
                                self._drain_audio_queue()
                                self._current_default_id = current_default
                                retry_backoff = RESTART_BACKOFF_INITIAL
                                next_retry_at = 0.0
                                last_loopback_time = time.monotonic()
                                log.info(
                                    f"Audio capture restarted on: {self._current_device_name}"
                                )
                    except Exception as e:
                        log.warning(
                            f"Device check / switch failed "
                            f"(retrying in {retry_backoff:.1f}s): {e}"
                        )
                        next_retry_at = time.monotonic() + retry_backoff
                        retry_backoff = min(retry_backoff * 2.0, RESTART_BACKOFF_MAX)
                        continue

            # Read loopback chunk when loopback is enabled
            loopback_audio = None
            if not self._loopback_disabled:
                native_chunk = int(self._native_rate * self.chunk_duration)
                try:
                    data = None
                    native_channels = self._native_channels
                    native_rate = self._native_rate
                    with self._lock:
                        if not self._stream:
                            continue
                        if self._stream.get_read_available() >= native_chunk:
                            data = self._stream.read(
                                native_chunk, exception_on_overflow=False
                            )
                            native_channels = self._native_channels
                            native_rate = self._native_rate
                    if data is not None:
                        loopback_audio = self._resample_to_mono(
                            data, native_channels, native_rate
                        )
                        last_loopback_time = time.monotonic()
                except Exception as e:
                    if self._restart_event.is_set() or not self._running:
                        continue
                    log.warning(f"Read error (device may have changed): {e}")
                    with self._lock:
                        self._close_stream()
                    self._wait_interruptible(RESTART_BACKOFF_INITIAL)
                    if not self._running or self._restart_event.is_set():
                        continue
                    try:
                        self._restart_stream()
                        self._drain_audio_queue()
                        retry_backoff = RESTART_BACKOFF_INITIAL
                        next_retry_at = 0.0
                        last_loopback_time = time.monotonic()
                        log.info("Stream restarted after read error")
                    except Exception as re:
                        retry_backoff = min(
                            RESTART_BACKOFF_INITIAL * 2.0, RESTART_BACKOFF_MAX
                        )
                        log.error(
                            f"Restart failed (next retry in {retry_backoff:.1f}s): {re}"
                        )
                        next_retry_at = time.monotonic() + retry_backoff
                    continue

            # Drain all available mic data into bounded deque
            mic_data = None
            mic_channels = self._mic_native_channels
            mic_rate = self._mic_native_rate
            has_mic_stream = False
            with self._lock:
                if self._mic_stream:
                    has_mic_stream = True
                    try:
                        avail = self._mic_stream.get_read_available()
                        if avail > 0:
                            mic_data = self._mic_stream.read(
                                avail, exception_on_overflow=False
                            )
                            mic_channels = self._mic_native_channels
                            mic_rate = self._mic_native_rate
                    except Exception as e:
                        log.warning(f"Mic read error: {e}")
            if mic_data:
                mic_16k = self._resample_to_mono(mic_data, mic_channels, mic_rate)
                self._append_mic_samples(mic_16k)

            # Determine output chunk & mix
            if self._loopback_disabled:
                # Mic-only mode: pace from mic stream reads rather than time.sleep(chunk_duration)
                if self._mic_buf_samples >= chunk_samples:
                    mic_chunk = self._pop_mic_samples(chunk_samples)
                    mic_rms = float(np.sqrt(np.mean(mic_chunk**2)))
                    audio = np.clip(
                        mic_chunk, np.float32(-1.0), np.float32(1.0)
                    )
                else:
                    self._wait_interruptible(0.005 if has_mic_stream else 0.05)
                    continue
            elif loopback_audio is None:
                # Loopback is quiet/idle: if mic has a full chunk after sustained loopback
                # silence, emit mic audio directly so mic stays live without stalling.
                if (
                    self._mic_buf_samples >= chunk_samples
                    and (time.monotonic() - last_loopback_time) >= silence_emit_delay
                ):
                    mic_chunk = self._pop_mic_samples(chunk_samples)
                    mic_rms = float(np.sqrt(np.mean(mic_chunk**2)))
                    audio = np.clip(
                        mic_chunk, np.float32(-1.0), np.float32(1.0)
                    )
                else:
                    self._wait_interruptible(0.005)
                    continue
            else:
                audio = loopback_audio
                mic_rms = None
                if self._mic_buf_samples > 0:
                    mic_chunk = self._pop_mic_samples(len(loopback_audio))
                    mic_rms = float(np.sqrt(np.mean(mic_chunk**2)))
                    audio = np.clip(
                        loopback_audio + mic_chunk,
                        np.float32(-1.0),
                        np.float32(1.0),
                    )

            try:
                self.audio_queue.put_nowait((audio, mic_rms))
            except queue.Full:
                try:
                    self.audio_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.audio_queue.put_nowait((audio, mic_rms))
                except queue.Full:
                    pass

    def start(self):
        self._stop_event.clear()
        self._restart_event.clear()
        self._mic_restart_event.clear()
        self._loopback_disabled = self._device_name == "__disabled__"
        with self._lock:
            if self._pa is None:
                self._pa = pyaudio.PyAudio()
            if not self._loopback_disabled:
                self._open_stream()
            else:
                log.info("Loopback disabled (mic-only mode)")
            if self._mic_device_name:
                try:
                    self._open_mic_stream()
                except Exception as e:
                    log.warning(f"Failed to open mic on start: {e}")
        self._running = True
        self._read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._read_thread.start()
        log.info("Audio capture started")

    def stop(self):
        self._running = False
        self._stop_event.set()
        if self._read_thread:
            self._read_thread.join(timeout=3)
        with self._lock:
            self._close_stream()
            self._close_mic_stream()
            self._clear_mic_buf()
        log.info("Audio capture stopped")

    def get_audio(self, timeout=1.0):
        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def __del__(self):
        try:
            self._close_stream()
            self._close_mic_stream()
        except Exception:
            pass
        if getattr(self, "_pa", None):
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
