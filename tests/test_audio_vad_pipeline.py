import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

from transcript_writer import TranscriptWriter

ROOT = Path(__file__).resolve().parent.parent


def _load_vad_module(monkeypatch, conf_fn):
    """Import vad_processor.py with deterministic fake torch & silero_vad."""
    reset_calls = []

    class _FakeScalar:
        def __init__(self, v):
            self._v = float(v)

        def item(self):
            return self._v

    class _FakeSileroModel:
        def eval(self):
            pass

        def reset_states(self):
            reset_calls.append(True)

        def __call__(self, tensor, sample_rate):
            return _FakeScalar(conf_fn(tensor))

    class _FakeTensor:
        def __init__(self, arr):
            self.arr = arr

        def float(self):
            return self

    class _FakeCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = lambda n: None
    fake_torch.inference_mode = lambda: _FakeCtx()
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)

    fake_silero = types.ModuleType("silero_vad")
    fake_silero.load_silero_vad = lambda: _FakeSileroModel()

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "silero_vad", fake_silero)

    spec = importlib.util.spec_from_file_location(
        "_test_vad_processor", ROOT / "vad_processor.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, reset_calls


def _load_audio_capture_module(monkeypatch, fake_pyaudio_cls):
    fake_pa_mod = types.ModuleType("pyaudiowpatch")
    fake_pa_mod.PyAudio = fake_pyaudio_cls
    fake_pa_mod.paFloat32 = 1
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_pa_mod)

    spec = importlib.util.spec_from_file_location(
        "_test_audio_capture", ROOT / "audio_capture.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── VADProcessor epoch tracking & reset_states (BUG-14, BUG-15) ──


def test_vad_epoch_tracking_and_trim_front_rejects_stale_epoch(monkeypatch):
    conf = {"val": 0.9}
    vad_mod, _ = _load_vad_module(monkeypatch, lambda _t: conf["val"])
    vad = vad_mod.VADProcessor(
        sample_rate=16000,
        threshold=0.5,
        min_speech_duration=0.2,
        max_speech_duration=10.0,
        chunk_duration=0.032,
    )

    # Idle peek returns empty array + current epoch
    empty, epoch0 = vad.peek_buffer_with_epoch()
    assert empty.size == 0
    assert empty.dtype == np.float32
    assert epoch0 == 0

    chunk = np.full(512, 0.25, dtype=np.float32)
    for _ in range(20):  # 0.64s speech
        vad.process_chunk(chunk)

    audio, epoch1 = vad.peek_buffer_with_epoch()
    assert len(audio) == 20 * 512
    assert epoch1 == epoch0

    # Mutating returned copy must not alter internal speech buffer
    audio[:] = -99.0
    audio_check, _ = vad.peek_buffer_with_epoch()
    assert float(audio_check[0]) == 0.25

    # Matching epoch trims front and marks _was_trimmed
    assert vad.trim_front(0.32, expected_epoch=epoch1) is True
    assert vad._was_trimmed is True
    assert vad._speech_samples == 10 * 512

    # Force flush increments buffer_epoch and resets _was_trimmed
    flushed = vad.force_flush()
    assert flushed is not None
    assert vad.buffer_epoch == epoch1 + 1
    assert vad._was_trimmed is False

    # Feed new speech utterance and verify stale epoch trim is rejected cleanly
    for _ in range(10):
        vad.process_chunk(chunk)
    before_samples = vad._speech_samples
    assert vad.trim_front(0.16, expected_epoch=epoch1) is False
    assert vad._speech_samples == before_samples
    assert vad._was_trimmed is False


def test_vad_reset_states_explicit_and_silence_gated(monkeypatch):
    conf = {"val": 0.1}
    vad_mod, reset_calls = _load_vad_module(monkeypatch, lambda _t: conf["val"])
    vad = vad_mod.VADProcessor(sample_rate=16000, chunk_duration=0.5)
    vad._silence_state_reset_sec = 2.0
    vad._periodic_state_reset_sec = 5.0
    vad._min_silence_chunks_for_reset = 3

    # Explicit reset_states() calls model.reset_states()
    vad.reset_states()
    assert len(reset_calls) == 1

    # 4 silent chunks of 0.5s -> hits 2.0s idle silence reset
    silent_chunk = np.zeros(8000, dtype=np.float32)
    for _ in range(4):
        vad.process_chunk(silent_chunk)
    assert len(reset_calls) == 2

    # While speaking continuously, periodic threshold does NOT reset mid-utterance
    conf["val"] = 0.9
    vad._audio_since_state_reset = 4.9
    vad.process_chunk(np.full(8000, 0.1, dtype=np.float32))
    assert len(reset_calls) == 2


# ── TranscriptWriter handle & pending cleanup (BUG-54) ──


def test_transcript_writer_disable_closes_handles_and_clears_pending(tmp_path):
    tw = TranscriptWriter(tmp_path)
    tw.write_original(1, "12:00:00", "Hello")
    assert tw._opened is True
    assert len(tw._files) == 3
    assert 1 in tw._pending

    open_fps = [fp for fp in tw._files.values() if fp is not None]
    assert len(open_fps) == 3
    assert all(not fp.closed for fp in open_fps)

    tw.set_enabled(False)
    assert tw.is_enabled() is False
    assert tw._opened is False
    assert tw._files == {}
    assert tw._pending == {}
    assert all(fp.closed for fp in open_fps)

    # write_translation while disabled pops/ignores cleanly without reopening
    tw._pending[2] = ("12:00:01", "stale")
    tw.write_translation(2, "translated")
    assert 2 not in tw._pending
    assert tw._opened is False

    # Re-enabling works cleanly and close() closes everything
    tw.set_enabled(True)
    tw.write_original(3, "12:00:02", "World")
    tw.write_translation(3, "世界")
    reopened_fps = [fp for fp in tw._files.values() if fp is not None]
    tw.close()
    assert all(fp.closed for fp in reopened_fps)
    assert tw._opened is False


# ── AudioCapture bounded mic buffer, clipping & clean restart (BUG-11, BUG-12, BUG-13) ──


def test_audio_capture_mic_buffer_bounding_clipping_and_restart_order(monkeypatch):
    events = []

    class _FakeStream:
        def __init__(self, tag):
            self.tag = tag

        def stop_stream(self):
            events.append(f"stop:{self.tag}")

        def close(self):
            events.append(f"close:{self.tag}")

    class _FakePA:
        def __init__(self):
            events.append("pa:init")

        def terminate(self):
            events.append("pa:terminate")

    ac_mod = _load_audio_capture_module(monkeypatch, _FakePA)
    cap = ac_mod.AudioCapture(sample_rate=16000, chunk_duration=0.032)

    # 1. Bounded mic ring buffer caps at MIC_BUFFER_MAX_SECONDS * sample_rate (32000)
    max_samples = cap._mic_buf_max_samples
    assert max_samples == int(16000 * ac_mod.MIC_BUFFER_MAX_SECONDS)

    for i in range(10):  # push 5.0s total (10 * 8000)
        cap._append_mic_samples(np.full(8000, float(i + 1) / 10.0, dtype=np.float32))
    assert cap._mic_buf_samples == max_samples

    # Popped samples come from the newest tail (not the dropped oldest chunks)
    popped = cap._pop_mic_samples(8000)
    assert len(popped) == 8000
    assert np.allclose(popped, 0.7)
    assert cap._mic_buf_samples == max_samples - 8000

    # Popping more than remaining zero-pads shortfall
    cap._clear_mic_buf()
    cap._append_mic_samples(np.array([0.8, 0.9], dtype=np.float32))
    padded = cap._pop_mic_samples(4)
    np.testing.assert_allclose(padded, [0.8, 0.9, 0.0, 0.0])

    # 2. Live _read_loop mixes loopback + mic and clips summed output to [-1.0, 1.0]
    lb_samples = np.array([0.8, -0.8, 0.2, 0.9] * 128, dtype=np.float32)  # 512 samples
    mic_samples = np.array([0.7, -0.7, 0.3, 0.9] * 128, dtype=np.float32)

    class _StreamOnce:
        def __init__(self, payload: bytes):
            self._payload = payload
            self._sent = False

        def get_read_available(self):
            return 0 if self._sent else len(self._payload) // 4

        def read(self, n, exception_on_overflow=False):
            self._sent = True
            return self._payload

        def stop_stream(self):
            pass

        def close(self):
            pass

    cap2 = ac_mod.AudioCapture(sample_rate=16000, chunk_duration=0.032)
    cap2._native_rate = 16000
    cap2._native_channels = 1
    cap2._mic_native_rate = 16000
    cap2._mic_native_channels = 1
    cap2._device_name = "fixed-dev"
    cap2._stream = _StreamOnce(lb_samples.tobytes())
    cap2._mic_stream = _StreamOnce(mic_samples.tobytes())
    cap2._running = True

    import threading

    t = threading.Thread(target=cap2._read_loop, daemon=True)
    t.start()
    try:
        item = cap2.get_audio(timeout=2.0)
    finally:
        cap2._running = False
        cap2._stop_event.set()
        t.join(timeout=2.0)

    assert item is not None
    mixed, mic_rms = item
    assert mixed.dtype == np.float32
    assert mic_rms is not None and mic_rms > 0.0
    assert float(mixed.max()) <= 1.0
    assert float(mixed.min()) >= -1.0
    np.testing.assert_allclose(mixed[:4], [1.0, -1.0, 0.5, 1.0])

    # 3. _restart_stream closes BOTH loopback & mic streams before pa.terminate()
    events.clear()
    cap._stream = _FakeStream("loopback")
    cap._mic_stream = _FakeStream("mic")
    cap._loopback_disabled = True
    cap._mic_device_name = None
    cap._restart_stream()

    term_idx = events.index("pa:terminate")
    assert events.index("close:loopback") < term_idx
    assert events.index("close:mic") < term_idx

    # 4. _query_current_default is safe on Linux (no nested PyAudio)
    monkeypatch.setattr(sys, "platform", "linux")
    assert cap._query_current_default() is None
