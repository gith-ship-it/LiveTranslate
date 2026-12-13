"""Quick test: capture default WASAPI loopback audio and check if data is non-zero."""

import sys
import time
import numpy as np
import pyaudiowpatch as pyaudio

READ_TIMEOUT_SEC = 5.0


def find_wasapi_host_api(pa):
    """Return WASAPI host API info dict, or None if unavailable."""
    for i in range(pa.get_host_api_count()):
        info = pa.get_host_api_info_by_index(i)
        if "WASAPI" in info["name"]:
            return info
    return None


def find_default_loopback(pa, wasapi):
    """Select the loopback device for the default WASAPI output."""
    if hasattr(pa, "get_default_wasapi_loopback"):
        try:
            return pa.get_default_wasapi_loopback()
        except (OSError, LookupError, RuntimeError) as e:
            print(f"get_default_wasapi_loopback() failed: {e}")

    default_output_idx = wasapi.get("defaultOutputDevice", -1)
    if default_output_idx is None or default_output_idx < 0:
        return None
    default_output = pa.get_device_info_by_index(default_output_idx)
    target_name = default_output["name"]
    for i in range(pa.get_device_count()):
        dev = pa.get_device_info_by_index(i)
        if (
            dev["hostApi"] == wasapi["index"]
            and dev.get("isLoopbackDevice", False)
            and target_name in dev["name"]
        ):
            return dev
    return None


def read_chunk_with_timeout(stream, chunk_frames: int, timeout: float = READ_TIMEOUT_SEC):
    """Poll get_read_available() until chunk_frames are ready or timeout expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if stream.get_read_available() >= chunk_frames:
            return stream.read(chunk_frames, exception_on_overflow=False)
        time.sleep(0.01)
    return None


def main() -> int:
    pa = pyaudio.PyAudio()
    stream = None
    try:
        wasapi = find_wasapi_host_api(pa)
        if wasapi is None:
            print("WASAPI host API not found!")
            return 1

        print(f"WASAPI: {wasapi['name']}")

        for i in range(pa.get_device_count()):
            dev = pa.get_device_info_by_index(i)
            if dev.get("isLoopbackDevice", False):
                print(
                    f"  Loopback: [{i}] {dev['name']} "
                    f"ch={dev['maxInputChannels']} rate={dev['defaultSampleRate']}"
                )

        loopback = find_default_loopback(pa, wasapi)
        if loopback is None:
            print("No default WASAPI loopback device found!")
            return 1

        channels = loopback["maxInputChannels"]
        rate = int(loopback["defaultSampleRate"])
        chunk = int(rate * 0.5)

        print(f"\nCapturing from: {loopback['name']}")
        print(f"Config: {rate}Hz, {channels}ch, chunk={chunk}")

        stream = pa.open(
            format=pyaudio.paFloat32,
            channels=channels,
            rate=rate,
            input=True,
            input_device_index=loopback["index"],
            frames_per_buffer=chunk,
        )

        print(f"\nReading 6 chunks (3 seconds, timeout={READ_TIMEOUT_SEC:.0f}s/chunk)...")
        for i in range(6):
            data = read_chunk_with_timeout(stream, chunk, timeout=READ_TIMEOUT_SEC)
            if data is None:
                print(f"  Chunk {i}: timed out (output silent/idle)")
                continue
            audio = np.frombuffer(data, dtype=np.float32)
            mono = audio.reshape(-1, channels).mean(axis=1) if channels > 1 else audio
            rms = np.sqrt(np.mean(mono**2))
            print(
                f"  Chunk {i}: samples={len(mono)}, rms={rms:.6f}, max={np.abs(mono).max():.6f}"
            )

        print("\nDone.")
        return 0
    finally:
        if stream is not None:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
        pa.terminate()


if __name__ == "__main__":
    sys.exit(main())
