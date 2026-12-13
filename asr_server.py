"""
Remote ASR server for LiveTranslate, using faster-whisper.

Run this on a machine with a GPU, then point LiveTranslate's "Remote Whisper"
engine at it (Settings -> VAD/ASR -> Remote ASR Server URL). The client
(asr_remote.py) POSTs raw float32 PCM (16 kHz mono) to /transcribe and gets
back the transcription as JSON.

    pip install faster-whisper fastapi uvicorn numpy
    python asr_server.py --host 0.0.0.0 --port 8765 --model large-v3 --device cuda --compute-type float16

Notes:
- For CUDA, faster-whisper/CTranslate2 needs the CUDA 12 cuBLAS and cuDNN 9
  libraries on the library path (e.g. `pip install nvidia-cublas-cu12
  nvidia-cudnn-cu12`, or a system CUDA install).
- The model is downloaded from Hugging Face on first run; set the HF_ENDPOINT
  env var to a mirror if direct access is slow.
"""

import argparse
import asyncio
import logging
import struct
import time

import numpy as np
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel
import uvicorn

log = logging.getLogger("ASR-Server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

app = FastAPI(title="Remote ASR Server")
_model: WhisperModel = None
# Serialize GPU access: the model can only run one transcription at a time.
_gpu_lock = asyncio.Lock()


_CPU_UNSUPPORTED_COMPUTE_TYPES = frozenset(
    {"float16", "int8_float16", "bfloat16", "int8_bfloat16"}
)


def _parse_device(device: str, device_index: int | None = None) -> tuple[str, int]:
    """Parse 'cuda:N' into ('cuda', N) for faster-whisper / CTranslate2."""
    raw = str(device or "cpu").split(" (", 1)[0].strip()
    if raw.startswith("cuda:"):
        idx = int(raw.split(":", 1)[1].strip())
        if idx < 0:
            raise ValueError(f"Invalid CUDA device index: {device!r}")
        return "cuda", idx if device_index is None else device_index
    return raw, 0 if device_index is None else device_index


@app.on_event("startup")
def load_model():
    global _model
    args = app.state.args
    device, device_index = _parse_device(
        args.device, getattr(args, "device_index", None)
    )
    compute_type = args.compute_type
    if device == "cpu" and compute_type in _CPU_UNSUPPORTED_COMPUTE_TYPES:
        log.info(
            f"Mapping unsupported CPU Whisper compute_type {compute_type!r} -> 'int8'"
        )
        compute_type = "int8"
    device_desc = f"{device}:{device_index}" if device == "cuda" else device
    log.info(
        f"Loading model: {args.model} on {device_desc} ({compute_type}, "
        f"vad_filter={bool(getattr(args, 'vad_filter', False))})"
    )
    _model = WhisperModel(
        args.model,
        device=device,
        device_index=device_index,
        compute_type=compute_type,
    )
    log.info(f"Model ready: {args.model}")


def _parse_request(request_body: bytes):
    """Decode the wire format: [uint32 lang_len][lang utf-8][float32 PCM]. Raises
    ValueError on any malformed/attacker-supplied body so the caller returns 400."""
    if len(request_body) < 4:
        raise ValueError("request too short")
    lang_len = struct.unpack("<I", request_body[:4])[0]
    if 4 + lang_len > len(request_body):
        raise ValueError("language length exceeds body")
    language = (
        request_body[4 : 4 + lang_len].decode("utf-8", errors="replace")
        if lang_len > 0
        else None
    )
    if language in ("auto", ""):
        language = None
    audio_bytes = request_body[4 + lang_len :]
    if len(audio_bytes) % 4 != 0:
        raise ValueError("audio byte length is not a multiple of 4")
    return language, np.frombuffer(audio_bytes, dtype=np.float32)


def _run_transcription(audio: np.ndarray, language, vad_filter: bool = False):
    kwargs = {
        "language": language,
        "beam_size": 5,
        "vad_filter": vad_filter,
    }
    if vad_filter:
        kwargs["vad_parameters"] = dict(min_silence_duration_ms=500)
    segments, info = _model.transcribe(audio, **kwargs)
    text_parts = [seg.text.strip() for seg in segments]
    return " ".join(text_parts).strip(), info.language


@app.post("/transcribe")
async def transcribe(request: Request):
    """Accept raw float32 PCM audio at 16kHz mono. Return transcription."""
    request_body = await request.body()
    try:
        language, audio = _parse_request(request_body)
    except (ValueError, struct.error) as e:
        return JSONResponse({"error": f"bad request: {e}"}, status_code=400)

    if audio.size == 0:
        return {"text": None, "language": language or "unknown", "elapsed": 0.0}

    duration = len(audio) / 16000
    t0 = time.time()
    vad_filter = bool(getattr(getattr(app.state, "args", None), "vad_filter", False))
    # Run the blocking GPU call off the event loop, one at a time.
    async with _gpu_lock:
        full_text, detected_lang = await run_in_threadpool(
            _run_transcription, audio, language, vad_filter
        )
    elapsed = time.time() - t0

    log.info(
        f"Transcribed {duration:.1f}s audio in {elapsed:.2f}s: "
        f"[{detected_lang}] {full_text[:80]}"
    )

    if not full_text:
        return {"text": None, "language": detected_lang, "elapsed": elapsed}

    return {
        "text": full_text,
        "language": detected_lang,
        "language_name": detected_lang,
        "elapsed": elapsed,
    }


@app.get("/health")
async def health():
    return {"status": "ok", "model": app.state.args.model}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Remote ASR Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address")
    parser.add_argument("--port", type=int, default=8765, help="Bind port")
    parser.add_argument("--model", default="medium", help="Whisper model size")
    parser.add_argument(
        "--device", default="cuda", help="Device: cuda, cuda:N, or cpu"
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=None,
        help="CUDA device index (overrides index in --device cuda:N)",
    )
    parser.add_argument("--compute-type", default="float16", help="Compute type")
    parser.add_argument(
        "--vad-filter",
        action="store_true",
        default=False,
        help="Enable server-side VAD filter (disabled by default; clients already run VAD)",
    )
    args = parser.parse_args()

    app.state.args = args
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
