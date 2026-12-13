# LiveTranslate

**English** | [中文](README_zh.md)

Real-time audio translation for Windows. Captures system audio (WASAPI loopback) and optional microphone input, runs speech recognition, translates via an LLM API, and displays results in a transparent overlay and an optional OBS subtitle window.

Works with any system audio, including videos, livestreams, and voice chat, with no player modifications required.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![Windows](https://img.shields.io/badge/Platform-Windows-0078d4)
![License](https://img.shields.io/badge/License-MIT-green)

## Screenshot

![LiveTranslate](screenshot/en.png)

## Video

[![Install & Demo](https://img.shields.io/badge/Bilibili-Install%20%26%20Demo-00A1D6?logo=bilibili)](https://www.bilibili.com/video/BV1K2Awz6Euw)

## Features

- **Real-time pipeline**: System audio and optional microphone mix-in go through Silero VAD, isolated ASR workers, async LLM translation, and a transparent overlay.
- **Multiple local and API ASR engines**:
  - `Fun-ASR-MLT-Nano-2512` (recommended for Japanese and multilingual speech), `Fun-ASR-Nano-2512`, and `SenseVoiceSmall`
  - `faster-whisper` (`tiny`, `base`, `small`, `medium`, `large-v3`, and `large-v3-turbo`)
  - `Anime-Whisper` (`litagin/anime-whisper`, tuned for Japanese anime and galgame speech)
  - `NVIDIA Nemotron 3.5 ASR Streaming 0.6B` (`nemo-speech` GGUF, `transformers`, or `sherpa-onnx` runtimes)
  - `Qwen3-ASR` (`0.6B` / `1.7B`, 30 languages + 22 Chinese dialects incl. Taiwanese Mandarin and Cantonese, resilient to BGM and code-switching; runs via pinned `llama-server` GGUF Q8_0 Vulkan `b11985`, native `transformers>=5.13.0` `-hf` weights, or optional `sherpa-onnx`)
  - Direct OpenAI-compatible ASR API (`/v1/audio/transcriptions` presets for OpenAI, Groq, SiliconFlow, local `NeMo-Speech.cpp`, `whisper.cpp` / `speaches`, and custom endpoints)
  - Remote Whisper (`asr_server.py` over HTTP, see [REMOTE_ASR.md](REMOTE_ASR.md))
- **Traditional Chinese (`zh-TW`) support**: `zh-TW` (`繁體中文`) is a first-class target language separate from Simplified Chinese (`zh`), so Mandarin speech can be translated directly to Traditional Chinese. Taiwan, Hong Kong, and Macao Windows 11 locales default to HuggingFace, `zh-TW`, and `Microsoft JhengHei`.
- **Direct OpenAI-compatible translation API**: Built-in provider presets (OpenAI, Gemini, DeepSeek, Groq, OpenRouter, xAI, DashScope/Qwen, SiliconFlow, Volcano Ark, Zhipu GLM, LM Studio, Ollama), **Test Connection / Fetch Models**, and keyless local endpoint support.
- **Streaming display and per-model controls**: Live character-by-character output, structured JSON output, multi-turn context, provider-aware thinking mode controls, and parameter overrides.
- **Low-latency VAD**: 32ms chunks with Silero VAD, progressive and adaptive silence thresholds, and backtrack splitting.
- **Overlay and OBS subtitle window**: Always-on-top, click-through, draggable, 14 color themes, outlined OBS subtitle output, and automatic transcript persistence under `transcripts/`.
- **Windows 11 and Blackwell GPU support**: Automatic CUDA 12.8 (`cu128`) PyTorch installation and verification for RTX 50 series (`sm_120`) GPUs such as the RTX 5060 Ti 8GB.
- **Built-in benchmark**: Compare translation model latency and quality side by side.

## Changelog

See [English Changelog](i18n/CHANGELOG_en.md) | [中文更新日志](i18n/CHANGELOG_zh.md)

## Requirements

- **OS**: Windows 10 or Windows 11 (64-bit)
- **Python**: 3.10 to 3.12 (not needed for the portable build)
- **GPU** (recommended): NVIDIA GPU with CUDA 12.6, or CUDA 12.8 (`cu128`) for Blackwell GPUs (`sm_120`, including RTX 5060 Ti 8GB and other RTX 50 series cards)
- **Network**: Access to a translation API (or a local OpenAI-compatible server such as LM Studio or Ollama)

## Built-in ASR engines and 8 GB VRAM tips

Both `install.bat` and the portable `start.bat` query `nvidia-smi` across single- and multi-GPU setups, auto-detect Blackwell GPUs (`compute_cap >= 12.0`, `sm_120`), install PyTorch `cu128`, and verify the installed CUDA variant afterwards.

On Windows 11 with an 8 GB GPU such as an **RTX 5060 Ti 8GB**, choose an engine based on language and remaining VRAM headroom:

| Engine | Best for | Runtime / notes | Typical VRAM (8 GB GPU) |
|--------|----------|-----------------|-------------------------|
| `Fun-ASR-MLT-Nano-2512` | Japanese and multilingual (recommended) | FunASR + Qwen3-0.6B (`bf16`/`fp16`) | ~2.5-3.5 GB |
| `SenseVoiceSmall` | Lowest local latency, CJK/EN | FunASR local GPU/CPU | ~1 GB |
| `NVIDIA Nemotron 3.5 ASR Streaming 0.6B` | Streaming multilingual ASR (80-1120 ms chunks) | `nemo-speech` (GGUF Q8_0), `transformers>=5.13.0`, or `sherpa-onnx` (INT8) | ~1-2 GB |
| `Qwen3-ASR` (`0.6B` / `1.7B`) | 30 languages + 22 Chinese dialects (Taiwanese Mandarin, Cantonese), BGM & code-switching | `llama-server` (GGUF Q8_0 Vulkan `b11985`), `transformers>=5.13.0` (`-hf`), or `sherpa-onnx` | ~1.8 GB (`0.6B`) / ~3.2 GB (`1.7B`) |
| `faster-whisper` (`large-v3-turbo` / `medium`) | General multilingual ASR | CTranslate2 (`int8_float16` or `float16`) | ~2-3 GB (`int8_float16`), ~3-4 GB (`float16`) |
| `Anime-Whisper` | Japanese anime and galgame | HuggingFace Transformers | ~3 GB |
| Direct OpenAI-Compatible ASR API | Cloud or local `/v1/audio/transcriptions` | OpenAI, Groq, SiliconFlow, local `NeMo-Speech.cpp` / `whisper.cpp` | 0 GB local VRAM in LiveTranslate |
| Remote Whisper | Offloading ASR to another GPU host | HTTP client to `asr_server.py` | 0 GB local VRAM |

**RTX 5060 Ti 8GB VRAM tips**:
- Leave headroom for games, video decoders, or OBS by using `Fun-ASR-MLT-Nano-2512`, `SenseVoiceSmall`, `Nemotron 3.5 ASR`, `Qwen3-ASR` (`0.6B` ~1.8 GB or `1.7B` ~3.2 GB via pinned Vulkan `llama-server` `b11985` GGUF Q8_0 with zero extra pip packages), or `faster-whisper` (`large-v3-turbo` or `medium`) with compute type `int8_float16`.
- Avoid loading a large local LLM on the same 8 GB GPU while running local GPU ASR. Use an API translator or offload ASR via Direct OpenAI-Compatible ASR API (for example, Groq `whisper-large-v3-turbo` or SiliconFlow `SenseVoiceSmall`).

## Quick start

### Portable build (no Python required, recommended)

Download `LiveTranslate-portable-*.zip` from [Releases](https://github.com/gith-ship-it/LiveTranslate/releases), extract it, and double-click **`start.bat`**. The first launch downloads a local portable Python 3.12 and installs GPU-matched dependencies inside the app directory without writing caches to the system drive.

### From source

```bash
git clone https://github.com/gith-ship-it/LiveTranslate.git
cd LiveTranslate
```

Double-click **`install.bat`**. The installer:
1. Detects Python 3.10 to 3.12 (installs via `winget` if missing)
2. Creates a `.venv` virtual environment
3. Detects NVIDIA GPUs (including multi-GPU setups and Blackwell `sm_120` cards for CUDA 12.8 `cu128`) and verifies the installed PyTorch CUDA variant
4. Installs all Python dependencies

Then double-click **`start.bat`** to launch.

To update, double-click **`update.bat`**. It pulls the latest code, checks environment integrity via `.venv\.livetranslate-ready` and `pip check`, and updates dependencies.

<details>
<summary>Manual install</summary>

```bash
python -m venv .venv
.venv\Scripts\activate

# PyTorch (choose one)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126  # CUDA 12.6 (RTX 20/30/40)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128  # CUDA 12.8 (RTX 50xx / Blackwell)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu    # CPU only

# Dependencies
pip install -r requirements.txt
pip install "yasbd-lib>=0.15,<1.0"

# Launch
.venv\Scripts\python.exe main.py
```

</details>

## First launch

1. The setup wizard opens to choose the model hub and cache directory (defaults to `./models/`).
   - Mainland China locales (`zh-CN`, `zh-SG`) default to **ModelScope**.
   - Taiwan (`zh-TW`), Hong Kong, Macao, and other overseas Windows 11 locales default to **HuggingFace** and select `zh-TW` (`繁體中文`) as the initial target language on Traditional Chinese systems.
2. Initial VAD and ASR models download automatically.
3. The overlay and control panel open once the models are ready.

## Translation API and direct OpenAI ASR

Open **Settings -> Translation** and add or edit a model:
- Pick a built-in provider preset (OpenAI, Gemini, DeepSeek, Groq, OpenRouter, xAI, DashScope/Qwen, SiliconFlow, Volcano Ark, Zhipu GLM, LM Studio, or Ollama) to prefill the API base URL and default model.
- Click **Test Connection / Fetch Models** to verify connectivity and load available model IDs from `/v1/models`.
- Leave **API Key** blank for keyless local servers such as LM Studio, Ollama, or local vLLM.

| Parameter | Example |
|-----------|---------|
| API Base | `https://api.deepseek.com/v1` |
| API Key | Your key (leave blank for local servers) |
| Model | `deepseek-chat` |
| Proxy | `none` / `system` / HTTP or SOCKS5 URL |

For **Direct OpenAI-Compatible ASR API**, select it under **Settings -> VAD / ASR**, pick a preset (OpenAI, Groq, SiliconFlow, local `NeMo-Speech.cpp`, local `whisper.cpp` / `speaches`, or Custom), and run **Test Connection** to verify the `/v1/audio/transcriptions` endpoint.

## Architecture

```
Audio (WASAPI 32ms) -> VAD (Silero) -> ASR Worker / API -> LLM Translation -> Overlay / OBS Subtitle
         ^ optional mic mix-in
```

```
main.py                  Entry point, pipeline orchestration, Qt UI wiring
├── audio_capture.py     WASAPI loopback + bounded mic mix-in
├── vad_processor.py     Silero VAD with epoch tracking & backtrack split
├── text_segmentation.py yasbd-lib sentence splitting, echo dedup, noise filter
├── asr_client.py        Main-process ASR worker manager (Pipe IPC, timeouts)
├── asr_worker.py        Subprocess ASR host (CUDA/ONNX isolation)
├── asr_audio_utils.py   PCM16 WAV encoding, RMS gate, Nemotron & Qwen3-ASR tag/lang utils
├── asr_process_utils.py Shared managed-server lifecycle (ephemeral port, health probe, Win32 Job Object)
├── asr_engine.py        faster-whisper backend (including large-v3-turbo)
├── asr_funasr.py        Unified FunASR model selector
├── asr_sensevoice.py    SenseVoiceSmall backend
├── asr_funasr_nano.py   Fun-ASR-Nano / Fun-ASR-MLT-Nano backend
├── asr_anime_whisper.py Anime-Whisper backend (ja anime/galgame)
├── asr_nemotron.py      NVIDIA Nemotron 3.5 ASR Streaming 0.6B adapter
├── asr_qwen3.py         Qwen3-ASR (0.6B / 1.7B) multi-runtime adapter (llama-server / transformers / sherpa-onnx)
├── asr_openai.py        Direct OpenAI-compatible ASR client & presets
├── asr_remote.py        Remote Whisper client (-> asr_server.py, see REMOTE_ASR.md)
├── translator.py        OpenAI-compatible client, presets, connection test, streaming
├── model_manager.py     Model download, verification & cache management
├── transcript_writer.py Session transcript persistence (original/translated/combined)
├── subtitle_overlay.py  PyQt6 transparent overlay (14 themes)
├── subtitle_window.py   Standalone OBS subtitle window
├── subtitle_settings.py Subtitle window settings UI
├── control_panel.py     Settings UI (7 tabs)
├── dialogs.py           Setup wizard, download, and model editor dialogs
├── log_window.py        Real-time log viewer
└── benchmark.py         Translation benchmark
```

## Acknowledgements

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — Whisper inference via CTranslate2
- [FunASR](https://github.com/modelscope/FunASR) — SenseVoice, Fun-ASR-Nano, and Fun-ASR-MLT-Nano
- [NVIDIA Nemotron 3.5 ASR Streaming](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) — Streaming multilingual RNNT ASR
- [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) — Multilingual and Chinese-dialect speech recognition (0.6B / 1.7B)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — Local Vulkan GGUF inference runtime (`llama-server`)
- [Anime-Whisper](https://huggingface.co/litagin/anime-whisper) — Japanese anime and galgame ASR
- [Silero VAD](https://github.com/snakers4/silero-vad) — Voice activity detection

## Star History

<a href="https://www.star-history.com/?repos=TheDeathDragon%2FLiveTranslate&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=TheDeathDragon/LiveTranslate&type=date&theme=dark&legend=top-left&sealed_token=0t-kzcN9leqL-yaHdKcBdHLdLlE6NNHa48RpsLvUM3u2fOiZOYqWfjgplXxAtjk1ZJciSAbzI3gZ4PQqqHrOv4abM1CpOomUymVX6J1zPN-3Ygu0-Xr8Kpj3Xt8jWS05B4tTpuNSmoYqyHipPvKC7lxGfLcOF_zctjqvOka-j9gYWct0oQyJnGjdcZxY" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=TheDeathDragon/LiveTranslate&type=date&legend=top-left&sealed_token=0t-kzcN9leqL-yaHdKcBdHLdLlE6NNHa48RpsLvUM3u2fOiZOYqWfjgplXxAtjk1ZJciSAbzI3gZ4PQqqHrOv4abM1CpOomUymVX6J1zPN-3Ygu0-Xr8Kpj3Xt8jWS05B4tTpuNSmoYqyHipPvKC7lxGfLcOF_zctjqvOka-j9gYWct0oQyJnGjdcZxY" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=TheDeathDragon/LiveTranslate&type=date&legend=top-left&sealed_token=0t-kzcN9leqL-yaHdKcBdHLdLlE6NNHa48RpsLvUM3u2fOiZOYqWfjgplXxAtjk1ZJciSAbzI3gZ4PQqqHrOv4abM1CpOomUymVX6J1zPN-3Ygu0-Xr8Kpj3Xt8jWS05B4tTpuNSmoYqyHipPvKC7lxGfLcOF_zctjqvOka-j9gYWct0oQyJnGjdcZxY" />
 </picture>
</a>

## License

[MIT License](LICENSE)
