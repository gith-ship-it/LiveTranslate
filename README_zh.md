# LiveTranslate

[English](README.md) | **中文**

Windows 实时音频翻译工具。捕获系统音频（WASAPI loopback）与可选麦克风输入，经本地或云端 ASR 识别后调用 LLM API 翻译，并将结果显示在透明悬浮窗及独立的 OBS 字幕窗口中。

适用于外语视频、直播、语音对话等场景，无需修改播放器，全局音频捕获即开即用。

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![Windows](https://img.shields.io/badge/Platform-Windows-0078d4)
![License](https://img.shields.io/badge/License-MIT-green)

## 截图

![LiveTranslate](screenshot/zh.png)

## 安装视频

[![安装演示](https://img.shields.io/badge/Bilibili-安装演示-00A1D6?logo=bilibili)](https://www.bilibili.com/video/BV1K2Awz6Euw) 适用于看外语视频、直播、ASMR 等场景，也可以语音输入实时并行翻译多种语言。

## 功能特性

- **实时翻译管线**：系统音频与可选麦克风混音经 Silero VAD、子进程隔离的 ASR 引擎与异步 LLM 翻译后实时显示。
- **多内置与 API ASR 引擎**：
  - `Fun-ASR-MLT-Nano-2512`（日语及多语种推荐）、`Fun-ASR-Nano-2512`、`SenseVoiceSmall`（低延迟）
  - `faster-whisper`（支持 `tiny`、`base`、`small`、`medium`、`large-v3` 与 `large-v3-turbo`）
  - `Anime-Whisper`（`litagin/anime-whisper`，日语动画与 Galgame 专用）
  - `NVIDIA Nemotron 3.5 ASR Streaming 0.6B`（支持 `nemo-speech` GGUF、`transformers` 与 `sherpa-onnx` 多后端）
  - `Qwen3-ASR`（`0.6B` / `1.7B`，支持 30 种语言与 22 种中文方言，含台湾国语与粤语，抗背景音乐与中英混说；支持固定版 `llama-server` GGUF Q8_0 Vulkan `b11985`、原生 `transformers>=5.13.0` `-hf` 权重或可选 `sherpa-onnx`）
  - 直连 OpenAI 兼容 ASR API（`/v1/audio/transcriptions`，内置 OpenAI、Groq、SiliconFlow、本地 `NeMo-Speech.cpp`、`whisper.cpp` / `speaches` 及自定义端点预设）
  - 远程 Whisper（通过 HTTP 转发至 `asr_server.py`，见 [REMOTE_ASR.md](REMOTE_ASR.md)）
- **原生繁体中文（`zh-TW` / 繁體中文）支持**：`zh-TW` 作为一级目标语言独立于简体中文（`zh`），中文语音可直接翻译为繁体中文；台湾、香港、澳门 Windows 11 系统默认使用 HuggingFace 下载源、`zh-TW` 目标语言与 `Microsoft JhengHei` 字体。
- **直连 OpenAI 格式翻译 API**：内置常用服务商预设（OpenAI、Gemini、DeepSeek、Groq、OpenRouter、xAI、百炼 Qwen、硅基流动、火山方舟、智谱 GLM、LM Studio、Ollama），支持一键 **测试连接 / 获取模型列表** 以及本地免密钥端点。
- **流式翻译与模型独立配置**：逐字实时输出、结构化 JSON 输出、多轮上下文、按服务商自动适配禁用思考参数，以及请求参数覆盖。
- **低延迟 VAD**：32ms 音频块 + Silero VAD，支持渐进/自适应静音检测与回溯切分。
- **透明悬浮窗与 OBS 字幕窗**：始终置顶、鼠标穿透、可拖拽、14 种配色主题、独立描边字幕窗，以及 `transcripts/` 会话记录自动持久化。
- **Windows 11 与 Blackwell 显卡支持**：自动识别 RTX 5060 Ti 8GB 等 RTX 50 系列（`sm_120`）显卡，安装并校验 CUDA 12.8（`cu128`）版 PyTorch。
- **内置基准测试**：横向对比翻译模型的响应延迟与翻译质量。

## 更新日志

查看 [中文更新日志](i18n/CHANGELOG_zh.md) | [English Changelog](i18n/CHANGELOG_en.md)

## 系统要求

- **操作系统**：Windows 10 / Windows 11（64 位）
- **Python**：3.10–3.12（绿色版无需预装）
- **GPU**（推荐）：NVIDIA 显卡 + CUDA 12.6；Blackwell 架构显卡（`sm_120`，如 RTX 5060 Ti 8GB 及其他 RTX 50 系列）需使用 CUDA 12.8（`cu128`）
- **网络**：可访问翻译 API（或本地 LM Studio / Ollama 等 OpenAI 兼容服务）

## 内置 ASR 引擎与 8GB 显存建议

`install.bat` 与绿色版 `start.bat` 会在单卡和多卡环境下解析 `nvidia-smi`，检测到 Blackwell 架构（`compute_cap >= 12.0`，`sm_120`）时自动安装 PyTorch `cu128`，并在安装完成后校验实际的 CUDA 版本标签。

在 Windows 11 + **RTX 5060 Ti 8GB** 等 8GB 显存显卡上，可按语种和显存余量选择引擎：

| 引擎 | 适用场景 | 运行后端 / 说明 | 典型显存占用（8GB 显卡） |
|------|----------|-----------------|--------------------------|
| `Fun-ASR-MLT-Nano-2512` | 日语及多语种识别（推荐） | FunASR + Qwen3-0.6B（`bf16`/`fp16`） | 约 2.5–3.5 GB |
| `SenseVoiceSmall` | 本地最低延迟，中英日韩 | FunASR 本地 GPU/CPU | 约 1 GB |
| `NVIDIA Nemotron 3.5 ASR Streaming 0.6B` | 流式低延迟多语种识别（80–1120 ms 分块） | `nemo-speech`（GGUF Q8_0）、`transformers>=5.13.0` 或 `sherpa-onnx`（INT8） | 约 1–2 GB |
| `Qwen3-ASR`（`0.6B` / `1.7B`） | 30 种语言 + 22 种中文方言（台湾国语、粤语）、抗 BGM 与中英混说 | `llama-server`（GGUF Q8_0 Vulkan `b11985`）、`transformers>=5.13.0`（`-hf`）或 `sherpa-onnx` | 约 1.8 GB（`0.6B`）/ 约 3.2 GB（`1.7B`） |
| `faster-whisper`（`large-v3-turbo` / `medium`） | 通用多语种识别 | CTranslate2（`int8_float16` 或 `float16`） | `int8_float16` 约 2–3 GB，`float16` 约 3–4 GB |
| `Anime-Whisper` | 日语动画与 Galgame | HuggingFace Transformers | 约 3 GB |
| 直连 OpenAI 兼容 ASR API | 云端或本地 `/v1/audio/transcriptions` | OpenAI、Groq、硅基流动、本地 `NeMo-Speech.cpp` / `whisper.cpp` | LiveTranslate 本地 0 GB 显存 |
| 远程 Whisper | 将识别卸载到另一台 GPU 主机 | HTTP 连接 `asr_server.py` | 本地 0 GB 显存 |

**RTX 5060 Ti 8GB 显存建议**：
- 同时运行游戏、高清视频解码或 OBS 录屏时，优先选择 `Fun-ASR-MLT-Nano-2512`、`SenseVoiceSmall`、`Nemotron 3.5 ASR`、`Qwen3-ASR`（通过固定版 Vulkan `llama-server` `b11985` 运行 GGUF Q8_0，`0.6B` 约 1.8 GB / `1.7B` 约 3.2 GB，无需额外 Python 依赖），或 `faster-whisper`（`large-v3-turbo` / `medium`）并设置计算类型为 `int8_float16`。
- 8GB 显存下不建议与本地 GPU ASR 同时在本机加载大尺寸本地 LLM，可搭配云端翻译 API，或将 ASR 切换为直连 OpenAI 兼容 ASR API（如 Groq `whisper-large-v3-turbo` 或硅基流动 `SenseVoiceSmall`）。

## 快速开始

### 绿色版（免装 Python，推荐）

从 [Releases](https://github.com/gith-ship-it/LiveTranslate/releases) 下载 `LiveTranslate-portable-*.zip`，解压后双击 **`start.bat`**。首次运行会在程序目录内自动下载便携版 Python 3.12 并按显卡安装对应依赖，不向系统盘写入缓存。

### 从源码安装

```bash
git clone https://github.com/gith-ship-it/LiveTranslate.git
cd LiveTranslate
```

双击 **`install.bat`** 一键安装，脚本会自动完成：
1. 检测 Python 3.10–3.12（缺失时通过 `winget` 自动安装）
2. 创建 `.venv` 虚拟环境
3. 检测 NVIDIA 显卡（兼容多卡及 RTX 50 系列 Blackwell `sm_120` 的 CUDA 12.8 `cu128`），安装后自动校验 PyTorch CUDA 版本
4. 安装全部 Python 依赖

安装完成后双击 **`start.bat`** 启动。

更新时双击 **`update.bat`**，脚本会拉取最新代码、通过 `.venv\.livetranslate-ready` 与 `pip check` 校验环境完整性，并同步更新依赖。

<details>
<summary>手动安装</summary>

```bash
python -m venv .venv
.venv\Scripts\activate

# PyTorch（三选一）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126  # CUDA 12.6（RTX 20/30/40）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128  # CUDA 12.8（RTX 50 系列 / Blackwell）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu    # 仅 CPU

# 依赖
pip install -r requirements.txt
pip install "yasbd-lib>=0.15,<1.0"

# 启动
.venv\Scripts\python.exe main.py
```

</details>

## 首次使用

1. 首次启动会弹出设置向导，选择模型下载源与缓存路径（默认 `./models/`）。
   - 中国大陆地区（`zh-CN`、`zh-SG`）默认选择 **ModelScope**。
   - 台湾（`zh-TW`）、香港、澳门及其他海外 Windows 11 系统默认选择 **HuggingFace**，繁体中文系统自动将默认目标语言设为 `zh-TW`（`繁體中文`）。
2. 自动下载所需的 VAD 与 ASR 模型。
3. 下载完成后进入主界面与悬浮字幕窗口。

## 配置翻译 API 与直连 OpenAI ASR

在 **设置 -> 翻译** 标签页新增或编辑模型：
- 从内置服务商预设中选择（OpenAI、Gemini、DeepSeek、Groq、OpenRouter、xAI、百炼 Qwen、硅基流动、火山方舟、智谱 GLM、LM Studio、Ollama），自动填入 API Base 与常用模型名。
- 点击 **测试连接 / 获取模型列表** 验证接口连通性并直接从 `/v1/models` 拉取可用模型。
- 连接本地免密钥服务（LM Studio、Ollama、vLLM 等）时，**API Key** 留空即可。

| 参数 | 示例 |
|------|------|
| API Base | `https://api.deepseek.com/v1` |
| API Key | 你的密钥（本地服务可留空） |
| Model | `deepseek-chat` |
| 代理 | `none` / `system` / HTTP 或 SOCKS5 地址 |

如需使用 **直连 OpenAI 兼容 ASR API**，在 **设置 -> VAD / ASR** 中切换引擎后，可直接选用 OpenAI、Groq、硅基流动、本地 `NeMo-Speech.cpp`、`whisper.cpp` / `speaches` 或自定义预设，并点击 **测试连接** 校验 `/v1/audio/transcriptions` 端点。

## 架构

```
Audio (WASAPI 32ms) -> VAD (Silero) -> ASR Worker / API -> LLM Translation -> Overlay / OBS Subtitle
         ^ 可选麦克风混音
```

```
main.py                  主入口、管线编排与 Qt 界面绑定
├── audio_capture.py     WASAPI loopback 与有界麦克风混音
├── vad_processor.py     Silero VAD（epoch 校验与回溯切分）
├── text_segmentation.py yasbd-lib 分句、回声去重与噪声过滤
├── asr_client.py        主进程 ASR 子进程管理器（Pipe IPC 与超时控制）
├── asr_worker.py        ASR 子进程宿主（CUDA / ONNX 隔离）
├── asr_audio_utils.py   PCM16 WAV 编码、RMS 门控与 Nemotron / Qwen3-ASR 语种标签工具
├── asr_process_utils.py 共享本地服务子进程生命周期（随机端口、健康探测、Win32 Job Object）
├── asr_engine.py        faster-whisper 后端（含 large-v3-turbo）
├── asr_funasr.py        统一 FunASR 模型选择后端
├── asr_sensevoice.py    SenseVoiceSmall 后端
├── asr_funasr_nano.py   Fun-ASR-Nano / Fun-ASR-MLT-Nano 后端
├── asr_anime_whisper.py Anime-Whisper 后端（日语动画/Galgame）
├── asr_nemotron.py      NVIDIA Nemotron 3.5 ASR Streaming 0.6B 多后端适配
├── asr_qwen3.py         Qwen3-ASR (0.6B / 1.7B) 多后端适配（llama-server / transformers / sherpa-onnx）
├── asr_openai.py        直连 OpenAI 兼容 ASR 客户端与预设
├── asr_remote.py        远程 Whisper 客户端（-> asr_server.py，见 REMOTE_ASR.md）
├── translator.py        OpenAI 兼容翻译客户端、服务商预设、连接测试与流式输出
├── model_manager.py     模型下载、完整性校验与缓存管理
├── transcript_writer.py 会话转录实时持久化（原文/译文/双语）
├── subtitle_overlay.py  PyQt6 透明悬浮窗（14 种主题）
├── subtitle_window.py   独立 OBS 描边字幕窗口
├── subtitle_settings.py 字幕窗口设置界面
├── control_panel.py     设置面板 UI（7 个标签页）
├── dialogs.py           设置向导、下载与模型编辑对话框
├── log_window.py        实时日志查看窗口
└── benchmark.py         翻译基准测试
```

## 致谢

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — 基于 CTranslate2 的 Whisper 推理
- [FunASR](https://github.com/modelscope/FunASR) — SenseVoice、Fun-ASR-Nano 与 Fun-ASR-MLT-Nano
- [NVIDIA Nemotron 3.5 ASR Streaming](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) — 流式多语种 RNNT 语音识别
- [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) — 多语种与中文方言语音识别模型（0.6B / 1.7B）
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — 本地 Vulkan GGUF 推理运行时（`llama-server`）
- [Anime-Whisper](https://huggingface.co/litagin/anime-whisper) — 日语动画/Galgame 专用 ASR
- [Silero VAD](https://github.com/snakers4/silero-vad) — 语音活动检测

## Star History

<a href="https://www.star-history.com/?repos=TheDeathDragon%2FLiveTranslate&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/image?repos=TheDeathDragon/LiveTranslate&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/image?repos=TheDeathDragon/LiveTranslate&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/image?repos=TheDeathDragon/LiveTranslate&type=date&legend=top-left" />
 </picture>
</a>

## 许可证

[MIT License](LICENSE)
