# 更新日志

## v2026.12.13.1
- 新增 **Qwen3-ASR (0.6B / 1.7B)** 多后端语音识别引擎 (`asr_qwen3.py`): 零新增 `requirements.txt` 依赖, 支持 30 种语言与 22 种中文方言 (含台湾国语、粤语), 具备抗背景音乐与中英混说能力, 并对短于 0.5 秒的语音自动尾部补零
- 支持三种运行后端 (`auto` 自动优先回退): 1) 固定版 `llama-server` Vulkan `b11985` + GGUF Q8_0 (0.6B 约 1.8GB / 1.7B 约 3.2GB 显存, 推荐 Win11 RTX 5060 Ti 8GB; 下载至 `models/llama-cpp/` 时执行 SHA-256 校验与 zip-slip 路径穿越防护; 通过 `POST /v1/chat/completions` `input_audio` 规避 llama.cpp `/v1/audio/transcriptions` 提示词回显问题 #33075, 同时兼容外部服务接入与 llama.cpp PR #32571 的 `reasoning_content` 语种解析); 2) 原生 `transformers>=5.13.0` `-hf` 权重 (`Qwen/Qwen3-ASR-0.6B-hf` 与 `Qwen/Qwen3-ASR-1.7B-hf`, 支持 HuggingFace 与 ModelScope 双源下载及 SDPA `bf16`/`fp16` 推理); 3) 可选 `sherpa-onnx` CPU 回退 (`OfflineRecognizer.from_qwen3_asr`)
- 抽离共享子进程生命周期模块 `asr_process_utils.py`, 统一 `asr_qwen3.py` 与 `asr_nemotron.py` 的本地服务管理: 随机回环端口分配、回环地址直连绕过代理、健康检查探测、Win32 Job Object 随主进程销毁保护与 Linux `PR_SET_PDEATHSIG` 清理
- 控制面板与 `model_manager.py` 集成 Qwen3-ASR 完整配置与缓存管理: 支持切换 0.6B/1.7B 规格、选择推理后端、一键下载 GGUF + 运行时或 HF/MS 权重、配置外部服务地址与可选 API Key (自动从设置日志脱敏), 以及统一的缓存状态显示与删除清理

## v2026.12.13
- 新增 **NVIDIA Nemotron 3.5 ASR Streaming 0.6B** 语音识别引擎 (`nvidia/nemotron-3.5-asr-streaming-0.6b`): 支持 80/160/320/560/1120 ms 流式分块延迟配置 (默认 560 ms), 适配 `nemo-speech` (GGUF Q8_0)、`transformers>=5.13.0` 与 `sherpa-onnx` (INT8) 三种运行后端, 纳入子进程隔离与缓存管理
- 新增 **直连 OpenAI 兼容 ASR API** (`/v1/audio/transcriptions`): 内置 OpenAI、Groq (`whisper-large-v3-turbo`)、硅基流动 (`SenseVoiceSmall`)、本地 `NeMo-Speech.cpp`、本地 `whisper.cpp` / `speaches` 与自定义预设, 支持连接测试、静音 RMS 门控、`no_speech_prob` 幻觉过滤, 以及 `verbose_json` 失败自动降级 `json` (兼容 `gpt-4o-transcribe` / `gpt-4o-mini-transcribe`)
- `faster-whisper` 原生新增 `large-v3-turbo` 模型选项 (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`), 与 `Fun-ASR-MLT-Nano-2512` 等引擎在 8GB 显存显卡上运行更从容
- 翻译模型编辑对话框新增 **直连 OpenAI 格式服务商预设** (OpenAI、Gemini、DeepSeek、Groq、OpenRouter、xAI、百炼 Qwen、硅基流动、火山方舟、智谱 GLM、LM Studio、Ollama) 与 **测试连接 / 获取模型列表** 按钮; 本地免密钥端点允许 `api_key` 留空, 清理配置与源码中的硬编码密钥
- 全面支持 **繁体中文 (`zh-TW` / 繁體中文)** 与台湾 Windows 11 默认体验: `zh-TW` 独立于简体中文 (`zh`) 列为一级目标语言, 中文语音可直接翻译为繁体中文; 台湾/香港/澳门系统默认使用 HuggingFace 下载源、`zh-TW` 目标语言与 `Microsoft JhengHei` 字体; `yasbd-lib` 新增全角中文逗号切分与按文字体系区分短句缓冲
- 完善 **Windows 11 + RTX 5060 Ti 8GB (Blackwell `sm_120`, CUDA 12.8 `cu128`)** 安装与更新流程: `install.ps1` 与便携版 `build_release.ps1` 支持多卡 `nvidia-smi` 与 `InvariantCulture` 算力解析, 自动安装并校验 `cu128` 版 PyTorch; `requirements.txt` 补齐 `httpx[socks]` 代理依赖; `update.bat` 新增 `.venv\.livetranslate-ready` 完整标记与 `pip check` 校验
- 修复直播/长时运行稳定性问题: 音频捕获增加有界麦克风缓冲、削波保护与设备热切换清理; VAD 增加 segment epoch 校验与静音门控状态重置; `ASRClient` 修复关闭/终止时的锁死锁与管道异常处理; worker 子进程注册 Windows CUDA DLL 路径并修正 CPU `compute_type` 映射; 修复 `asr_server.py` `cuda:N` 解析、远程 ASR 错误透传与客户端回收、`Fun-ASR-Nano` `attention_mask`/`llm_dtype` 保留与 ISO-639 提示词映射
- 修复翻译客户端、缓存检测与转录持久化细节: 线程安全统计每次调用的 token 用量、切换目标语言清空历史、`no_system_role` 多轮角色交替、收窄 `stream_options` 降级条件至 400/422、默认 `max_retries=0`、非流式 `translate_iter` 捕获 `RepetitionError`; 严格校验 ModelScope/HF 缓存完整性并去重 ModelScope 1.38+ 目录大小; 禁用转录持久化时及时关闭文件句柄
- 工程重构与自动化 CI: 将分句、语种归一化、回声重叠去重与噪声过滤从 `main.py` 抽离至 `text_segmentation.py`; 新增 GitHub Actions CI (`.github/workflows/ci.yml`, 运行 `ruff` 与 `pytest`), 并将 `.github/workflows/release.yml` 便携版发布挂钩测试门禁与自动生成 Release Notes

## 2026-08-17
- 增量 ASR 的分句库从 PySBD 切换到 yasbd-lib (#37): API 兼容无行为变化, 新增韩语等 17 种语言的原生分句规则 (此前韩语回退英语规则), 长文本分割速度大幅提升
- 修复 DeepSeek 默认开启思考模式导致翻译返回空、界面显示原文的问题 (#38): DeepSeek 需要 thinking.type=disabled 才能关闭思考, 此前发送的 enable_thinking=false 是 Qwen 风格参数对其无效; 模型编辑对话框新增「禁用思考」风格选择 (自动识别 / DeepSeek·火山方舟·GLM / Qwen·百炼·硅基流动 / vLLM·SGLang 自部署 / OpenAI·Grok reasoning_effort / 不发送), 自动识别对 OpenAI 等会拒绝未知参数的官方端点不再乱发参数; 思考耗尽 token 返回空时输出诊断日志
- 修复高 DPI 缩放 (150%+) 下设置窗口超出屏幕、确定/取消按钮点不到的问题 (#39): 模型编辑对话框与控制面板各标签页改为按需滚动, 窗口高度自动限制在屏幕可用范围内
- 安装与更新不再向系统盘写入下载缓存: 便携版的 uv 缓存和托管 Python 移入程序目录, install/update 脚本的 pip 缓存与临时文件移入项目目录, 装完自动清理

## 2026-07-11
- 修复 Fun-ASR-Nano 首次加载时 Qwen3-0.6B 权重下载被 180 秒超时打断的问题 (#32): 权重改为在模型下载阶段提前获取, ASR worker 启动不再等待大文件下载
- 修复 ModelScope 1.38+ 缓存位置变化导致模型漏检的问题 (#32, #33): 兼容各版本 SDK 的全部缓存目录布局, 升级 SDK 后不再重复下载已有模型
- Qwen3-0.6B 权重支持从 ModelScope 下载, ModelScope 源用户不再被迫走 HuggingFace (#33)

## 2026-06-20
- 新增「远程 Whisper」ASR 引擎: 把语音识别外包到带 GPU 的另一台机器 (附 `asr_server.py` 服务端), 无 GPU 的机器也能实时识别
- 新增「WebID 身份核验」翻译提示词预设: 针对视频核验场景调优用词
- ASR 改为子进程隔离运行: worker 崩溃/超时自动重启, 内存增长到阈值自动回收, 识别故障不再拖垮界面
- 字幕窗口支持鼠标穿透 (#28): 字幕设置里新增开关, 托盘菜单可「字幕鼠标穿透」快速切换, 开启后点击直达背后窗口 (此时中键拖动失效, 先关穿透再移动)

## 2026-05-10
- 新增「导出到文件」: 支持原文 / 译文 / 原文+译文 三种格式, 悬浮窗右键菜单与托盘菜单均可触发
- 新增「转录持久化」(默认开启): 每次会话自动在 `transcripts/` 下创建 3 份文件 (原文 / 译文 / 全部), 每段识别结果实时追加写入, 不再受悬浮窗 50 条上限丢失早期文本
- 设置面板「缓存」标签新增「转录持久化」分组: 开关 + 打开转录文件夹按钮
- 新增内存占用上限保护: RSS 超过 4096MB 时弹托盘通知提示重启 (ASR 后端存在 native 侧工作区/缓存, Python GC 与 `torch.cuda.empty_cache` 不一定能回收)
- 日志新增 `MEM[asr#/tick]` 行: 每次真实 ASR 调用后输出 RSS / GPU(alloc/reserved) / 音频时长 / overlay 消息数 / VAD buffer 长度, 便于排查内存问题

## 2026-04-20
- 移除 Qwen3-ASR 引擎 (ONNX + GGUF 方案兼容性较差, 相关模型文件和 llama.cpp 运行时依赖一并清理)
- 模型配置新增「高级参数」: `temperature` / `top_p` / `max_tokens` / `frequency_penalty` / `presence_penalty` / `seed`, 每项独立「覆盖」开关, 未勾选时使用服务端默认值
- 模型配置新增 `extra_body` (JSON): 供应商专有参数透传, 如 `thinking_budget`、`reasoning_effort` 等, 保存时自动校验 JSON 格式
- 修复 Anime-Whisper 模型未缓存时下载对话框静默无动作的问题
- 修复设置面板「更新日志」Tab 空白 (正则匹配 H3 但文件用 H2, 3 月加入功能起就失效)

## 2026-04-18
- 新增 ASR 引擎: Anime-Whisper (litagin/anime-whisper), 日语动画/Galgame 特化, 擅长识别喘息/叹息等非语言发声
- 修复 HF 缓存检测误判: 下载中断留下的空目录不再被认为"已缓存"

## 2026-03-31
- 管道线程拆分: 原 capture+VAD+ASR 单线程改为 capture 与 ASR 两条独立线程, 长句 ASR 不再阻塞 RMS/VAD 条实时更新
- ASR 调度新增有界队列 (16 段), 队列满时丢弃最旧的 interim 段, 避免堆积导致延迟

## 2026-03-26
- 默认翻译提示词优化: 新增 ASR 纠错规则 (识别错别字/同音字时尽量按上下文修正)、流畅性规则 (避免逐字直译)

## 2026-03-25
- 样式标签新增「重置窗口位置」按钮: 字幕窗口回到 (100,100), 主悬浮窗回到屏幕右下角
- 字幕窗口默认位置从屏幕底部居中改为 (100,100), 最小高度调整为 200px
- 窗口位置恢复时校验是否在可见屏幕范围内 (使用 availableGeometry 排除任务栏), 高度变化后 clamp 到屏幕边界

## 2026-03-24
- 字幕窗口: 超长文本自动换行显示(不再分段), 背景高度平滑动画, 文字渲染 Pixmap 缓存
- 主悬浮窗/字幕窗口: 位置和大小自动记忆, 重启后恢复
- 主悬浮窗: 精简模式切换动画
- 设置: 移除配置文件 key 白名单限制

## 2026-03-23
- 品牌更名 LiveTrans → LiveTranslate
- 模型配置新增: 流式传输、结构化输出、上下文数、禁用思考(默认开启)
- 翻译结果流式逐字显示
- 提示词优化: 禁止多候选翻译, 编辑即时生效
- 模型重复输出检测与提示
- ASR 引擎标注[准确]/[快速]
- 设置面板新增更新日志 Tab
