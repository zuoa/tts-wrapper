# Qwen3-TTS Studio (`tts-wrapper`)

开源 **Qwen3-TTS（千问 3 TTS）** 语音克隆与语音合成服务，内置现代化 Web 管理界面与 OpenAI 兼容 API，专为 **NVIDIA Jetson Orin (JetPack 6.x)** 及通用 GPU 服务器容器化部署打造。

---

## 核心特性

1. **模型下载与多镜像源支持**
   - 默认推荐模型：**`Qwen/Qwen3-TTS-12Hz-0.6B-Base`**（同时支持 `1.7B-Base` 及任意自定义 HF 仓库）。
   - 支持一键切换 **Hugging Face 中国镜像站 (`https://hf-mirror.com`)**、**Hugging Face 官方 (`https://huggingface.co`)** 或自定义私有镜像。
   - Web 页面实时展示按文件/字节统计的下载进度，下载完成后自动加载或手动按需切换/卸载释放显存。

2. **智能音色制作（支持长语音如 1 分钟上传）**
   - 支持上传 **3–65 秒**（如 1 分钟）清晰人声（WAV / MP3 / M4A / FLAC / OGG / WebM），也支持在网页端使用**麦克风直接录音**。
   - 自动统一转码为 24kHz 单声道并峰值归一化；对长音频基于能量 VAD + 信噪比评分**自动智能截取最清晰的 10–15 秒参考片段**（也支持手动指定起止秒数）。
   - 支持填写参考文本（`ref_text`，ICL 高保真克隆），留空时自动回退至 **X-Vector 免文本模式**；预留可插拔 ASR 接口（`none` / `faster_whisper` / `openai_api`）。
   - 自动缓存 `voice_clone_prompt`，同一音色多次合成无需重复提取声纹特征。

3. **一体化 Web 控制台**
   - **发音测试（Playground）**：选择音色、输入文本、调节语种（10 种语言 + Auto）/格式/语速，在线播放、下载并查看音频时长 / 推理耗时 / RTF 指标。
   - **音色工坊（Voices）**：上传/录音制作音色、双试听（截取参考片段 / 原始音频）、编辑参考文本、管理与删除音色。
   - **模型中心（Models）**：切换镜像源、实时下载模型、加载/卸载推理模型。
   - **API 接入指南（API Docs）**：自动带入当前音色 ID 的 OpenAI SDK & cURL 代码片段，并集成 `/docs` Swagger 交互文档。

4. **最佳实践 API 服务**
   - **OpenAI TTS 兼容**：`POST /v1/audio/speech`（可直接使用官方 `openai` Python/Node SDK，传入 `voice_id` 或音色名称）。
   - **音色/模型完整 RESTful API**：`/v1/voices`、`/v1/models`、`/v1/tts/synthesize`。
   - 支持可选 Bearer / `X-API-Key` 鉴权（设置 `TTS_API_KEYS` 即开启）、`X-Request-Id` 追踪、统一 OpenAI 错误格式、`/healthz` & `/readyz` 容器探针。

5. **Jetson Orin (JetPack 6.x) Docker 化部署**
   - 专属 ARM64 L4T R36.4 多阶段 `Dockerfile`（保留 L4T CUDA PyTorch，避免 pip 覆盖成 CPU 版本）。
   - `docker-compose.yml` 已预配置 `runtime: nvidia`、`ipc: host`、统一内存调优与模型/音色持久化挂载。

---

## 快速部署：Jetson Orin (JetPack 6.x / L4T R36.x)

### 1. 检查 Jetson 环境
```bash
chmod +x scripts/jetson_check.sh
./scripts/jetson_check.sh
```
确保 `docker info` 中存在 `nvidia` runtime。

### 2. 复制并按需调整环境变量
```bash
cp .env.example .env
# 默认已配置：
#   HF_ENDPOINT=https://hf-mirror.com
#   TTS_DEFAULT_MODEL=Qwen/Qwen3-TTS-12Hz-0.6B-Base
```

### 3. 直接拉取远程镜像启动容器（无需在 Jetson 本机构建）
GitHub Actions 会在每次推送到 `main` 分支或发布 `v*.*.*` Tag 时自动构建并推送镜像到 GHCR：
- **Jetson Orin (ARM64)**：`ghcr.io/zuoa/tts-wrapper:jetson-latest`
- **x86_64 CUDA**：`ghcr.io/zuoa/tts-wrapper:cuda-latest`

```bash
docker compose pull
docker compose up -d
```
> 若仓库为私有仓库，首次拉取前请先登录 GHCR：`echo $GHCR_TOKEN | docker login ghcr.io -u zuoa --password-stdin`；若仓库为公开仓库，请在 GitHub 仓库右侧 **Packages** 中将 `tts-wrapper` 设为 Public 即可免登录拉取。

启动后访问：
- Web 控制台：`http://<JETSON_IP>:8000`
- Swagger API 文档：`http://<JETSON_IP>:8000/docs`

> **显存建议**：
> - **Orin Nano 8GB / Orin NX 16GB**：推荐使用默认的 `Qwen/Qwen3-TTS-12Hz-0.6B-Base`（`bfloat16` 下显存占用约 2GB 左右）。
> - **AGX Orin 32GB / 64GB**：可流畅运行 `0.6B-Base` 与 `1.7B-Base`。
> - 如需提前离线下载模型权重到 `./data/models`，可运行：
>   ```bash
>   python3 scripts/download_model.py --source mirror --repo Qwen/Qwen3-TTS-12Hz-0.6B-Base
>   ```

### x86_64 CUDA GPU 服务器部署
```bash
docker compose -f docker-compose.cuda.yml pull
docker compose -f docker-compose.cuda.yml up -d
```

---

## 本地开发与调试（无需 GPU 亦可测试完整流程）

```bash
# 1. 创建虚拟环境并安装基础依赖（Mock 引擎模式无需下载大模型即可体验全部 UI & API）
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# 2. 启动后端（Mock 模式）
PYTHONPATH=backend TTS_ENGINE=mock uvicorn app.main:app --reload --port 8000

# 3. 另开终端启动前端开发服务器
cd frontend && npm install && npm run dev
```

打开 `http://localhost:5173` 即可调试前端（API 请求会自动代理到 `http://localhost:8000`）。

若本机拥有 GPU 并希望运行真实模型，请安装 `qwen-tts` 后以 `TTS_ENGINE=qwen3` 启动：
```bash
pip install -r requirements.txt
PYTHONPATH=backend TTS_ENGINE=qwen3 HF_ENDPOINT=https://hf-mirror.com uvicorn app.main:app --port 8000
```

---

## 第三方 API 调用示例

### 使用 OpenAI Python SDK
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="YOUR_API_KEY",  # 未设置 TTS_API_KEYS 时可填任意字符串
)

with client.audio.speech.with_streaming_response.create(
    model="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    voice="voice_xxxxxxxxxxxx",  # 或直接填写已创建的音色名称
    input="你好，欢迎使用千问 3 开源语音克隆服务。",
    response_format="wav",
    extra_body={"language": "Chinese"},
) as response:
    response.stream_to_file("hello.wav")
```

### 上传 1 分钟音频制作音色
```bash
curl -X POST "http://localhost:8000/v1/voices" \
  -F "file=@./my_voice_1min.wav" \
  -F "name=我的声音" \
  -F "language=Chinese" \
  -F "auto_clip=true" \
  -F "target_clip_seconds=12" \
  -F "ref_text=可选：参考音频文本"
```

### 从中国镜像下载并加载默认模型
```bash
curl -X POST "http://localhost:8000/v1/models/download" \
  -H "Content-Type: application/json" \
  -d '{
    "repo_id": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "source": "mirror",
    "auto_load": true
  }'
```

---

## 目录结构

```text
tts-wrapper/
├── Dockerfile                 # Jetson Orin (JetPack 6 / L4T R36.4) 多阶段镜像
├── Dockerfile.cuda            # x86_64 CUDA 通用镜像
├── docker-compose.yml         # Jetson Orin 一键启动配置
├── docker-compose.cuda.yml    # x86_64 CUDA 一键启动配置
├── requirements.txt           # x86_64 依赖
├── requirements-jetson.txt    # Jetson Orin 依赖（保护 L4T CUDA PyTorch）
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI 应用入口 & SPA 静态托管
│   │   ├── config.py          # 环境变量配置
│   │   ├── auth.py            # 可选 Bearer API Key 鉴权
│   │   ├── schemas.py         # Pydantic 数据模型
│   │   ├── routers/           # health / models / voices / speech 路由
│   │   └── services/          # audio_processor / asr / voice_store / model_manager / tts_engine
│   └── tests/                 # Pytest 单元与端到端 API 测试
├── frontend/                  # React + TypeScript + Tailwind CSS Web UI
└── scripts/
    ├── download_model.py      # 离线预下载模型脚本
    └── jetson_check.sh        # Jetson Orin 环境检查脚本
```
