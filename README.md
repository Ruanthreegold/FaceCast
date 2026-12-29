<div align="center">

# FaceCast · 识面

**纯本地 AI 视频人脸识别与自动分类整理工具**  
**Local AI Video Organizer by Face Recognition — Sort, Cluster & Manage Untitled Videos into Folders**

<p>
  <a href="#简体中文">简体中文</a> ·
  <a href="#english">English</a>
</p>

![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows-blue)
![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB)
![AI](https://img.shields.io/badge/Face%20AI-InsightFace%20ArcFace-22c55e)
![Privacy](https://img.shields.io/badge/Privacy-100%25%20Offline-a855f7)
![License](https://img.shields.io/badge/License-MIT-slate)

</div>

---

<a id="简体中文"></a>

## 简体中文

### 为什么需要「识面 FaceCast」？

当你整理大量本地视频（创作者合集、访谈、自媒体素材、或各种无标题 / 乱码 / 机翻中文的影片）时，常见痛点有三个：

1. **文件名完全没有人物信息**：浏览器插件下载的文件往往只带乱码或机翻标题，传统靠文件名/编号的刮削器直接失效。
2. **重型媒体库太麻烦**：很多本地媒体管理系统需要部署 Docker、建数据库，只在网页里打标签，**并不会帮你把硬盘上的物理文件夹整理干净**。
3. **冷启动很痛苦**：一开始根本没建好分类文件夹，面对几十上百个未命名视频，手动打开辨认极耗时。

**识面（FaceCast）** 专注解决这三件事：**100% 本地离线运行、零数据上传、可视化人脸对比、直接整理硬盘一级/二级物理文件夹，且每一步均可一键撤销。**

---

### 核心功能一览

| 核心能力 | 亮点说明 |
| --- | --- |
| **🧠 本地高精度人脸识别** | 内置 `InsightFace`（`buffalo_l` / ArcFace 512 维特征），自动跨视频均匀抽帧、过滤异性/配角干扰；采用 **20 向量多角度多样性精选** + 质心联合评分，并持久化本地增量缓存，新影片秒级扫描。 |
| **📁 自动分类与二级目录** | 同时兼容**一级人物目录**（`根目录/人物A/`）与**二级分类目录**（`根目录/地区或风格/人物A/`），支持原生系统目录选择框随时切换片库；极简单头像卡片 + 点击弹出 **4 视角高清画廊**，肉眼 1 秒核对。 |
| **📷 照片建库 & 🧩 零预设聚类** | 不用先找视频！拖入 **1–5 张清晰照片** 即可秒建人物特征；哪怕一个文件夹都没提前建，也可开启 **零预设全量人脸聚类**，自动把散落视频按人脸分组，看头像起一次名即整组一键归类。 |
| **🔍 库内查相似 & 一键合并** | 自动比对已有目录之间的人脸特征，轻松找出 `_待命名` 或重复目录，一键合并影片、字幕与参考照并自动融合双方特征缓存。 |
| **📜 移动记录 & ↩ 一键撤销** | 仅执行无损移动（自动附带同名 `.vtt` / `.srt` / `.ass` 字幕文件），移动前自动检测重名冲突；所有批次完整记录在 `history.json`，随时**一键无损撤回原位置**，绝不误删文件。 |
| **⚡ 多线程链接下载（读元数据）** | 可选内置 `yt-dlp` 下载入口，下载前自动解析原站 `cast / uploader / channel` 元数据并推荐对应目录，从源头避免机翻丢人物名；支持 **多任务并行（1–4 并发）× 单视频多线程分片（4–16 线程）** + 自动调用 `aria2c`（如本机已安装）与代理/浏览器 Cookies 配置。 |

---

### 与传统方案的定位对比

| 特性 | 识面 FaceCast | 传统文件名/编号刮削器 | 重型网页媒体库（如 Stash / Emby） |
| --- | :---: | :---: | :---: |
| 无标题 / 机翻视频按人脸自动归类 | ✅ 原生支持 | ❌ 失效 | 需额外折腾 Docker / 第三方插件 |
| 直接整理硬盘真实物理文件夹（支持二级） | ✅ 核心能力 | 部分支持 | ❌ 默认只做数据库软标签 |
| 单张照片快速建库 + 零预设全量聚类 | ✅ 内置 | ❌ | ❌ |
| 移动历史记录 & 一键撤销 | ✅ 内置 | 极少支持 | 不适用 |
| 部署门槛 | 双击即开（零 Docker） | 中 | 较高 |

---

### 支持的目录结构（一级 + 二级混用）

```text
你的影片根目录/
├── 分类A（如 地区 / 风格）/       # 包含子目录时自动识别为一级分类
│   ├── Creator A/               # 二级人物目录 → 逻辑路径：分类A/Creator A
│   └── Creator B/
├── Creator C/                   # 一级人物目录（可与二级完美共存）
├── _未分类-待整理/               # 以 "_未分类" 开头的目录自动纳入待扫描队列
└── new_video.mp4                # 根目录新影片自动待归类
```

---

### 快速开始

#### 前置环境
- **Python 3.10 / 3.11**（推荐配合 [uv](https://github.com/astral-sh/uv) 秒装依赖）
- **FFmpeg**（用于快速抽帧与视频封装）

#### macOS 启动

```bash
# 1. 安装 FFmpeg（如未安装）
brew install ffmpeg

# 2. 创建虚拟环境并安装依赖
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. 启动（或直接双击根目录下的「启动识面-FaceCast.command」）
python backend/server.py
```

浏览器打开 `http://127.0.0.1:8765` 即可使用。

#### Windows 启动

1. 安装 **Python 3.11**（勾选 `Add python.exe to PATH`）和 **FFmpeg**（终端执行 `winget install -e --id Gyan.FFmpeg`）。
2. 直接双击 **`Windows启动-FaceCast.bat`** —— 脚本会自动创建 `.venv_win`、安装依赖并打开浏览器。
3. **NVIDIA 显卡加速（可选）**：首次运行后，在项目目录终端执行：
   ```bat
   .venv_win\Scripts\pip uninstall -y onnxruntime && .venv_win\Scripts\pip install onnxruntime-gpu
   ```
   程序会自动检测并启用 `CUDAExecutionProvider`，识别速度提升 5–10 倍。

> 首次执行人脸识别时会自动下载约 280 MB 的 `buffalo_l` 本地模型至 `data/models/`，后续全程 100% 离线运行。

---

### 项目结构

```text
FaceCast/
├── backend/
│   ├── server.py               # FastAPI 本地服务与 REST API
│   ├── face_engine.py          # InsightFace 20 向量多角度提取、增量缓存、聚类与库内查重
│   ├── file_ops.py             # 跨平台目录选择、二级路径管理、无损移动、合并与一键撤销
│   └── downloader.py           # 多线程 yt-dlp 元数据解析与并发下载队列
├── frontend/
│   └── index.html              # 零构建暗黑单页应用（纯 HTML/CSS/Vanilla JS）
├── data/                       # 本地模型、特征缓存、头像与移动历史（已加入 .gitignore）
├── requirements.txt            # 跨平台依赖清单
├── 启动识面-FaceCast.command    # macOS 双击启动器
└── Windows启动-FaceCast.bat    # Windows 一键安装与启动器
```

---

<a id="english"></a>

## English

### What is FaceCast?

**FaceCast (识面)** is a **100% local, privacy-first AI video organizer** powered by **InsightFace (ArcFace)**, **FFmpeg**, and **FastAPI**. It helps you automatically classify, cluster, and physically organize untitled, randomly named, or machine-translated local video files into clean 1-level or 2-level performer/person folders on **macOS** and **Windows**—with zero cloud uploads and full 1-click Undo safety.

### Key Features

- **🧠 Offline Face Recognition (InsightFace / ArcFace)**
  - Extracts 512-d ArcFace embeddings locally (`buffalo_l`), automatically filters out co-stars/noise via multi-video clustering, and retains **20 diverse multi-angle vectors** per folder with persistent incremental disk caching.
- **📁 Automatic Classification & 2-Level Folder Hierarchy**
  - Seamlessly supports both flat folders (`Root/Person/`) and nested 2-level categories (`Root/Region-or-Style/Person/`), plus a native OS directory picker to switch between libraries anytime.
  - Clean single-avatar cards with a click-to-open **4-angle face reference gallery modal** for instant visual confirmation.
- **📷 1-Photo Profile Creation & 🧩 Zero-Preset Full Clustering**
  - Drag and drop 1–5 clear photos to create a person's face profile instantly (no prior video needed).
  - Have a brand-new folder full of unnamed videos? Run **Zero-Preset Full Clustering** to group videos by face automatically, name each cluster once, and sort the entire batch in one click.
- **🔍 Library Deduplication & 1-Click Folder Merge**
  - Compares existing folders against each other to surface duplicate or unnamed clusters, merging videos, subtitles, photos, and cached embeddings cleanly.
- **📜 Move History & ↩ 1-Click Undo**
  - Non-destructive moves only (automatically carrying matching `.vtt` / `.srt` / `.ass` subtitles), pre-flight collision checks, and full batch history (`history.json`) with 1-click Undo.
- **⚡ Multi-Threaded URL Downloader (Metadata-Aware, Optional)**
  - Built-in `yt-dlp` tab that probes source metadata (`cast / uploader / channel`) to auto-suggest destination folders before downloading, featuring **concurrent task workers (1–4)** × **multi-threaded fragment downloads (4–16)**, optional `aria2c` acceleration, proxy, and browser cookie support.

### Quick Start

**Prerequisites:** Python 3.10 / 3.11 and `ffmpeg` in `PATH`.

- **macOS:**
  ```bash
  brew install ffmpeg
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  python backend/server.py
  # Or double-click: 启动识面-FaceCast.command
  ```
- **Windows:**
  - Install Python 3.11 and FFmpeg (`winget install -e --id Gyan.FFmpeg`).
  - Double-click **`Windows启动-FaceCast.bat`** — it automatically creates `.venv_win`, installs dependencies, starts the local server, and opens `http://127.0.0.1:8765`.
  - *(Optional NVIDIA GPU)* Run `.venv_win\Scripts\pip uninstall -y onnxruntime && .venv_win\Scripts\pip install onnxruntime-gpu` for 5–10× faster inference.

---

### Privacy & Disclaimer

- All face detection, embedding extraction, clustering, and file operations run **100% locally on your machine**. No frames, metadata, or files are ever sent to external servers.
- Please use this tool solely for organizing personal media files you legally own and comply with local laws and platform terms.

### License

[MIT License](LICENSE)
