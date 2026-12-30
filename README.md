<div align="center">

# FaceCast · 识面

**纯本地视觉 AI 视频人脸识别归类工具 —— 给硬盘里散落的小姐姐们一个整整齐齐的家 🏠**  
**Local AI Video Organizer by Face Recognition — Sort, Cluster & Manage Untitled Videos into Folders**

<p>
  <a href="#简体中文">简体中文</a> ·
  <a href="#english">English</a>
</p>

![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows-blue)
![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB)
![Vision AI](https://img.shields.io/badge/Local%20Vision%20AI-InsightFace%20buffalo__l-22c55e)
![Lightweight](https://img.shields.io/badge/Source%20Size-~140%20KB-38bdf8)
![Privacy](https://img.shields.io/badge/Privacy-100%25%20Offline-a855f7)
![License](https://img.shields.io/badge/License-MIT-slate)

</div>

---

<a id="简体中文"></a>

## 简体中文

### 为什么需要「识面 FaceCast」？

当你整理大量本地视频（创作者合集、自媒体素材、或各种无标题 / 乱码 / 机翻中文的影片）时，常见痛点有三个：

1. **文件名完全没有人物信息**：浏览器插件下载的文件往往只带乱码或机翻标题，传统靠文件名/编号的刮削器直接失效。
2. **重型媒体库太麻烦**：很多本地媒体管理系统需要部署 Docker、建数据库，只在网页里打标签，**并不会帮你把硬盘上的物理文件夹整理干净**。
3. **冷启动很痛苦**：一开始根本没建好分类文件夹，面对几十上百个未命名视频，手动打开辨认极耗时。

**识面（FaceCast）** 专注做好一件事：**用纯本地离线视觉模型，把硬盘里散落的小姐姐（与各类人物视频）自动归入整整齐齐的一级/二级物理文件夹，零云端上传、不烧任何 API Token，每一步均可一键撤销。**

---

### 极致轻量化 & 纯本地视觉模型说明

本项目刻意保持极简架构（零 Docker、零 Node.js/Webpack 前端构建、零云端接口），所有视觉识别均在本机完成：

| 组成模块 | 具体技术 / 模型 | 体积说明 |
| --- | --- | --- |
| **项目源码** | Python (FastAPI) + 纯原生 HTML/CSS/JS（共 11 个文件） | **约 140 KB**（极度轻量，已有 Python 直接跑） |
| **免安装绿色包（Release）** | 内置 Python 3.11 + 静态 FFmpeg/FFprobe；**Windows 版内置 DirectML 全系显卡加速**（支持 N 卡 / A 卡 / Intel 核显，免装 CUDA） | macOS **~143 MB** / Windows **~215 MB**（解压双击弹浏览器，不与本机 Python 冲突） |
| **本地视觉模型** | **InsightFace `buffalo_l`（ONNX）**：<br>• `det_10g` (RetinaFace 人脸检测)<br>• `w600k_r50` (ArcFace ResNet50 512 维特征提取)<br>• `genderage` (性别过滤，自动避开异性配角干扰) | 下载包 **~280 MB**（解压约 **325 MB**，首次自动下载，后续升级软件无需重下）<br>支持 CPU / NVIDIA CUDA / DirectML 本地推理 |
| **本地特征缓存** | 特征向量（`.npz`）+ `168×168` 裁剪头像（`.jpg`） | 几十位人物仅占 **几 MB**，永久增量复用 |

> **100% 本地隐私保障**：不调用任何云端大模型，不上传任何视频帧、照片或文件名，断网也能完整运行。

---

### 核心功能一览

| 核心能力 | 亮点说明 |
| --- | --- |
| **🧠 本地高精度人脸识别** | 基于 `InsightFace buffalo_l`（ArcFace 512 维特征），新增 **5 点关键点正脸度 + Laplacian 清晰度质检**、**多人脸按频次定主演 + 手动点头像切换主演**、Top1/Top2 歧义 Margin 防误认保护，以及支持任意时刻微调的可视化阈值设置。 |
| **📁 1–6 级多级目录与二次复核纠错** | 全递归支持 **1–6 级** 分类与演员目录，自动预警 `新建文件夹 / Video / 合集` 等混杂目录并一键转「待整理」或「忽略」；内置 **🔎 已分类目录二次复核纠错**，揪出放错文件夹的视频一键纠偏。 |
| **🎬 片库可视化浏览 & 内置播放器** | 带高清演员头像的**演员照片墙 → 视频封面网格**，内置支持 `HTTP Range` 拖动、倍速与自动字幕的本地播放器，支持 Shift 区间连选批量移动、重命名与原生系统回收站。 |
| **🪞 8 帧视觉指纹视频查重** | 文件快哈希 + 全片 **8 帧带时间戳视觉对比图条**（dHash + 色彩直方图 + 滑动帧容错），异名同内容、重编码也能精准标出，仅标注推荐保留项，由你人工核查决定。 |
| **📷 照片建库 & 📚 批量头像图鉴库** | 不用先找视频！支持**拖入 `.zip` 头像包或一次多选上百张人物照片**，自动剥离文件名序号前缀（如 `087 - Name.jpg` → `Name`）、识别性别、过滤 Logo 图并存入独立的**「预设人脸图鉴库」**；**默认不建空文件夹**，扫描影片时自动优先按**片名 + 人脸**双重命中图鉴库，命中后才按需新建目录！也支持零预设全量人脸聚类。 |
| **🔍 库内查相似 & 一键合并** | 自动比对已有目录之间的人脸特征，轻松找出 `_待命名` 或重复目录，一键合并影片、字幕与参考照并自动融合双方特征缓存。 |
| **📜 移动记录 & ↩ 一键撤销** | 仅执行无损移动（自动附带同名 `.vtt` / `.srt` / `.ass` 字幕文件），移动前自动检测重名冲突；所有批次完整记录在 `history.json`，随时**一键无损撤回原位置**，绝不误删文件。 |
| **⚡ 多线程链接下载（读元数据）** | 可选内置 `yt-dlp` 下载入口，下载前自动解析原站 `cast / uploader / channel` 元数据并推荐对应目录，从源头避免机翻丢名字；支持 **多任务并行（1–4 并发）× 单片多线程分片（4–16 线程）** + 自动检测 `aria2c` 与代理/Cookies 配置。 |

---

### 与传统方案的定位对比

| 特性 | 识面 FaceCast | 传统文件名/编号刮削器 | 重型网页媒体库（如 Stash / Emby） |
| --- | :---: | :---: | :---: |
| 无标题 / 机翻视频按人脸自动归类 | ✅ 原生支持 | ❌ 失效 | 需额外折腾 Docker / 第三方插件 |
| 直接整理硬盘真实物理文件夹（支持二级） | ✅ 核心能力 | 部分支持 | ❌ 默认只做数据库软标签 |
| 单张照片快速建库 + 零预设全量聚类 | ✅ 内置 | ❌ | ❌ |
| 移动历史记录 & 一键撤销 | ✅ 内置 | 极少支持 | 不适用 |
| 体积与部署门槛 | 源码仅 ~140 KB，双击即开 | 中 | 较高 |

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

#### 方式一：直接下载免安装绿色包（推荐小白，免装 Python / FFmpeg）

前往本仓库右侧 **[Releases 页面](https://github.com/Ruanthreegold/FaceCast/releases)** 下载对应系统压缩包（约 140–170 MB，自包含隔离环境，即使本机已装 Python 也不会冲突，依然在系统浏览器中打开使用）：
- **macOS (Apple Silicon / M1–M4)**：下载 `FaceCast-macOS-arm64.zip` → 解压得到 `FaceCast.app` → 双击启动自动打开浏览器（首次如遇系统未签名提示，右键 → 打开或在终端执行一次 `xattr -cr FaceCast.app` 即可）。
- **Windows (64位)**：下载 `FaceCast-Windows-x64.zip` → 完整解压后直接双击 `FaceCast.exe` 自动打开浏览器（关闭黑色状态窗或点击页面右上角「退出」即可停止服务）。

#### 方式二：源码运行（本机已有 Python / 极客 / 想开 Windows N 卡加速推荐）

源码仅 **~140 KB**，双击脚本会自动创建独立 `.venv` 虚拟环境（不污染系统 Python）。前置环境：**Python 3.10 / 3.11**（推荐搭配 [uv](https://github.com/astral-sh/uv)）与 **FFmpeg**。

#### macOS 启动

```bash
# 1. 安装 FFmpeg（如未安装）
brew install ffmpeg

# 2. 克隆仓库
git clone https://github.com/Ruanthreegold/FaceCast.git
cd FaceCast

# 3. 直接双击「启动识面-FaceCast.command」（首次运行会自动建虚拟环境并装依赖）
# 或手动命令行启动：
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python backend/server.py
```

浏览器打开 `http://127.0.0.1:8765` 即可使用。

#### Windows 启动

1. 安装 **Python 3.11**（勾选 `Add python.exe to PATH`）和 **FFmpeg**（终端执行 `winget install -e --id Gyan.FFmpeg`）。
2. 下载仓库并直接双击 **`Windows启动-FaceCast.bat`** —— 脚本会自动创建 `.venv_win`、安装依赖并打开浏览器。
3. **NVIDIA 显卡加速（可选）**：首次安装完成后，在项目目录终端执行：
   ```bat
   .venv_win\Scripts\pip uninstall -y onnxruntime && .venv_win\Scripts\pip install onnxruntime-gpu
   ```
   程序会自动检测并启用 `CUDAExecutionProvider`，识别速度提升 5–10 倍。

---

### 模型下载说明（为什么没打包进仓库？）

为了保持 Git 仓库轻量与程序更新快捷（每次升级程序无需重复下载模型），约 **275 MB** 的 `buffalo_l` 视觉模型未直接塞进安装包，**v1.1.0 内置了可视化模型引导向导**，三种方式任选：

1. **网页一键在线下载（支持国内加速镜像 & 自动探测系统代理）**：首次打开界面顶部会自动弹出引导卡片，点击 **「⬇️ 在线一键下载模型」** 即可（带实时进度条，自动避开裸连 GitHub 报错）。
2. **网页拖拽离线导入（最稳，推荐）**：从 [Releases 页面](https://github.com/Ruanthreegold/FaceCast/releases) 下载 `buffalo_l.zip`，直接拖入界面顶部的导入框即可自动校验并解压。
3. **同目录自动识别解压**：直接把 `buffalo_l.zip` 放到 `FaceCast.exe` / `FaceCast.app` 旁边，打开网页点「重新检测」或直接点人脸识别，程序会自动帮你解压到正确路径（就算手动解压多套了一层目录也会自动修复）。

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
├── 启动识面-FaceCast.command    # macOS 一键启动器
└── Windows启动-FaceCast.bat    # Windows 一键安装与启动器
```

---

<a id="english"></a>

## English

### What is FaceCast?

**FaceCast (识面)** is a **lightweight (~140 KB source), 100% offline local vision AI video organizer** powered by **InsightFace (`buffalo_l` / ArcFace)**, **FFmpeg**, and **FastAPI**. It automatically classifies, clusters, and physically organizes untitled, randomly named, or machine-translated local video files into clean 1-level or 2-level folders on **macOS** and **Windows**—with zero cloud APIs, zero Docker overhead, and full 1-click Undo safety.

### Lightweight Local Vision Stack

- **Source Footprint**: ~140 KB across 11 clean files (zero Node.js / frontend build step, zero Docker).
- **Standalone Portable Bundles (Releases)**: ~140 MB (macOS arm64) / ~160 MB (Windows x64) — includes isolated Python runtime + dependencies + static FFmpeg/FFprobe (excludes model so app updates stay small; does not conflict with existing Python installs).
- **Local Vision Model**: InsightFace `buffalo_l` ONNX pack (`RetinaFace det_10g` + `ArcFace ResNet50 w600k_r50` + `genderage`, ~280 MB download / ~325 MB extracted). Runs 100% offline on CPU, NVIDIA CUDA, or Windows DirectML.
- **Model Download**: Automatically downloaded once to `data/models/models/buffalo_l/` on first run (or manually extracted from [buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip) for offline machines).

### Key Features

- **🧠 Offline Face Recognition (20-Vector Multi-Angle Matching)** — Persistent incremental disk caching; scans new videos in seconds.
- **📁 Auto-Sorting & 2-Level Folder Hierarchy** — Supports flat (`Root/Person/`) and nested (`Root/Category/Person/`) layouts side-by-side, with native OS folder picker and a clean single-avatar + click-to-open **4-angle gallery modal**.
- **📚 Batch Avatar Pack → Preset Face Bank (New in v1.2.0)** — Drop a `.zip` avatar pack or hundreds of named face photos (`087 - Name.jpg` → `Name`) to build an offline Preset Face Bank in seconds—auto-detects gender, skips non-face logos, creates **zero empty folders**, and only creates a performer folder when a video matches!
- **📷 1-Photo Profile Creation & 🧩 Zero-Preset Full Clustering** — Drag 1–5 photos to index a person immediately, or cluster an entire unorganized folder from scratch with zero preset directories.
- **🔍 Library Deduplication & 1-Click Folder Merge** — Detects duplicate/unnamed folders by face and merges videos, subtitles, photos, and cached embeddings cleanly.
- **📜 Move History & ↩ 1-Click Undo** — Non-destructive moves (carrying `.vtt` / `.srt` / `.ass` subtitles) with collision protection and full batch rollback.
- **⚡ Multi-Threaded URL Downloader (Metadata-Aware, Optional)** — Built-in `yt-dlp` queue probing source `cast / uploader / channel` metadata, running **1–4 concurrent tasks × 4–16 fragment threads** (plus optional `aria2c`, proxy, and browser cookies).

### Quick Start

- **Standalone App (No Python / FFmpeg required):** Download `FaceCast-macOS-arm64.zip` or `FaceCast-Windows-x64.zip` from **[GitHub Releases](https://github.com/Ruanthreegold/FaceCast/releases)**, unzip, and launch!
- **From Source (macOS):** `brew install ffmpeg`, then double-click `启动识面-FaceCast.command` (or run `pip install -r requirements.txt && python backend/server.py`).
- **From Source (Windows):** Install Python 3.11 + FFmpeg (`winget install -e --id Gyan.FFmpeg`), then double-click `Windows启动-FaceCast.bat`. For NVIDIA GPU acceleration, install `onnxruntime-gpu` inside `.venv_win`.

---

### Privacy & Disclaimer

- All face detection, embedding extraction, clustering, and file operations run **100% locally on your machine**. No frames, metadata, or files are ever sent to external servers.
- Please use this tool solely for organizing personal media files you legally own and comply with local laws and platform terms.

### License

[MIT License](LICENSE)
