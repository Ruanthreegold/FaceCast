import io
import os
import re
import sys
import signal
import zipfile
import mimetypes
import platform
import subprocess
import threading
from typing import List, Optional, Dict

from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


def resolve_app_paths():
    """Supports both source execution and PyInstaller frozen bundles on macOS/Windows."""
    is_frozen = getattr(sys, "frozen", False)
    if is_frozen:
        bundle_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
        # Ensure bundled ffmpeg/ffprobe bin dir is on PATH
        for cand_bin in (
            os.path.join(bundle_dir, "bin"),
            os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "bin"),
        ):
            if os.path.isdir(cand_bin) and cand_bin not in os.environ.get("PATH", ""):
                os.environ["PATH"] = cand_bin + os.pathsep + os.environ.get("PATH", "")

        if os.environ.get("FACECAST_DATA_DIR"):
            data_dir = os.environ["FACECAST_DATA_DIR"]
        elif platform.system() == "Darwin":
            # Avoid macOS .app read-only / App Translocation issues
            data_dir = os.path.join(os.path.expanduser("~"), "Library", "Application Support", "FaceCast")
        else:
            # Windows portable data folder next to FaceCast.exe
            data_dir = os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "data")
        frontend_index = os.path.join(bundle_dir, "frontend", "index.html")
        return bundle_dir, data_dir, frontend_index

    base_app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    data_dir = os.environ.get("FACECAST_DATA_DIR") or os.path.join(base_app_dir, "data")
    frontend_index = os.path.join(base_app_dir, "frontend", "index.html")
    return base_app_dir, data_dir, frontend_index


BASE_APP_DIR, DATA_DIR, FRONTEND_INDEX = resolve_app_paths()
os.makedirs(DATA_DIR, exist_ok=True)
HISTORY_PATH = os.path.join(DATA_DIR, "history.json")

from face_engine import FaceOrganizerEngine, decode_zip_filename
from dedup_engine import VideoDedupEngine, probe_video_meta
from downloader import DownloadManager, probe_video_url
from file_ops import (
    IMAGE_EXTS,
    VIDEO_EXTS,
    get_platform_info,
    execute_batch_move,
    undo_batch_move,
    load_history,
    rename_performer_folder,
    merge_performer_folders,
    reveal_in_file_manager,
    open_with_default_app,
    pick_directory_dialog,
    save_reference_photo_bytes,
    trash_video_files,
    rename_video_file,
    remux_to_mp4_copy,
    get_parent_dir,
    find_companions,
    split_category_and_name,
)

engine = FaceOrganizerEngine(DATA_DIR, app_dir=BASE_APP_DIR)
dedup_engine = VideoDedupEngine(DATA_DIR)
dl_manager = DownloadManager(
    get_aliases_fn=lambda: engine.config.get("aliases", {}),
    get_concurrency_fn=lambda: engine.config.get("download_concurrency", 3),
    get_frag_threads_fn=lambda: engine.config.get("download_fragment_threads", 8),
)

app = FastAPI(title="FaceCast 识面 · 本地视频人脸智能归类工具")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ConfigUpdate(BaseModel):
    root_dir: Optional[str] = None
    high_threshold: Optional[float] = None
    medium_threshold: Optional[float] = None
    cluster_threshold: Optional[float] = None
    aliases: Optional[Dict[str, str]] = None
    download_proxy: Optional[str] = None
    download_cookies_browser: Optional[str] = None
    download_concurrency: Optional[int] = None
    download_fragment_threads: Optional[int] = None
    mp4_export_dir: Optional[str] = None


class AnalyzeRequest(BaseModel):
    root_dir: str
    mode: str = "incremental"  # incremental | rebuild_refs | refresh_one_ref | cluster_only
    include_root: bool = True
    include_unclassified: bool = True
    target_folder: Optional[str] = None


class MoveItem(BaseModel):
    src: str
    target_folder: str


class BatchMoveRequest(BaseModel):
    root_dir: str
    items: List[MoveItem]
    conflict_policy: str = "rename"


class SelectLeadRequest(BaseModel):
    video_path: str
    cluster_id: str


class BatchRoleUpdateRequest(BaseModel):
    root_dir: str
    folders: List[str]
    role: str


class BatchCategoryMoveRequest(BaseModel):
    root_dir: str
    folders: List[str]
    category: str = ""


class TrashFilesRequest(BaseModel):
    root_dir: str
    paths: List[str]


class RenameVideoRequest(BaseModel):
    root_dir: str
    path: str
    new_name: str


class DedupStartRequest(BaseModel):
    root_dir: str


class RemuxMp4Request(BaseModel):
    root_dir: str
    path: str
    export_dir: Optional[str] = None


class SetCoverRequest(BaseModel):
    root_dir: str
    folder: str
    avatar: str


class UndoRequest(BaseModel):
    batch_id: str


class RoleUpdateRequest(BaseModel):
    root_dir: str
    folder: str
    role: str


class FolderModeRequest(BaseModel):
    root_dir: str
    folder: str
    mode: str  # performer | inbox | ignored


class BatchFolderModeRequest(BaseModel):
    root_dir: str
    folders: List[str]
    mode: str


class RenameRequest(BaseModel):
    root_dir: str
    old_name: str
    new_name: str


class MergeRequest(BaseModel):
    root_dir: str
    src_folder: str
    dst_folder: str


class PathRequest(BaseModel):
    path: str


class ProbeRequest(BaseModel):
    root_dir: str
    url: str
    proxy: Optional[str] = None
    cookies_browser: Optional[str] = None


class DownloadItemReq(BaseModel):
    url: str
    target_folder: str = ""


class DownloadEnqueueRequest(BaseModel):
    root_dir: str
    items: List[DownloadItemReq]
    proxy: Optional[str] = None
    cookies_browser: Optional[str] = None
    concurrency: Optional[int] = None
    fragment_threads: Optional[int] = None


class PickDirRequest(BaseModel):
    initial_dir: Optional[str] = None


class ModelDownloadRequest(BaseModel):
    proxy: str = ""
    use_mirror: bool = True
    custom_url: str = ""


class PresetDeleteRequest(BaseModel):
    name: str


class TaskIdRequest(BaseModel):
    task_id: str


@app.get("/", response_class=HTMLResponse)
def serve_index():
    with open(FRONTEND_INDEX, "r", encoding="utf-8") as fp:
        return fp.read()


@app.get("/avatars/{filename}")
def serve_avatar(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = os.path.join(engine.avatar_dir, filename)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Avatar not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/thumbs/{filename}")
def serve_thumb(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = os.path.join(dedup_engine.thumb_dir, filename)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Thumb not found")
    return FileResponse(path, media_type="image/jpeg")


def _assert_safe_video_path(path: str) -> str:
    norm = os.path.realpath(path)
    if not os.path.isfile(norm):
        raise HTTPException(status_code=404, detail="视频文件不存在")
    _, ext = os.path.splitext(norm)
    if ext.lower() not in VIDEO_EXTS:
        raise HTTPException(status_code=403, detail="不支持的文件类型")
    # Containment check against configured root_dir or recent_dirs (Windows drive-root & case safe)
    allowed_roots = [engine.config.get("root_dir", "")] + list(engine.config.get("recent_dirs", []))
    norm_cmp = os.path.normcase(norm)
    allowed_prefixes = []
    for r in allowed_roots:
        if r and os.path.isdir(r):
            rr = os.path.normcase(os.path.realpath(r))
            allowed_prefixes.append(rr if rr.endswith(os.sep) else rr + os.sep)
    if allowed_prefixes and not any(norm_cmp.startswith(p) for p in allowed_prefixes):
        raise HTTPException(status_code=403, detail="安全限制：视频不在已加载片库目录内")
    return norm


REMUX_STREAM_EXTS = {".ts", ".m2ts", ".mts", ".mkv", ".flv", ".avi", ".wmv"}


@app.get("/api/video/meta")
def get_video_meta(path: str = Query(...)):
    """Returns duration/resolution and whether browser playback needs zero-disk in-memory remux."""
    real_path = _assert_safe_video_path(path)
    ext = os.path.splitext(real_path)[1].lower()
    meta = probe_video_meta(real_path)
    return {
        **meta,
        "ext": ext,
        "needs_remux": ext in REMUX_STREAM_EXTS,
        "size_mb": round(os.path.getsize(real_path) / (1024 * 1024), 1),
    }


@app.post("/api/video/remux-mp4")
def api_remux_mp4(req: RemuxMp4Request):
    """Creates a lossless MP4 copy in <export_dir or root_dir/_MP4副本>/<rel_dir>/ while keeping original file intact."""
    try:
        export_root = (req.export_dir if req.export_dir is not None else engine.config.get("mp4_export_dir", "")) or ""
        return remux_to_mp4_copy(req.root_dir, req.path, export_root=export_root)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/video/stream")
def stream_video(
    request: Request,
    path: str = Query(...),
    remux: bool = Query(default=False),
    start: float = Query(default=0.0),
):
    """
    Local video streaming endpoint:
      - Native browser formats (.mp4/.webm/.mov): HTTP 206 Range streaming (instant seeking).
      - Non-native containers (.ts/.mkv/.flv/.avi/.wmv or remux=1): ZERO-DISK-CACHE in-memory lossless
        remux pipe via ffmpeg (-c:v copy -c:a aac -> fragmented MP4) with ?start=<sec> seek support!
    """
    real_path = _assert_safe_video_path(path)
    ext = os.path.splitext(real_path)[1].lower()

    if remux or ext in REMUX_STREAM_EXTS:
        start_sec = max(0.0, float(start or 0.0))
        cmd = ["ffmpeg", "-nostdin", "-v", "error"]
        if start_sec > 0.5:
            cmd.extend(["-ss", f"{start_sec:.2f}"])
        cmd.extend([
            "-i", real_path,
            "-map", "0:v:0", "-map", "0:a:0?",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-ac", "2",
            "-f", "mp4",
            "-movflags", "frag_keyframe+empty_moov+default_base_moof",
            "pipe:1",
        ])
        creationflags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=256 * 1024,
            creationflags=creationflags,
        )

        def iter_remux():
            try:
                assert proc.stdout is not None
                while True:
                    chunk = proc.stdout.read(256 * 1024)
                    if not chunk:
                        break
                    yield chunk
            finally:
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    if proc.stdout:
                        proc.stdout.close()
                except Exception:
                    pass

        return StreamingResponse(
            iter_remux(),
            status_code=200,
            media_type="video/mp4",
            headers={"Cache-Control": "no-store"},
        )

    file_size = os.path.getsize(real_path)
    mime_type, _ = mimetypes.guess_type(real_path)
    if not mime_type:
        ext = os.path.splitext(real_path)[1].lower()
        mime_type = {
            ".mp4": "video/mp4",
            ".m4v": "video/mp4",
            ".webm": "video/webm",
            ".mov": "video/quicktime",
            ".mkv": "video/x-matroska",
        }.get(ext, "application/octet-stream")

    range_header = request.headers.get("range")
    chunk_size = 1024 * 1024  # 1 MB streaming chunks

    def iter_file(start: int, end: int):
        with open(real_path, "rb") as fp:
            fp.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                data = fp.read(min(chunk_size, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    if range_header:
        m = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
        if not m:
            raise HTTPException(status_code=416, detail="Invalid Range header")
        s_str, e_str = m.group(1), m.group(2)
        start = int(s_str) if s_str else 0
        end = int(e_str) if e_str else min(start + chunk_size * 4 - 1, file_size - 1)
        if start >= file_size:
            raise HTTPException(status_code=416, detail="Range not satisfiable")
        end = min(end, file_size - 1)
        content_len = end - start + 1
        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_len),
        }
        return StreamingResponse(iter_file(start, end), status_code=206, media_type=mime_type, headers=headers)

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
    }
    return StreamingResponse(iter_file(0, file_size - 1), status_code=200, media_type=mime_type, headers=headers)


@app.get("/api/video/subtitle")
def get_video_subtitle(path: str = Query(...)):
    """Returns companion .vtt (or converts .srt on-the-fly) as WebVTT for HTML5 <track>."""
    real_path = _assert_safe_video_path(path)
    comps = find_companions(real_path)
    chosen = next((c for c in comps if c.lower().endswith(".vtt")), None) or next(
        (c for c in comps if c.lower().endswith(".srt")), None
    )
    if not chosen:
        raise HTTPException(status_code=404, detail="无附属字幕")
    try:
        with open(chosen, "rb") as fp:
            raw = fp.read()
        for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if chosen.lower().endswith(".srt"):
            vtt_body = re.sub(r"(\d{2}:\d{2}:\d{2}),(\d{3})", r"\1.\2", text.replace("\r\n", "\n"))
            text = "WEBVTT\n\n" + vtt_body
        return Response(content=text, media_type="text/vtt; charset=utf-8")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/config")
def get_config():
    return {
        **engine.config,
        "platform": get_platform_info(),
        "compute_device": engine.get_compute_device_info(),
    }


@app.post("/api/config")
def update_config(req: ConfigUpdate):
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    if "root_dir" in updates and not os.path.isdir(updates["root_dir"]):
        raise HTTPException(status_code=400, detail=f"目录不存在: {updates['root_dir']}")
    return {
        **engine.save_config(updates),
        "platform": get_platform_info(),
        "compute_device": engine.get_compute_device_info(),
    }


@app.get("/api/scan")
def scan_workspace(
    root_dir: Optional[str] = Query(default=None),
    include_root: bool = Query(default=True),
    include_unclassified: bool = Query(default=True),
    cluster_mode: str = Query(default="unmatched"),
):
    rdir = root_dir or engine.config["root_dir"]
    if not os.path.isdir(rdir):
        raise HTTPException(status_code=400, detail=f"目录不存在: {rdir}")
    if rdir != engine.config.get("root_dir"):
        engine.save_config({"root_dir": rdir})
    return engine.evaluate_targets(rdir, include_root, include_unclassified, cluster_mode=cluster_mode)


@app.post("/api/jobs/analyze")
def start_analyze(req: AnalyzeRequest):
    if not os.path.isdir(req.root_dir):
        raise HTTPException(status_code=400, detail=f"目录不存在: {req.root_dir}")
    started = engine.start_analysis_job(
        root_dir=req.root_dir,
        mode=req.mode,
        include_root=req.include_root,
        include_unclassified=req.include_unclassified,
        target_folder=req.target_folder,
    )
    if not started:
        raise HTTPException(status_code=409, detail="已有正在运行的分析任务，请稍候或先取消")
    return {"started": True, "job": engine.job_state}


@app.get("/api/jobs/status")
def get_job_status():
    return {
        **engine.job_state,
        "compute_device": engine.get_compute_device_info(),
    }


@app.post("/api/jobs/pause")
def pause_job():
    ok = engine.pause_job()
    return {"ok": ok, "paused": engine.job_state.get("paused", False)}


@app.post("/api/jobs/resume")
def resume_job():
    ok = engine.resume_job()
    return {"ok": ok, "paused": engine.job_state.get("paused", False)}


@app.post("/api/jobs/cancel")
def cancel_job():
    engine.cancel_job()
    return {"cancelled": True}


@app.get("/api/library")
def get_library(root_dir: Optional[str] = Query(default=None)):
    rdir = root_dir or engine.config["root_dir"]
    if not os.path.isdir(rdir):
        raise HTTPException(status_code=400, detail=f"目录不存在: {rdir}")
    overview = engine.get_library_overview(rdir)
    return {
        "root_dir": rdir,
        "folders": overview["folders"],
        "categories": overview["categories"],
        "inbox_folders": overview.get("inbox_folders", []),
        "ignored_folders": overview.get("ignored_folders", []),
        "presets_count": overview.get("presets_count", 0),
    }


@app.post("/api/library/folder-mode")
def update_folder_mode(req: FolderModeRequest):
    try:
        engine.set_folder_mode(req.root_dir, req.folder, req.mode)
        return {"ok": True, "folder": req.folder, "mode": req.mode}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/library/folder-mode-batch")
def update_folder_mode_batch(req: BatchFolderModeRequest):
    try:
        for f in req.folders:
            engine.set_folder_mode(req.root_dir, f, req.mode)
        return {"ok": True, "count": len(req.folders), "mode": req.mode}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/presets")
def get_presets():
    items = engine.list_presets()
    return {"presets": items, "count": len(items)}


@app.post("/api/presets/import")
async def import_presets(
    files: List[UploadFile] = File(...),
    default_category: str = Form(default=""),
    create_folders: bool = Form(default=False),
    root_dir: str = Form(default=""),
):
    """
    Batch imports a .zip avatar pack OR multiple image files into the Preset Face Bank.
    Extracts performer names automatically from filenames (stripping rank prefixes like '087 - ').
    """
    if not files:
        raise HTTPException(status_code=400, detail="请上传头像压缩包（.zip）或至少 1 张照片")

    entries = []
    for uf in files:
        fname = uf.filename or ""
        lower = fname.lower()
        data = await uf.read()
        if not data:
            continue
        if lower.endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        decoded = decode_zip_filename(info)
                        base = os.path.basename(decoded)
                        if not base or base.startswith(".") or "__MACOSX" in decoded:
                            continue
                        _, ext = os.path.splitext(base)
                        if ext.lower() in IMAGE_EXTS:
                            entries.append((base, zf.read(info)))
            except zipfile.BadZipFile:
                raise HTTPException(status_code=400, detail=f"无效的 ZIP 文件: {fname}")
        else:
            _, ext = os.path.splitext(fname)
            if ext.lower() in IMAGE_EXTS:
                entries.append((os.path.basename(fname), data))

    if not entries:
        raise HTTPException(status_code=400, detail="未在上传文件中找到支持的图片（JPG / PNG / WebP）")

    create_root = root_dir if (create_folders and root_dir and os.path.isdir(root_dir)) else None
    started = engine.start_preset_import_job(
        entries=entries,
        default_category=default_category,
        create_folders_root=create_root,
    )
    if not started:
        raise HTTPException(status_code=409, detail="已有正在运行的识别/导入任务，请稍候")

    return {"started": True, "total_images": len(entries), "job": engine.job_state}


@app.post("/api/presets/delete")
def delete_preset(req: PresetDeleteRequest):
    ok = engine.delete_preset(req.name)
    return {"ok": ok}


@app.post("/api/presets/clear")
def clear_presets():
    engine.clear_presets()
    return {"ok": True}


@app.post("/api/library/create-from-photos")
async def create_from_photos(
    root_dir: str = Form(...),
    folder_name: str = Form(...),
    role: str = Form(default="female"),
    files: List[UploadFile] = File(...),
):
    if role not in {"female", "male", "dual"}:
        raise HTTPException(status_code=400, detail="role 必须是 female / male / dual")
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传 1 张包含清晰人脸的照片")
    try:
        payload = []
        for uf in files[:8]:
            content = await uf.read()
            if content:
                payload.append({"filename": uf.filename or "photo.jpg", "content": content})
        if not payload:
            raise ValueError("上传的文件为空")
        saved = save_reference_photo_bytes(root_dir, folder_name, payload)
        engine.set_folder_role(root_dir, saved["folder"], role)
        meta = engine.index_folder_sync(root_dir, saved["folder"])
        if not meta.get("clusters"):
            raise ValueError("照片已保存，但未能检测到清晰人脸，请换一张更清晰的正脸照")
        return {
            "ok": True,
            "folder": saved["folder"],
            "faces_detected": meta.get("total_faces", 0),
            "avatars": meta.get("avatars", []),
            "similar_folders": engine.find_similar_library_folders(root_dir, target_folder=saved["folder"]),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/library/role")
def update_folder_role(req: RoleUpdateRequest):
    if req.role not in {"female", "male", "dual"}:
        raise HTTPException(status_code=400, detail="role 必须是 female / male / dual")
    engine.set_folder_role(req.root_dir, req.folder, req.role)
    return {"ok": True, "folder": req.folder, "role": req.role}


@app.post("/api/library/set-cover")
def set_folder_cover(req: SetCoverRequest):
    try:
        return engine.set_folder_cover_avatar(req.root_dir, req.folder, req.avatar)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/library/rename")
def rename_folder(req: RenameRequest):
    try:
        res = rename_performer_folder(req.root_dir, req.old_name, req.new_name)
        engine.migrate_renamed_folder(req.root_dir, res["old_name"], res["new_name"])
        return {"ok": True, **res}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/library/similar")
def get_similar_folders(
    root_dir: Optional[str] = Query(default=None),
    folder: Optional[str] = Query(default=None),
    min_sim: float = Query(default=0.42),
):
    rdir = root_dir or engine.config["root_dir"]
    if not os.path.isdir(rdir):
        raise HTTPException(status_code=400, detail=f"目录不存在: {rdir}")
    pairs = engine.find_similar_library_folders(rdir, target_folder=folder, min_sim=min_sim)
    return {"root_dir": rdir, "target_folder": folder, "pairs": pairs}


@app.post("/api/library/merge")
def merge_folders(req: MergeRequest):
    try:
        res = merge_performer_folders(req.root_dir, req.src_folder, req.dst_folder, HISTORY_PATH)
        engine.merge_ref_caches(req.root_dir, req.src_folder, req.dst_folder)
        return {"ok": True, **res}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/move")
def batch_move(req: BatchMoveRequest):
    try:
        items = [{"src": it.src, "target_folder": it.target_folder} for it in req.items]
        res = execute_batch_move(req.root_dir, items, HISTORY_PATH, conflict_policy=req.conflict_policy)
        if res.get("batch") and res["batch"].get("operations"):
            engine.migrate_moved_targets(req.root_dir, res["batch"]["operations"])
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/target/select-lead")
def select_target_lead(req: SelectLeadRequest):
    try:
        engine.set_target_lead(req.video_path, req.cluster_id)
        return {"ok": True, "video_path": req.video_path, "cluster_id": req.cluster_id}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/audit/results")
def get_audit_results(
    root_dir: Optional[str] = Query(default=None),
    folder: Optional[str] = Query(default=None),
):
    rdir = root_dir or engine.config["root_dir"]
    if not os.path.isdir(rdir):
        raise HTTPException(status_code=400, detail=f"目录不存在: {rdir}")
    return engine.evaluate_library_audit(rdir, target_folder=folder or None)


@app.post("/api/library/role-batch")
def update_folder_role_batch(req: BatchRoleUpdateRequest):
    if req.role not in {"female", "male", "dual"}:
        raise HTTPException(status_code=400, detail="role 必须是 female / male / dual")
    for f in req.folders:
        engine.set_folder_role(req.root_dir, f, req.role)
    return {"ok": True, "count": len(req.folders), "role": req.role}


@app.post("/api/library/move-category")
def move_folders_to_category(req: BatchCategoryMoveRequest):
    cat_clean = req.category.replace("\\", "/").strip("/")
    moved = []
    errors = []
    for f in req.folders:
        _, leaf = split_category_and_name(f)
        new_rel = f"{cat_clean}/{leaf}" if cat_clean else leaf
        if new_rel == f:
            continue
        try:
            res = rename_performer_folder(req.root_dir, f, new_rel)
            engine.migrate_renamed_folder(req.root_dir, res["old_name"], res["new_name"])
            moved.append(res)
        except Exception as e:
            errors.append(f"{f}: {e}")
    return {"ok": True, "moved_count": len(moved), "moved": moved, "errors": errors}


# ---------------- Visual Library Browser & File Manager ----------------

@app.get("/api/browser/folder")
def browse_folder_videos(
    root_dir: Optional[str] = Query(default=None),
    folder: str = Query(...),
):
    rdir = root_dir or engine.config["root_dir"]
    if not os.path.isdir(rdir):
        raise HTTPException(status_code=400, detail=f"目录不存在: {rdir}")
    try:
        vids = dedup_engine.get_folder_videos_with_thumbs(rdir, folder, generate_missing=True)
        return {"root_dir": rdir, "folder": folder, "count": len(vids), "videos": vids}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/file/rename")
def api_rename_video(req: RenameVideoRequest):
    try:
        return {"ok": True, **rename_video_file(req.root_dir, req.path, req.new_name)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/file/trash")
def api_trash_videos(req: TrashFilesRequest):
    try:
        return {"ok": True, **trash_video_files(req.root_dir, req.paths)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/os/parent-dir")
def api_parent_dir(req: PathRequest):
    return {"parent": get_parent_dir(req.path)}


# ---------------- Video Deduplication (8-Frame Visual Fingerprint) ----------------

@app.post("/api/dedup/start")
def dedup_start(req: DedupStartRequest):
    if not os.path.isdir(req.root_dir):
        raise HTTPException(status_code=400, detail=f"目录不存在: {req.root_dir}")
    _, ignored = engine.get_folder_modes(req.root_dir)
    started = dedup_engine.start_dedup_scan(req.root_dir, ignored_folders=ignored)
    if not started:
        raise HTTPException(status_code=409, detail="已有正在运行的查重扫描任务")
    return {"started": True, "job": dedup_engine.job_state}


@app.get("/api/dedup/status")
def dedup_status():
    return dedup_engine.job_state


@app.post("/api/dedup/pause")
def dedup_pause():
    return {"ok": dedup_engine.pause(), "paused": dedup_engine.job_state.get("paused", False)}


@app.post("/api/dedup/resume")
def dedup_resume():
    return {"ok": dedup_engine.resume(), "paused": dedup_engine.job_state.get("paused", False)}


@app.post("/api/dedup/cancel")
def dedup_cancel():
    dedup_engine.cancel()
    return {"ok": True}


@app.get("/api/dedup/results")
def dedup_results(
    root_dir: Optional[str] = Query(default=None),
    threshold: float = Query(default=0.84),
):
    rdir = root_dir or engine.config["root_dir"]
    if not os.path.isdir(rdir):
        raise HTTPException(status_code=400, detail=f"目录不存在: {rdir}")
    _, ignored = engine.get_folder_modes(rdir)
    return dedup_engine.evaluate_duplicates(rdir, ignored_folders=ignored, sim_threshold=threshold)


@app.get("/api/history")
def get_history():
    return {"batches": load_history(HISTORY_PATH)}


@app.post("/api/history/undo")
def undo_move(req: UndoRequest):
    try:
        return undo_batch_move(req.batch_id, HISTORY_PATH)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---------------- Download endpoints ----------------

@app.post("/api/download/probe")
def dl_probe(req: ProbeRequest):
    try:
        if req.proxy is not None or req.cookies_browser is not None:
            engine.save_config({
                "download_proxy": (req.proxy or "").strip(),
                "download_cookies_browser": (req.cookies_browser or "").strip(),
            })
        return probe_video_url(
            url=req.url.strip(),
            root_dir=req.root_dir,
            aliases=engine.config.get("aliases", {}),
            proxy=req.proxy,
            cookies_browser=req.cookies_browser,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"解析失败: {e}")


@app.post("/api/download/enqueue")
def dl_enqueue(req: DownloadEnqueueRequest):
    if not os.path.isdir(req.root_dir):
        raise HTTPException(status_code=400, detail=f"目录不存在: {req.root_dir}")
    cfg_updates: Dict[str, object] = {}
    if req.proxy is not None:
        cfg_updates["download_proxy"] = req.proxy.strip()
    if req.cookies_browser is not None:
        cfg_updates["download_cookies_browser"] = req.cookies_browser.strip()
    if req.concurrency is not None:
        cfg_updates["download_concurrency"] = max(1, min(4, int(req.concurrency)))
    if req.fragment_threads is not None:
        cfg_updates["download_fragment_threads"] = max(1, min(16, int(req.fragment_threads)))
    if cfg_updates:
        engine.save_config(cfg_updates)

    added = []
    for it in req.items:
        u = it.url.strip()
        if not u:
            continue
        t = dl_manager.enqueue(
            root_dir=req.root_dir,
            url=u,
            target_folder=it.target_folder,
            proxy=req.proxy,
            cookies_browser=req.cookies_browser,
            fragment_threads=req.fragment_threads,
        )
        added.append(t)
    return {"added": len(added), "tasks": added}


@app.get("/api/download/tasks")
def dl_tasks():
    return {"tasks": dl_manager.list_tasks()}


@app.post("/api/download/cancel")
def dl_cancel(req: TaskIdRequest):
    ok = dl_manager.cancel_task(req.task_id)
    return {"ok": ok}


@app.post("/api/download/clear")
def dl_clear():
    dl_manager.clear_finished()
    return {"ok": True}


# ---------------- OS helpers ----------------

@app.post("/api/os/reveal")
def os_reveal(req: PathRequest):
    try:
        reveal_in_file_manager(req.path)
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/os/open")
def os_open(req: PathRequest):
    try:
        open_with_default_app(req.path)
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/os/pick-dir")
def os_pick_dir(req: PickDirRequest):
    try:
        chosen = pick_directory_dialog(req.initial_dir or engine.config.get("root_dir", ""))
        return {"path": chosen, "cancelled": not bool(chosen)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/model/status")
def model_status():
    return engine.model_manager.get_status()


@app.post("/api/model/download")
def model_download(req: ModelDownloadRequest):
    if req.proxy.strip():
        engine.save_config({"download_proxy": req.proxy.strip()})
    started = engine.model_manager.start_download(
        proxy=req.proxy,
        use_mirror=req.use_mirror,
        custom_url=req.custom_url,
    )
    if not started:
        raise HTTPException(status_code=409, detail="模型正在下载中，请稍候")
    return {"started": True, "status": engine.model_manager.get_status()}


@app.post("/api/model/cancel")
def model_cancel():
    engine.model_manager.cancel_download()
    return {"ok": True}


@app.post("/api/model/import")
async def model_import(file: UploadFile = File(...)):
    """Stream-uploads a user-provided buffalo_l.zip and extracts the 5 required ONNX files."""
    fname = (file.filename or "").lower()
    if not fname.endswith(".zip"):
        raise HTTPException(status_code=400, detail="请上传 buffalo_l.zip 压缩包文件")
    tmp_zip = os.path.join(engine.model_manager.model_root, f"import_{os.getpid()}.zip.tmp")
    try:
        os.makedirs(engine.model_manager.model_root, exist_ok=True)
        with open(tmp_zip, "wb") as fp:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                fp.write(chunk)
        count = engine.model_manager.extract_zip_to_target(tmp_zip)
        return {
            "ok": True,
            "extracted": count,
            "status": engine.model_manager.get_status(),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"导入失败: {e}")
    finally:
        try:
            if os.path.exists(tmp_zip):
                os.remove(tmp_zip)
        except OSError:
            pass


@app.post("/api/system/shutdown")
def system_shutdown():
    """Gracefully stops the local FaceCast server process."""
    def _stop():
        import time
        time.sleep(0.35)
        os.kill(os.getpid(), signal.SIGTERM)
    threading.Thread(target=_stop, daemon=True).start()
    return {"ok": True, "message": "FaceCast 识面本地服务已退出，可关闭此浏览器标签页。"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8765"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
