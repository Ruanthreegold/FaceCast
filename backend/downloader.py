import os
import re
import uuid
import time
import queue
import shutil
import threading
from typing import Dict, List, Any, Optional

from file_ops import list_subfolders, sanitize_folder_path, folder_to_abs, split_category_and_name
from face_engine import match_by_filename

GENERIC_UPLOADERS = {"unknown", "anonymous", "na", "n/a", "none", "user", "admin"}
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(s: Optional[str]) -> str:
    return ANSI_RE.sub("", s or "").strip()


def _clean_performer_candidate(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    val = re.sub(r'[\\/:*?"<>|\x00]+', " ", raw).strip(" ._")
    if len(val) < 2 or val.lower() in GENERIC_UPLOADERS:
        return None
    return val[:60]


def suggest_folder_from_info(
    info: Dict[str, Any],
    performer_dirs: List[str],
    aliases: Dict[str, str],
) -> Dict[str, Any]:
    title = info.get("title") or ""
    uploader = info.get("uploader") or info.get("channel") or info.get("creator") or ""
    cast = info.get("cast") or info.get("actors") or []
    if isinstance(cast, str):
        cast = [c.strip() for c in cast.split(",") if c.strip()]

    candidates = []
    for c in cast:
        cc = _clean_performer_candidate(c)
        if cc and cc not in candidates:
            candidates.append(cc)
    up_clean = _clean_performer_candidate(uploader)
    if up_clean and up_clean not in candidates:
        candidates.append(up_clean)

    for cand in candidates:
        for folder in performer_dirs:
            _, leaf = split_category_and_name(folder)
            if folder.strip().lower() == cand.lower() or leaf.strip().lower() == cand.lower():
                return {"folder": folder, "reason": f"元数据匹配已有目录「{folder}」", "candidates": candidates}
    fn_match = match_by_filename(title, performer_dirs, aliases)
    if fn_match:
        return {"folder": fn_match["folder"], "reason": fn_match["reason"], "candidates": candidates}

    if candidates:
        src_label = "演员/人物字段" if cast else "上传频道/作者"
        return {"folder": candidates[0], "reason": f"取自原站{src_label}（将自动新建目录）", "candidates": candidates}

    return {"folder": "_未分类-下载", "reason": "原站未提供人物/频道字段", "candidates": []}


def _build_ydl_opts(proxy: Optional[str] = None, cookies_browser: Optional[str] = None) -> Dict[str, Any]:
    opts: Dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "socket_timeout": 25,
        "retries": 5,
        "fragment_retries": 8,
    }
    if proxy and proxy.strip():
        opts["proxy"] = proxy.strip()
    if cookies_browser and cookies_browser.strip():
        opts["cookiesfrombrowser"] = (cookies_browser.strip().lower(),)
    return opts


def probe_video_url(
    url: str,
    root_dir: str,
    aliases: Dict[str, str],
    proxy: Optional[str] = None,
    cookies_browser: Optional[str] = None,
) -> Dict[str, Any]:
    import yt_dlp

    opts = _build_ydl_opts(proxy, cookies_browser)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
        if not info:
            raise ValueError("未能从该链接解析到视频信息")

    folders = list_subfolders(root_dir)
    suggestion = suggest_folder_from_info(info, folders["performer_dirs"], aliases)

    return {
        "url": url,
        "title": info.get("title") or "Untitled",
        "uploader": info.get("uploader") or info.get("channel") or "",
        "cast": info.get("cast") or [],
        "duration": info.get("duration") or 0,
        "extractor": info.get("extractor_key") or info.get("extractor") or "",
        "thumbnail": info.get("thumbnail") or "",
        "suggested_folder": suggestion["folder"],
        "suggestion_reason": suggestion["reason"],
        "candidates": suggestion["candidates"],
    }


class DownloadCancelled(Exception):
    pass


class DownloadManager:
    """Multi-threaded download queue with concurrent tasks + concurrent HLS fragment downloads."""

    MAX_POOL_WORKERS = 4

    def __init__(self, get_aliases_fn, get_concurrency_fn=None, get_frag_threads_fn=None):
        self.get_aliases = get_aliases_fn
        self.get_concurrency = get_concurrency_fn or (lambda: 3)
        self.get_frag_threads = get_frag_threads_fn or (lambda: 8)

        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._cancel_flags: Dict[str, threading.Event] = {}
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._lock = threading.Lock()
        self._active_count = 0
        self._slot_cond = threading.Condition(self._lock)
        self._has_aria2c = bool(shutil.which("aria2c"))

        for i in range(self.MAX_POOL_WORKERS):
            t = threading.Thread(target=self._worker_loop, name=f"dl-worker-{i}", daemon=True)
            t.start()

    def list_tasks(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(self._tasks[tid]) for tid in reversed(self._order) if tid in self._tasks]

    def enqueue(
        self,
        root_dir: str,
        url: str,
        target_folder: str = "",
        proxy: Optional[str] = None,
        cookies_browser: Optional[str] = None,
        fragment_threads: Optional[int] = None,
    ) -> Dict[str, Any]:
        tid = uuid.uuid4().hex[:10]
        frag_n = max(1, min(16, int(fragment_threads or self.get_frag_threads() or 8)))
        task = {
            "id": tid,
            "url": url.strip(),
            "root_dir": root_dir,
            "target_folder": target_folder.strip(),
            "proxy": (proxy or "").strip(),
            "cookies_browser": (cookies_browser or "").strip(),
            "fragment_threads": frag_n,
            "status": "queued",
            "title": "",
            "uploader": "",
            "percent": 0.0,
            "speed": "",
            "eta": "",
            "output_path": "",
            "message": f"排队中（{frag_n} 线程分片加速）...",
            "created_at": time.strftime("%H:%M:%S"),
        }
        with self._lock:
            self._tasks[tid] = task
            self._order.append(tid)
            self._cancel_flags[tid] = threading.Event()
        self._queue.put(tid)
        return dict(task)

    def cancel_task(self, tid: str) -> bool:
        with self._lock:
            flag = self._cancel_flags.get(tid)
            task = self._tasks.get(tid)
            if not flag or not task:
                return False
            flag.set()
            if task["status"] == "queued":
                task["status"] = "cancelled"
                task["message"] = "已取消"
        return True

    def clear_finished(self):
        with self._lock:
            keep = []
            for tid in self._order:
                t = self._tasks.get(tid)
                if t and t["status"] in {"queued", "probing", "downloading", "merging"}:
                    keep.append(tid)
                else:
                    self._tasks.pop(tid, None)
                    self._cancel_flags.pop(tid, None)
            self._order = keep

    def _acquire_slot(self):
        with self._slot_cond:
            while True:
                limit = max(1, min(self.MAX_POOL_WORKERS, int(self.get_concurrency() or 3)))
                if self._active_count < limit:
                    self._active_count += 1
                    return
                self._slot_cond.wait(timeout=0.5)

    def _release_slot(self):
        with self._slot_cond:
            self._active_count = max(0, self._active_count - 1)
            self._slot_cond.notify_all()

    def _worker_loop(self):
        while True:
            tid = self._queue.get()
            self._acquire_slot()
            try:
                self._run_task(tid)
            except Exception as e:
                with self._lock:
                    if tid in self._tasks:
                        self._tasks[tid]["status"] = "error"
                        self._tasks[tid]["message"] = f"下载失败: {e}"
            finally:
                self._release_slot()
                self._queue.task_done()

    def _run_task(self, tid: str):
        import yt_dlp

        with self._lock:
            task = self._tasks.get(tid)
            cancel_ev = self._cancel_flags.get(tid)
            if not task or not cancel_ev or cancel_ev.is_set():
                return
            task["status"] = "probing"
            task["message"] = "正在解析原站人物与视频元数据..."

        url = task["url"]
        root_dir = task["root_dir"]
        proxy = task["proxy"]
        cookies_browser = task["cookies_browser"]
        chosen_folder = task["target_folder"]
        frag_n = int(task.get("fragment_threads") or 8)

        base_opts = _build_ydl_opts(proxy, cookies_browser)

        with yt_dlp.YoutubeDL(base_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if cancel_ev.is_set():
                raise DownloadCancelled()
            if not info:
                raise ValueError("无法解析链接元数据")

        title = info.get("title") or "video"
        uploader = info.get("uploader") or info.get("channel") or ""
        if not chosen_folder:
            folders = list_subfolders(root_dir)
            sugg = suggest_folder_from_info(info, folders["performer_dirs"], self.get_aliases())
            chosen_folder = sugg["folder"]

        final_folder = sanitize_folder_path(root_dir, chosen_folder)
        out_dir = folder_to_abs(root_dir, final_folder)
        os.makedirs(out_dir, exist_ok=True)

        with self._lock:
            task["title"] = title
            task["uploader"] = uploader
            task["target_folder"] = final_folder
            task["status"] = "downloading"
            task["message"] = f"下载中（{frag_n} 线程）→ {final_folder}/"

        final_filepath = {"path": ""}

        def progress_hook(d):
            if cancel_ev.is_set():
                raise DownloadCancelled()
            st = d.get("status")
            if st == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                downloaded = d.get("downloaded_bytes") or 0
                frag_idx = d.get("fragment_index")
                frag_cnt = d.get("fragment_count")
                if total > 0:
                    pct = round((downloaded / total) * 100, 1)
                elif frag_idx and frag_cnt:
                    pct = round((frag_idx / frag_cnt) * 100, 1)
                else:
                    pct = 0.0
                spd = _strip_ansi(d.get("_speed_str"))
                eta = _strip_ansi(d.get("_eta_str"))
                with self._lock:
                    task["percent"] = pct
                    task["speed"] = spd
                    task["eta"] = eta
                    task["message"] = f"下载中 {pct}% · {spd}（{frag_n}线程）" if spd else f"下载中 {pct}%"
            elif st == "finished":
                final_filepath["path"] = d.get("filename") or ""
                with self._lock:
                    task["status"] = "merging"
                    task["percent"] = 99.0
                    task["message"] = "正在封装 MP4..."

        dl_opts = {
            **base_opts,
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "merge_output_format": "mp4",
            "outtmpl": os.path.join(out_dir, "%(title).120B.%(ext)s"),
            "restrictfilenames": False,
            "windowsfilenames": True,
            "concurrent_fragment_downloads": frag_n,
            "http_chunk_size": 10 * 1024 * 1024,
            "progress_hooks": [progress_hook],
        }
        # If aria2c is available and stream is direct HTTP (non-HLS), use aria2c for extra multi-connection speed
        protocol = (info.get("protocol") or "").lower()
        if self._has_aria2c and "m3u8" not in protocol and "dash" not in protocol:
            dl_opts["external_downloader"] = "aria2c"
            dl_opts["external_downloader_args"] = ["-x", str(min(16, frag_n)), "-s", str(min(16, frag_n)), "-k", "1M"]

        try:
            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                info2 = ydl.extract_info(url, download=True)
                if info2:
                    prepared = ydl.prepare_filename(info2)
                    mp4_cand = os.path.splitext(prepared)[0] + ".mp4"
                    if os.path.isfile(mp4_cand):
                        final_filepath["path"] = mp4_cand
                    elif os.path.isfile(prepared):
                        final_filepath["path"] = prepared

            with self._lock:
                task["status"] = "done"
                task["percent"] = 100.0
                task["output_path"] = final_filepath["path"]
                task["message"] = f"已归类保存至 {final_folder}/"
        except DownloadCancelled:
            with self._lock:
                task["status"] = "cancelled"
                task["message"] = "已取消下载"
