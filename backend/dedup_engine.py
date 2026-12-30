import os
import json
import time
import hashlib
import platform
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Any, Optional, Tuple

import cv2
import numpy as np

from file_ops import list_all_videos_in_root, list_videos_in_dir, folder_to_abs


def _md5_short(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def _imwrite_unicode(path: str, img: np.ndarray, quality: int = 84) -> bool:
    try:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        return False


def format_duration(sec: float) -> str:
    s = max(0, int(round(sec or 0)))
    h = s // 3600
    m = (s % 3600) // 60
    r = s % 60
    if h > 0:
        return f"{h}:{m:02d}:{r:02d}"
    return f"{m:02d}:{r:02d}"


def probe_video_meta(path: str) -> Dict[str, Any]:
    """Fast ffprobe extracting duration, width, height, bitrate_kbps, and codec."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,codec_name:format=duration,bit_rate",
        "-of", "json",
        path,
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15, creationflags=creationflags)
        if r.returncode != 0 or not r.stdout.strip():
            return {"duration": 0.0, "width": 0, "height": 0, "bitrate_kbps": 0, "codec": ""}
        data = json.loads(r.stdout)
        fmt = data.get("format") or {}
        streams = data.get("streams") or []
        st0 = streams[0] if streams else {}
        dur = float(fmt.get("duration") or 0.0)
        br = int(round(float(fmt.get("bit_rate") or 0.0) / 1000.0))
        return {
            "duration": round(dur, 2),
            "width": int(st0.get("width") or 0),
            "height": int(st0.get("height") or 0),
            "bitrate_kbps": br,
            "codec": str(st0.get("codec_name") or ""),
        }
    except Exception:
        return {"duration": 0.0, "width": 0, "height": 0, "bitrate_kbps": 0, "codec": ""}


def fast_file_hash(path: str) -> str:
    """Hashes file size + 64KB chunks at head, middle, and tail for instant exact-duplicate detection."""
    st = os.stat(path)
    size = st.st_size
    h = hashlib.sha256()
    h.update(str(size).encode("ascii"))
    chunk = 65536
    with open(path, "rb") as fp:
        h.update(fp.read(chunk))
        if size > chunk * 2:
            fp.seek(size // 2)
            h.update(fp.read(chunk))
        if size > chunk:
            fp.seek(max(0, size - chunk))
            h.update(fp.read(chunk))
    return h.hexdigest()[:24]


def _extract_thumb_frame(args) -> Tuple[float, Optional[np.ndarray]]:
    path, ts, width = args
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v", "error",
        "-ss", f"{ts:.2f}",
        "-i", path,
        "-frames:v", "1",
        "-vf", f"scale={width}:-2",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "4",
        "-",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=15, creationflags=creationflags)
        if r.returncode != 0 or not r.stdout:
            return ts, None
        arr = np.frombuffer(r.stdout, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return ts, img
    except Exception:
        return ts, None


def compute_frame_dhash_and_hist(img: np.ndarray) -> Tuple[str, List[float], float]:
    """
    Computes:
      - 64-bit dHash as 16-char hex string (robust to resolution/bitrate/re-encoding)
      - 24-dim normalized BGR color histogram
      - frame contrast std (used to ignore solid black/blank transition frames)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    std_val = float(np.std(gray))
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bool(bit))
    dhash_hex = f"{bits:016x}"

    # Compact 24-bin color histogram (8 bins per B,G,R channel)
    hist_parts = []
    for ch in range(3):
        h = cv2.calcHist([img], [ch], None, [8], [0, 256]).flatten()
        hist_parts.append(h)
    hist = np.concatenate(hist_parts).astype(np.float32)
    norm = float(np.linalg.norm(hist))
    if norm > 1e-6:
        hist = hist / norm
    return dhash_hex, [round(float(x), 4) for x in hist], round(std_val, 2)


def _hamming_sim(hex_a: str, hex_b: str) -> float:
    try:
        xor = int(hex_a, 16) ^ int(hex_b, 16)
        return 1.0 - (xor.bit_count() / 64.0)
    except Exception:
        return 0.0


def build_8frame_contact_sheet(
    frame_pairs: List[Tuple[float, np.ndarray]],
    out_path: str,
    cell_w: int = 240,
    cell_h: int = 135,
) -> bool:
    """Builds a crisp 4x2 contact sheet (8 frames with timestamps) for instant visual comparison."""
    valid = [(ts, img) for ts, img in frame_pairs if img is not None]
    if not valid:
        return False
    cols, rows = 4, 2
    canvas = np.full((rows * cell_h + (rows + 1) * 4, cols * cell_w + (cols + 1) * 4, 3), 15, dtype=np.uint8)

    for idx in range(min(8, len(valid))):
        ts, img = valid[idx]
        r = idx // cols
        c = idx % cols
        # Letterbox/cover crop to 16:9 cell cleanly
        ih, iw = img.shape[:2]
        scale = max(cell_w / max(iw, 1), cell_h / max(ih, 1))
        nw, nh = int(round(iw * scale)), int(round(ih * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        x0 = max(0, (nw - cell_w) // 2)
        y0 = max(0, (nh - cell_h) // 2)
        tile = resized[y0 : y0 + cell_h, x0 : x0 + cell_w].copy()

        # Draw subtle timestamp pill at bottom-right
        label = format_duration(ts)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        px = cell_w - tw - 10
        py = cell_h - 6
        cv2.rectangle(tile, (px - 4, py - th - 4), (cell_w - 4, cell_h - 3), (10, 14, 22), -1)
        cv2.putText(tile, label, (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 244, 255), 1, cv2.LINE_AA)

        top = 4 + r * (cell_h + 4)
        left = 4 + c * (cell_w + 4)
        canvas[top : top + cell_h, left : left + cell_w] = tile

    return _imwrite_unicode(out_path, canvas, quality=84)


def save_cover_thumb(img: np.ndarray, out_path: str, width: int = 320, height: int = 180) -> bool:
    if img is None:
        return False
    ih, iw = img.shape[:2]
    scale = max(width / max(iw, 1), height / max(ih, 1))
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = max(0, (nw - width) // 2)
    y0 = max(0, (nh - height) // 2)
    tile = resized[y0 : y0 + height, x0 : x0 + width]
    return _imwrite_unicode(out_path, tile, quality=84)


class VideoDedupEngine:
    """
    Handles:
      1. Video visual fingerprint indexing (fast hash + 8-frame dHash + color histogram + 8-frame contact strip)
      2. Cross-library duplicate detection (exact + visual re-encode/rename duplicates)
      3. On-demand video cover thumbnails & media metadata for the Visual Library Browser
    """

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.cache_dir = os.path.join(data_dir, "cache")
        self.thumb_dir = os.path.join(self.cache_dir, "thumbs")
        self.fp_path = os.path.join(self.cache_dir, "video_fp.json")
        os.makedirs(self.thumb_dir, exist_ok=True)

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()
        self.fp_cache: Dict[str, Any] = self._load_cache()

        self.job_state: Dict[str, Any] = {
            "status": "idle",
            "paused": False,
            "message": "",
            "current": 0,
            "total": 0,
            "saved_count": 0,
            "started_at": None,
            "finished_at": None,
            "error": None,
        }

    def _load_cache(self) -> Dict[str, Any]:
        if os.path.isfile(self.fp_path):
            try:
                with open(self.fp_path, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
                    return data if isinstance(data, dict) else {}
            except Exception:
                return {}
        return {}

    def _save_cache(self):
        tmp = self.fp_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(self.fp_cache, fp, ensure_ascii=False)
        os.replace(tmp, self.fp_path)

    def _vkey(self, path: str) -> str:
        return os.path.realpath(path)

    def _vsig(self, path: str) -> str:
        st = os.stat(path)
        return f"{st.st_size}_{int(st.st_mtime)}"

    def ensure_cover_and_meta(self, path: str) -> Dict[str, Any]:
        """Lightweight metadata + single cover thumbnail lookup/generation for Library Browser."""
        if not os.path.isfile(path):
            return {"duration": 0.0, "width": 0, "height": 0, "bitrate_kbps": 0, "cover_thumb": None}
        vk = self._vkey(path)
        sig = self._vsig(path)
        cached = self.fp_cache.get(vk)
        if cached and cached.get("sig") == sig:
            ct = cached.get("cover_thumb")
            if ct and os.path.isfile(os.path.join(self.thumb_dir, ct)):
                return cached

        meta = probe_video_meta(path)
        dur = meta["duration"]
        ts = max(1.0, dur * 0.25) if dur > 4.0 else max(0.0, dur * 0.5)
        _, img = _extract_thumb_frame((path, ts, 360))
        vhash = _md5_short(vk)
        cover_name = f"cov_{vhash}.jpg"
        cover_ok = save_cover_thumb(img, os.path.join(self.thumb_dir, cover_name)) if img is not None else False

        entry = dict(cached or {})
        entry.update({
            "path": path,
            "sig": sig,
            **meta,
            "cover_thumb": cover_name if cover_ok else entry.get("cover_thumb"),
        })
        self.fp_cache[vk] = entry
        return entry

    def get_folder_videos_with_thumbs(self, root_dir: str, folder: str, generate_missing: bool = True) -> List[Dict[str, Any]]:
        """Lists videos inside a performer folder with cached metadata & cover thumbnails."""
        fpath = folder_to_abs(root_dir, folder)
        vids = list_videos_in_dir(fpath)
        out = []
        changed = False
        missing_paths = []

        for vname in vids:
            vpath = os.path.join(fpath, vname)
            try:
                st = os.stat(vpath)
                sig = f"{st.st_size}_{int(st.st_mtime)}"
            except OSError:
                continue
            vk = self._vkey(vpath)
            cached = self.fp_cache.get(vk)
            if not (cached and cached.get("sig") == sig and cached.get("cover_thumb") and os.path.isfile(os.path.join(self.thumb_dir, cached["cover_thumb"]))):
                if generate_missing:
                    missing_paths.append(vpath)
            out.append({
                "id": _md5_short(vpath),
                "path": vpath,
                "filename": vname,
                "folder": folder,
                "size_bytes": st.st_size,
                "size_mb": round(st.st_size / (1024 * 1024), 1),
                "mtime": round(st.st_mtime, 2),
                "ext": os.path.splitext(vname)[1].lower(),
            })

        if missing_paths:
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(self.ensure_cover_and_meta, missing_paths[:60]))
            changed = True

        if changed:
            self._save_cache()

        for item in out:
            vk = self._vkey(item["path"])
            c = self.fp_cache.get(vk) or {}
            item["duration"] = c.get("duration", 0.0)
            item["duration_text"] = format_duration(c.get("duration", 0.0))
            item["width"] = c.get("width", 0)
            item["height"] = c.get("height", 0)
            item["resolution"] = f"{c['width']}×{c['height']}" if c.get("width") and c.get("height") else ""
            item["bitrate_kbps"] = c.get("bitrate_kbps", 0)
            item["codec"] = c.get("codec", "")
            ct = c.get("cover_thumb")
            item["cover_thumb"] = ct if (ct and os.path.isfile(os.path.join(self.thumb_dir, ct))) else None
            st_img = c.get("strip_thumb")
            item["strip_thumb"] = st_img if (st_img and os.path.isfile(os.path.join(self.thumb_dir, st_img))) else None

        return out

    def _index_single_video_fp(self, path: str, pool: ThreadPoolExecutor, force: bool = False) -> bool:
        vk = self._vkey(path)
        sig = self._vsig(path)
        cached = self.fp_cache.get(vk)
        if not force and cached and cached.get("sig") == sig and cached.get("hashes"):
            st_img = cached.get("strip_thumb")
            if st_img and os.path.isfile(os.path.join(self.thumb_dir, st_img)):
                return False

        fhash = fast_file_hash(path)
        meta = probe_video_meta(path)
        dur = meta["duration"]

        frame_pairs: List[Tuple[float, Optional[np.ndarray]]] = []
        if dur > 2.0:
            timestamps = np.linspace(dur * 0.10, dur * 0.90, 8).tolist()
            frame_pairs = list(pool.map(_extract_thumb_frame, [(path, ts, 320) for ts in timestamps]))
        elif dur > 0:
            frame_pairs = [_extract_thumb_frame((path, dur * 0.5, 320))]

        hashes: List[str] = []
        hists: List[List[float]] = []
        stds: List[float] = []
        valid_pairs: List[Tuple[float, np.ndarray]] = []
        for ts, img in frame_pairs:
            if img is None:
                continue
            dh, hist, std_val = compute_frame_dhash_and_hist(img)
            hashes.append(dh)
            hists.append(hist)
            stds.append(std_val)
            valid_pairs.append((ts, img))

        vhash = _md5_short(vk)
        strip_name = f"strip_{vhash}.jpg"
        cover_name = f"cov_{vhash}.jpg"
        strip_ok = build_8frame_contact_sheet(valid_pairs, os.path.join(self.thumb_dir, strip_name))
        cover_img = valid_pairs[min(2, len(valid_pairs) - 1)][1] if valid_pairs else None
        cover_ok = save_cover_thumb(cover_img, os.path.join(self.thumb_dir, cover_name)) if cover_img is not None else False

        self.fp_cache[vk] = {
            "path": path,
            "sig": sig,
            "fast_hash": fhash,
            **meta,
            "hashes": hashes,
            "hists": hists,
            "stds": stds,
            "strip_thumb": strip_name if strip_ok else None,
            "cover_thumb": cover_name if cover_ok else None,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        return True

    def start_dedup_scan(self, root_dir: str, ignored_folders: Optional[List[str]] = None) -> bool:
        with self._lock:
            if self.job_state["status"] == "running":
                return False
            self._cancel_event.clear()
            self._pause_event.set()
            self.job_state = {
                "status": "running",
                "paused": False,
                "message": "正在统计全库视频列表...",
                "current": 0,
                "total": 0,
                "saved_count": 0,
                "started_at": time.time(),
                "finished_at": None,
                "error": None,
            }
            th = threading.Thread(target=self._run_dedup_scan, args=(root_dir, ignored_folders), daemon=True)
            th.start()
            return True

    def pause(self) -> bool:
        if self.job_state.get("status") != "running":
            return False
        self._pause_event.clear()
        self.job_state["paused"] = True
        return True

    def resume(self) -> bool:
        if self.job_state.get("status") != "running":
            return False
        self._pause_event.set()
        self.job_state["paused"] = False
        return True

    def cancel(self):
        self._cancel_event.set()
        self._pause_event.set()

    def _run_dedup_scan(self, root_dir: str, ignored_folders: Optional[List[str]]):
        pool = ThreadPoolExecutor(max_workers=8)
        try:
            videos = list_all_videos_in_root(root_dir, ignored_folders=ignored_folders)
            self.job_state.update({
                "total": len(videos),
                "current": 0,
                "message": f"正在为 {len(videos)} 部视频提取 8 帧视觉指纹...",
            })
            changed = False

            def flush():
                nonlocal changed
                if changed:
                    self._save_cache()
                    changed = False

            for idx, v in enumerate(videos, 1):
                if not self._pause_event.is_set():
                    flush()
                    self.job_state["paused"] = True
                    self.job_state["message"] = f"⏸ 查重扫描已暂停（已缓存 {self.job_state['saved_count']} 部）"
                    while not self._pause_event.is_set() and not self._cancel_event.is_set():
                        time.sleep(0.25)
                    self.job_state["paused"] = False
                if self._cancel_event.is_set():
                    break

                self.job_state.update({
                    "current": idx,
                    "message": f"[视频指纹 {idx}/{len(videos)}] {v['filename'][:44]}",
                })
                updated = self._index_single_video_fp(v["path"], pool, force=False)
                if updated:
                    changed = True
                    self.job_state["saved_count"] = self.job_state.get("saved_count", 0) + 1
                    if idx % 3 == 0:
                        flush()

            flush()
            if self._cancel_event.is_set():
                self.job_state.update({
                    "status": "cancelled",
                    "paused": False,
                    "message": f"已停止（已缓存 {self.job_state['saved_count']} 部视频指纹，下次继续自动跳过）",
                    "finished_at": time.time(),
                })
                return

            elapsed = time.time() - (self.job_state["started_at"] or time.time())
            self.job_state.update({
                "status": "done",
                "paused": False,
                "message": f"视觉指纹提取完成！共覆盖 {len(videos)} 部影片（耗时 {elapsed:.1f}s）",
                "finished_at": time.time(),
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.job_state.update({
                "status": "error",
                "error": str(e),
                "message": f"查重扫描出错: {e}",
                "finished_at": time.time(),
            })
        finally:
            pool.shutdown(wait=False)

    def _compare_visual_fp(self, fa: Dict[str, Any], fb: Dict[str, Any]) -> Tuple[float, int]:
        """Compares two videos' 8-frame fingerprints with (-1, 0, +1) sliding offset tolerance."""
        ha, hb = fa.get("hashes") or [], fb.get("hashes") or []
        ca, cb = fa.get("hists") or [], fb.get("hists") or []
        sa, sb = fa.get("stds") or [], fb.get("stds") or []
        if len(ha) < 3 or len(hb) < 3:
            return 0.0, 0

        da, db = float(fa.get("duration") or 0.0), float(fb.get("duration") or 0.0)
        if da > 0 and db > 0:
            short_d = min(da, db)
            if abs(da - db) > max(15.0, short_d * 0.16):
                return 0.0, 0

        best_sim = 0.0
        best_pairs = 0
        for shift in (0, -1, 1):
            sims = []
            for i in range(len(ha)):
                j = i + shift
                if j < 0 or j >= len(hb):
                    continue
                # Skip near-solid black/blank transition frames so dark screens never trigger false matches
                if (i < len(sa) and sa[i] < 10.0) or (j < len(sb) and sb[j] < 10.0):
                    continue
                d_sim = _hamming_sim(ha[i], hb[j])
                h_sim = float(np.dot(np.asarray(ca[i], dtype=np.float32), np.asarray(cb[j], dtype=np.float32))) if (i < len(ca) and j < len(cb)) else d_sim
                sims.append(0.72 * d_sim + 0.28 * h_sim)
            if len(sims) >= 3:
                # Trim the single worst outlier frame (e.g. a momentary watermark/cut) when >= 5 frames aligned
                sims_sorted = sorted(sims, reverse=True)
                use_n = len(sims_sorted) - 1 if len(sims_sorted) >= 5 else len(sims_sorted)
                avg_sim = float(np.mean(sims_sorted[:use_n]))
                if avg_sim > best_sim:
                    best_sim = avg_sim
                    best_pairs = len(sims)
        return round(best_sim, 4), best_pairs

    def evaluate_duplicates(
        self,
        root_dir: str,
        ignored_folders: Optional[List[str]] = None,
        sim_threshold: float = 0.84,
    ) -> Dict[str, Any]:
        """Groups exact and visually identical videos across the entire library (annotation-only, never auto-deletes)."""
        videos = list_all_videos_in_root(root_dir, ignored_folders=ignored_folders)
        indexed_items = []
        for v in videos:
            vk = self._vkey(v["path"])
            sig = f"{v['size_bytes']}_{int(v['mtime'])}"
            fp = self.fp_cache.get(vk)
            if fp and fp.get("sig") == sig and fp.get("hashes"):
                indexed_items.append((v, fp))

        n = len(indexed_items)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        pair_info: Dict[Tuple[int, int], Tuple[str, float]] = {}

        # Stage 1: Exact fast-hash matches (O(N))
        by_fhash: Dict[str, List[int]] = {}
        for i, (_, fp) in enumerate(indexed_items):
            fh = fp.get("fast_hash")
            if fh:
                by_fhash.setdefault(fh, []).append(i)
        for idxs in by_fhash.values():
            if len(idxs) >= 2:
                base = idxs[0]
                for other in idxs[1:]:
                    union(base, other)
                    pair_info[(min(base, other), max(base, other))] = ("exact", 1.0)

        # Stage 2: Visual 8-frame fingerprint matches (duration-bucketed for speed)
        order_by_dur = sorted(range(n), key=lambda i: float(indexed_items[i][1].get("duration") or 0.0))
        for pos_a in range(n):
            i = order_by_dur[pos_a]
            fi = indexed_items[i][1]
            di = float(fi.get("duration") or 0.0)
            max_dur = di + max(15.0, di * 0.16)
            for pos_b in range(pos_a + 1, n):
                j = order_by_dur[pos_b]
                fj = indexed_items[j][1]
                dj = float(fj.get("duration") or 0.0)
                if di > 0 and dj > max_dur:
                    break
                if find(i) == find(j):
                    continue
                sim, pairs = self._compare_visual_fp(fi, fj)
                if sim >= sim_threshold and pairs >= 3:
                    union(i, j)
                    pair_info[(min(i, j), max(i, j))] = ("visual", sim)

        comp_map: Dict[int, List[int]] = {}
        for i in range(n):
            comp_map.setdefault(find(i), []).append(i)

        groups = []
        total_reclaimable_mb = 0.0
        g_idx = 1
        for members in sorted(comp_map.values(), key=lambda m: (-len(m), -sum(indexed_items[x][0]["size_bytes"] for x in m))):
            if len(members) < 2:
                continue
            # Determine match kind & avg similarity
            sims = []
            has_exact = False
            for a_pos in range(len(members)):
                for b_pos in range(a_pos + 1, len(members)):
                    k = (min(members[a_pos], members[b_pos]), max(members[a_pos], members[b_pos]))
                    if k in pair_info:
                        kind, s = pair_info[k]
                        sims.append(s)
                        if kind == "exact":
                            has_exact = True
            avg_sim = round(float(np.mean(sims)), 3) if sims else 1.0
            match_type = "exact" if (has_exact and avg_sim >= 0.999) else "visual"

            # Sort members by quality (resolution pixels -> bitrate -> file size) to recommend best copy to keep
            def quality_key(idx):
                v, fp = indexed_items[idx]
                px = int(fp.get("width") or 0) * int(fp.get("height") or 0)
                return (px, int(fp.get("bitrate_kbps") or 0), int(v["size_bytes"]))

            members_sorted = sorted(members, key=quality_key, reverse=True)
            group_items = []
            for rank, idx in enumerate(members_sorted):
                v, fp = indexed_items[idx]
                w, h = int(fp.get("width") or 0), int(fp.get("height") or 0)
                if rank > 0:
                    total_reclaimable_mb += v["size_mb"]
                group_items.append({
                    "id": _md5_short(v["path"]),
                    "path": v["path"],
                    "rel_path": v["rel_path"],
                    "folder": v["folder"],
                    "filename": v["filename"],
                    "size_mb": v["size_mb"],
                    "size_bytes": v["size_bytes"],
                    "duration": fp.get("duration", 0.0),
                    "duration_text": format_duration(fp.get("duration", 0.0)),
                    "width": w,
                    "height": h,
                    "resolution": f"{w}×{h}" if w and h else "未知",
                    "bitrate_kbps": int(fp.get("bitrate_kbps") or 0),
                    "codec": fp.get("codec", ""),
                    "strip_thumb": fp.get("strip_thumb"),
                    "cover_thumb": fp.get("cover_thumb"),
                    "recommended_keep": rank == 0,
                })

            groups.append({
                "group_id": f"dup_{g_idx}",
                "match_type": match_type,
                "match_label": "完全一致文件 (100%)" if match_type == "exact" else f"内容一致视觉命中 ({int(avg_sim * 100)}%)",
                "avg_sim": avg_sim,
                "count": len(group_items),
                "items": group_items,
            })
            g_idx += 1

        return {
            "root_dir": root_dir,
            "total_videos": len(videos),
            "indexed_videos": n,
            "unscanned_videos": max(0, len(videos) - n),
            "group_count": len(groups),
            "duplicate_files_count": sum(g["count"] - 1 for g in groups),
            "reclaimable_mb": round(total_reclaimable_mb, 1),
            "groups": groups,
        }
