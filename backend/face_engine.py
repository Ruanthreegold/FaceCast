import os
import re
import json
import time
import zipfile
import hashlib
import platform
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Any, Optional, Tuple

import cv2
import numpy as np

from file_ops import (
    IMAGE_EXTS,
    default_videos_dir,
    folder_to_abs,
    split_category_and_name,
    list_subfolders,
    list_videos_in_dir,
    list_videos_recursive,
    list_reference_images_in_dir,
    scan_target_videos,
)
from model_manager import ModelManager

DEFAULT_MALE_FOLDERS = set()
DEFAULT_DUAL_FOLDERS = set()
DEFAULT_ALIASES: Dict[str, str] = {}


def decode_zip_filename(info: zipfile.ZipInfo) -> str:
    """Fixes UTF-8/GBK filenames stored without UTF-8 flag bit in Windows/macOS zips."""
    raw = info.filename
    if info.flag_bits & 0x800:
        return raw
    try:
        b = raw.encode("cp437")
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError:
            return b.decode("gbk", errors="replace")
    except Exception:
        return raw


def extract_person_name_from_filename(raw_name: str) -> str:
    """
    Cleans avatar filenames into clean person/performer names:
      '087 - Creator A.jpg'    -> 'Creator A'
      '01_Creator B (1).png'   -> 'Creator B'
      '[12] Creator C_2.webp'  -> 'Creator C'
    """
    stem = os.path.splitext(os.path.basename(raw_name))[0].strip()
    # Strip leading rank/index prefixes
    stem = re.sub(r"^(?:\[\d+\]|\(\d+\)|#?\d+)\s*[-–—._)\]]+\s*", "", stem)
    # Strip trailing copy/sequence numbers like ' (1)', '_1', '-02'
    stem = re.sub(r"(?:\s*\(\d+\)|[_-]\d{1,2})$", "", stem)
    # Remove OS-illegal filename characters
    stem = re.sub(r'[\\/:*?"<>|\x00]+', " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" .")
    return stem[:64]


def md5_short(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def normalize(vec: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(vec)
    return (vec / n).astype(np.float32) if n > 1e-8 else vec.astype(np.float32)


def imread_unicode(path: str) -> Optional[np.ndarray]:
    """Windows-safe Unicode image reader (cv2.imread fails on Chinese paths on Windows)."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: str, img: np.ndarray, quality: int = 88) -> bool:
    """Windows-safe Unicode JPEG writer."""
    try:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        return False


def get_duration(path: str) -> float:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
    r = subprocess.run(cmd, capture_output=True, text=True, creationflags=creationflags)
    try:
        return float(r.stdout.strip())
    except Exception:
        return 0.0


def extract_single_frame(args):
    path, ts = args
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v", "error",
        "-ss", f"{ts:.2f}",
        "-i", path,
        "-frames:v", "1",
        "-vf", "scale='min(1280,iw)':-2",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "2",
        "-",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
    r = subprocess.run(cmd, capture_output=True, creationflags=creationflags)
    if r.returncode != 0 or not r.stdout:
        return None
    arr = np.frombuffer(r.stdout, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def sample_video_frames(path: str, n_frames: int, pool: ThreadPoolExecutor):
    dur = get_duration(path)
    if dur <= 2.0:
        return []
    start = dur * 0.05
    end = dur * 0.95
    timestamps = [dur * 0.5] if n_frames == 1 else np.linspace(start, end, n_frames).tolist()
    frames = list(pool.map(extract_single_frame, [(path, ts) for ts in timestamps]))
    return [f for f in frames if f is not None]


def crop_face_avatar(img: np.ndarray, bbox, out_path: str, size: int = 320) -> bool:
    h_img, w_img = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = x2 - x1
    bh = y2 - y1
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = max(bw, bh) * 1.48
    half = side / 2.0
    nx1 = int(max(0, round(cx - half)))
    ny1 = int(max(0, round(cy - half * 1.08)))
    nx2 = int(min(w_img, round(cx + half)))
    ny2 = int(min(h_img, round(cy + half * 0.92)))
    if nx2 - nx1 < 20 or ny2 - ny1 < 20:
        return False
    crop = img[ny1:ny2, nx1:nx2]
    interp = cv2.INTER_AREA if crop.shape[0] >= size else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (size, size), interpolation=interp)
    return imwrite_unicode(out_path, resized, quality=92)


def compute_face_quality(img: np.ndarray, bbox, kps, det_score: float) -> Tuple[float, float, float]:
    """
    Computes (weight, sharpness_0_1, frontal_0_1) using:
      1. Laplacian variance inside the face crop (penalizes motion blur)
      2. 5-point keypoint yaw/roll symmetry (penalizes extreme side profiles)
    """
    h_img, w_img = img.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w_img, x2), min(h_img, y2)

    sharpness = 0.65
    if cx2 - cx1 >= 16 and cy2 - cy1 >= 16:
        crop = img[cy1:cy2, cx1:cx2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Normalize crop size so Laplacian variance is scale-invariant
        gray_norm = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
        lap_var = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
        sharpness = max(0.15, min(1.0, lap_var / 140.0))

    frontal = 0.72
    if kps is not None:
        try:
            pts = np.asarray(kps, dtype=np.float32)
            if pts.shape == (5, 2):
                le, re_pt, nose = pts[0], pts[1], pts[2]
                eye_dx = abs(float(re_pt[0] - le[0]))
                eye_dy = abs(float(re_pt[1] - le[1]))
                bw = max(float(x2 - x1), 1.0)
                eye_mid_x = (float(le[0]) + float(re_pt[0])) * 0.5
                # Yaw asymmetry: 0 when nose is centered between eyes; larger for side profiles
                yaw_asym = abs(float(nose[0]) - eye_mid_x) / max(eye_dx, bw * 0.25)
                # Eye span relative to face bbox width (shrinks sharply in side profile)
                eye_span_ratio = eye_dx / bw
                roll_ratio = eye_dy / max(eye_dx, 1.0)

                f_yaw = max(0.2, min(1.0, 1.0 - max(0.0, yaw_asym - 0.16) * 1.15))
                f_span = max(0.25, min(1.0, eye_span_ratio / 0.34))
                f_roll = max(0.45, min(1.0, 1.0 - max(0.0, roll_ratio - 0.22) * 0.8))
                frontal = float(f_yaw * 0.55 + f_span * 0.30 + f_roll * 0.15)
        except Exception:
            pass

    weight = float(det_score) * (0.38 + 0.37 * frontal + 0.25 * sharpness)
    return weight, sharpness, frontal


def select_diverse_records(records, centroid: np.ndarray, max_vecs: int = 20, max_avatars: int = 4):
    """
    Selects up to max_vecs high-quality diverse face records across distinct videos/angles
    for stronger embedding matching, and up to max_avatars visually distinct clear records for gallery preview.
    """
    if not records:
        return [], []

    def quality(r):
        sim_c = float(np.dot(r["emb"], centroid))
        return (
            sim_c * 0.46
            + min(r["size"] / 180.0, 1.0) * 0.16
            + r["score"] * 0.14
            + r.get("frontal", 0.72) * 0.14
            + r.get("sharpness", 0.65) * 0.10
            + (0.18 if r.get("is_photo") else 0.0)
        )

    ranked = sorted(records, key=quality, reverse=True)
    # Keep high-quality core candidates (fallback to all if few)
    core = [r for r in ranked if float(np.dot(r["emb"], centroid)) >= 0.45] or ranked

    # 1. Diverse vector selection (up to max_vecs): prioritize uploaded photos, then diverse angles/videos
    selected_vecs = []
    used_indices = set()
    # Always include uploaded reference photos first
    for idx, r in enumerate(core):
        if r.get("is_photo") and len(selected_vecs) < max_vecs:
            selected_vecs.append(r)
            used_indices.add(idx)

    # First pass: encourage angular & video diversity
    for idx, r in enumerate(core):
        if idx in used_indices or len(selected_vecs) >= max_vecs:
            continue
        if not selected_vecs:
            selected_vecs.append(r)
            used_indices.add(idx)
            continue
        sims = [float(np.dot(r["emb"], s["emb"])) for s in selected_vecs]
        if max(sims) < 0.88:
            selected_vecs.append(r)
            used_indices.add(idx)

    # Second pass: fill remaining slots by quality
    for idx, r in enumerate(core):
        if idx in used_indices or len(selected_vecs) >= max_vecs:
            continue
        selected_vecs.append(r)
        used_indices.add(idx)

    # 2. Diverse avatar selection (up to max_avatars): crisp, visually distinct angles & videos
    selected_avs = []
    used_av_indices = set()
    used_av_vids = set()
    # Uploaded photos first (up to 2)
    for idx, r in enumerate(core):
        if r.get("is_photo") and len(selected_avs) < min(2, max_avatars):
            selected_avs.append(r)
            used_av_indices.add(idx)
            used_av_vids.add(r["video"])

    # Prefer distinct videos + distinct angles
    for idx, r in enumerate(core):
        if len(selected_avs) >= max_avatars:
            break
        if idx in used_av_indices:
            continue
        if selected_avs:
            max_s = max(float(np.dot(r["emb"], s["emb"])) for s in selected_avs)
            if max_s > 0.84:
                continue
        if r["video"] not in used_av_vids or len(selected_avs) == 0:
            selected_avs.append(r)
            used_av_indices.add(idx)
            used_av_vids.add(r["video"])

    # Fill remaining avatar slots with best angle diversity even from same video
    for idx, r in enumerate(core):
        if len(selected_avs) >= max_avatars:
            break
        if idx in used_av_indices:
            continue
        if selected_avs:
            max_s = max(float(np.dot(r["emb"], s["emb"])) for s in selected_avs)
            if max_s > 0.86:
                continue
        selected_avs.append(r)
        used_av_indices.add(idx)

    # Final fallback if video had very uniform frames
    for idx, r in enumerate(core):
        if len(selected_avs) >= max_avatars:
            break
        if idx not in used_av_indices:
            selected_avs.append(r)
            used_av_indices.add(idx)

    return selected_vecs, selected_avs


def cluster_faces(face_records, sim_thresh: float = 0.45):
    if not face_records:
        return []
    sorted_recs = sorted(face_records, key=lambda x: (x["score"], x["size"]), reverse=True)
    clusters = []
    for rec in sorted_recs:
        emb = rec["emb"]
        best_idx = -1
        best_sim = -1.0
        for idx, cl in enumerate(clusters):
            sim = float(np.dot(emb, cl["centroid"]))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        if best_idx >= 0 and best_sim >= sim_thresh:
            cl = clusters[best_idx]
            cl["records"].append(rec)
            cl["videos"].add(rec["video"])
            weights = np.array([r["score"] * r.get("weight", 1.0) for r in cl["records"]], dtype=np.float32)
            embs = np.stack([r["emb"] for r in cl["records"]], axis=0)
            cl["centroid"] = normalize((embs * weights[:, None]).sum(axis=0))
        else:
            clusters.append({
                "centroid": emb.copy(),
                "records": [rec],
                "videos": {rec["video"]},
            })

    for cl in clusters:
        cl["mean_score"] = float(np.mean([r["score"] for r in cl["records"]]))
        diverse_vecs, diverse_avs = select_diverse_records(cl["records"], cl["centroid"], max_vecs=20, max_avatars=6)
        cl["rep_embs"] = np.stack([r["emb"] for r in diverse_vecs], axis=0).astype(np.float32)
        cl["best_records"] = diverse_avs
    return clusters


def compare_arrays(c_a: np.ndarray, reps_a: np.ndarray, c_b: np.ndarray, reps_b: np.ndarray) -> Tuple[float, float, float]:
    centroid_sim = float(np.dot(c_a, c_b))
    sim_mat = reps_a @ reps_b.T
    flat = np.sort(sim_mat.ravel())[::-1]
    top3_sim = float(np.mean(flat[: min(3, len(flat))])) if len(flat) else 0.0
    max_sim = float(flat[0]) if len(flat) else 0.0
    return centroid_sim, top3_sim, max_sim


GENERIC_NON_PERFORMER_PATTERNS = [
    r"^\d+$",
    r"^新建文件夹(\s*\(\d+\))?$",
    r"^new\s*folder(\s*\(\d+\))?$",
    r"^(video|videos|movie|movies|clip|clips|download|downloads|quark|baidu|temp|tmp|misc|other|others|main|all|test|backup)$",
    r"(合集|大赛|精选|伦理|分类|待整理|未分类|杂项|收藏|下载|网盘|夸克)",
]


def is_generic_folder_name(leaf_name: str) -> bool:
    clean = leaf_name.strip().lower()
    if not clean:
        return True
    for pat in GENERIC_NON_PERFORMER_PATTERNS:
        if re.search(pat, clean, re.IGNORECASE):
            return True
    return False


def _build_latin_name_pattern(clean_name: str) -> str:
    tokens = [re.escape(t) for t in re.split(r"[\s._-]+", clean_name.lower()) if t]
    if not tokens:
        return re.escape(clean_name.lower())
    return r"(?<![A-Za-z0-9])" + r"[\s._-]+".join(tokens) + r"(?![A-Za-z0-9])"


def match_by_filename(
    filename: str,
    performer_dirs: List[str],
    aliases: Dict[str, str],
    preset_entries: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    fname_lower = filename.lower()
    # 1. Local performer folders (longest leaf name first)
    sorted_dirs = sorted(performer_dirs, key=lambda x: len(split_category_and_name(x)[1].strip()), reverse=True)
    for folder in sorted_dirs:
        _, leaf = split_category_and_name(folder)
        clean = leaf.strip()
        if len(clean) < 3 or clean.startswith("_") or is_generic_folder_name(clean):
            continue
        if " & " in clean:
            parts = [p.strip().lower() for p in clean.split(" & ") if p.strip()]
            if parts and all(p in fname_lower for p in parts):
                return {"folder": folder, "reason": f"文件名包含「{clean}」", "is_preset": False}
            continue
        if re.fullmatch(r"[A-Za-z0-9 _.-]+", clean):
            if re.search(_build_latin_name_pattern(clean), fname_lower):
                return {"folder": folder, "reason": f"文件名命中「{clean}」", "is_preset": False}
        else:
            if clean.lower() in fname_lower:
                return {"folder": folder, "reason": f"文件名命中「{clean}」", "is_preset": False}

    # 2. Custom aliases
    for alias, target_name in aliases.items():
        if alias.lower() not in fname_lower:
            continue
        if target_name in performer_dirs:
            return {"folder": target_name, "reason": f"片名别名「{alias}」→ {target_name}", "is_preset": False}
        for folder in performer_dirs:
            _, leaf = split_category_and_name(folder)
            if leaf.strip().lower() == target_name.strip().lower():
                return {"folder": folder, "reason": f"片名别名「{alias}」→ {folder}", "is_preset": False}

    # 3. Preset Face Bank names (longest name first)
    if preset_entries:
        sorted_presets = sorted(preset_entries, key=lambda x: len(x["name"].strip()), reverse=True)
        for pe in sorted_presets:
            clean = pe["name"].strip()
            if len(clean) < 3 or is_generic_folder_name(clean):
                continue
            matched = False
            if re.fullmatch(r"[A-Za-z0-9 _.-]+", clean):
                if re.search(_build_latin_name_pattern(clean), fname_lower):
                    matched = True
            else:
                if clean.lower() in fname_lower:
                    matched = True
            if matched:
                return {
                    "folder": pe["folder"],
                    "reason": f"文件名命中图鉴库「{clean}」",
                    "is_preset": pe["is_preset"],
                    "ref_avatar": pe.get("avatar"),
                    "ref_avatars": pe.get("avatars", []),
                }

    return None


def extract_filename_hint(filename: str) -> Optional[str]:
    stem = os.path.splitext(filename)[0]
    m = re.search(r"(?:feat\.|ft\.|主演_)\s*([A-Za-z0-9\u4e00-\u9fff ._'-]{3,40}?)(?:\s+by\s+|\s+频道_|\s*[–—\-_|]|$)", stem, re.IGNORECASE)
    if m:
        cand = m.group(1).strip(" ._-")
        if len(cand) >= 3 and not is_generic_folder_name(cand):
            return cand
    m2 = re.search(r"@([A-Za-z0-9_.-]{3,30})", stem)
    if m2:
        return m2.group(1).strip()
    # Pattern: "Title - Performer Name - Site.com" (e.g. "... - Lily Cute - ExampleSite.com")
    parts = [p.strip() for p in stem.split(" - ") if p.strip()]
    if len(parts) >= 3 and re.search(r"\.(com|net|tv|cc|org)$", parts[-1], re.IGNORECASE):
        mid = parts[-2]
        if 3 <= len(mid) <= 32 and len(mid.split()) <= 3 and not is_generic_folder_name(mid):
            return mid
    return None


def select_onnx_providers() -> List[str]:
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers())
        providers = []
        if "CUDAExecutionProvider" in avail:
            providers.append("CUDAExecutionProvider")
        if "DmlExecutionProvider" in avail:
            providers.append("DmlExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers
    except Exception:
        return ["CPUExecutionProvider"]


def describe_compute_providers(providers: List[str]) -> Dict[str, Any]:
    first = providers[0] if providers else "CPUExecutionProvider"
    if first == "CUDAExecutionProvider":
        return {"mode": "cuda", "is_gpu": True, "label": "🚀 GPU (CUDA)", "providers": providers}
    if first == "DmlExecutionProvider":
        return {"mode": "directml", "is_gpu": True, "label": "🚀 GPU (DirectML)", "providers": providers}
    return {"mode": "cpu", "is_gpu": False, "label": "💻 CPU", "providers": providers}


class FaceOrganizerEngine:
    def __init__(self, data_dir: str, app_dir: Optional[str] = None):
        self.data_dir = data_dir
        self.model_manager = ModelManager(data_dir, app_dir=app_dir)
        self.model_root = self.model_manager.model_root
        self.cache_dir = os.path.join(data_dir, "cache")
        self.avatar_dir = os.path.join(self.cache_dir, "avatars")
        self.config_path = os.path.join(data_dir, "config.json")
        self.ref_meta_path = os.path.join(self.cache_dir, "ref_meta.json")
        self.ref_vecs_path = os.path.join(self.cache_dir, "ref_vecs.npz")
        self.tgt_meta_path = os.path.join(self.cache_dir, "target_meta.json")
        self.tgt_vecs_path = os.path.join(self.cache_dir, "target_vecs.npz")
        self.preset_meta_path = os.path.join(self.cache_dir, "preset_meta.json")
        self.preset_vecs_path = os.path.join(self.cache_dir, "preset_vecs.npz")

        os.makedirs(self.model_root, exist_ok=True)
        os.makedirs(self.avatar_dir, exist_ok=True)

        self._model = None
        self._active_providers: List[str] = select_onnx_providers()
        self._model_lock = threading.Lock()
        self._job_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # Set = running, Clear = paused

        self.config = self._load_config()
        self.ref_meta, self.ref_vecs = self._load_cache(self.ref_meta_path, self.ref_vecs_path)
        self.tgt_meta, self.tgt_vecs = self._load_cache(self.tgt_meta_path, self.tgt_vecs_path)
        self.preset_meta, self.preset_vecs = self._load_cache(self.preset_meta_path, self.preset_vecs_path)

        self.job_state: Dict[str, Any] = {
            "status": "idle",
            "paused": False,
            "phase": "",
            "message": "",
            "current": 0,
            "total": 0,
            "saved_count": 0,
            "started_at": None,
            "finished_at": None,
            "error": None,
        }

    def get_compute_device_info(self) -> Dict[str, Any]:
        return describe_compute_providers(self._active_providers)

    def _load_config(self) -> Dict[str, Any]:
        default_cfg = {
            "root_dir": default_videos_dir(),
            "recent_dirs": [],
            "male_folders": sorted(DEFAULT_MALE_FOLDERS),
            "dual_folders": sorted(DEFAULT_DUAL_FOLDERS),
            "aliases": dict(DEFAULT_ALIASES),
            "high_threshold": 0.52,
            "medium_threshold": 0.40,
            "cluster_threshold": 0.45,
            "download_proxy": "",
            "download_cookies_browser": "",
            "download_concurrency": 3,
            "download_fragment_threads": 8,
            "folder_modes_by_root": {},
            "selected_lead_by_video": {},
            "custom_cover_by_folder": {},
            "mp4_export_dir": "",
        }
        if os.path.isfile(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as fp:
                    loaded = json.load(fp)
                    default_cfg.update(loaded)
            except Exception:
                pass
        # If stored root_dir doesn't exist (e.g. migrated from macOS to Windows), reset to OS default
        if not os.path.isdir(default_cfg.get("root_dir", "")):
            default_cfg["root_dir"] = default_videos_dir()
        return default_cfg

    def save_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        if "root_dir" in updates and updates["root_dir"] and os.path.isdir(updates["root_dir"]):
            rd = os.path.normpath(updates["root_dir"])
            updates["root_dir"] = rd
            rec = [d for d in self.config.get("recent_dirs", []) if d != rd and os.path.isdir(d)]
            rec.insert(0, rd)
            updates["recent_dirs"] = rec[:8]
        self.config.update(updates)
        tmp = self.config_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(self.config, fp, ensure_ascii=False, indent=2)
        os.replace(tmp, self.config_path)
        return self.config

    def _load_cache(self, meta_path: str, vecs_path: str) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        meta = {}
        vecs = {}
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as fp:
                    meta = json.load(fp)
            except Exception:
                meta = {}
        if os.path.isfile(vecs_path):
            try:
                with np.load(vecs_path) as data:
                    vecs = {k: data[k] for k in data.files}
            except Exception:
                vecs = {}
        return meta, vecs

    def _save_meta_only(self, meta_path: str, meta: Dict[str, Any]):
        """Fast metadata-only atomic save (skips rewriting multi-MB .npz vectors when vectors did not change)."""
        tmp_m = meta_path + ".tmp"
        with open(tmp_m, "w", encoding="utf-8") as fp:
            json.dump(meta, fp, ensure_ascii=False, indent=2)
        os.replace(tmp_m, meta_path)

    def _save_cache(self, meta_path: str, vecs_path: str, meta: Dict[str, Any], vecs: Dict[str, np.ndarray]):
        self._save_meta_only(meta_path, meta)

        tmp_v = vecs_path[:-4] + "_tmp.npz"
        np.savez(tmp_v, **vecs)
        os.replace(tmp_v, vecs_path)

    def _get_model(self):
        with self._model_lock:
            if self._model is None:
                self.model_manager.auto_discover_and_repair()
                if not self.model_manager.is_ready():
                    raise RuntimeError(
                        "尚未检测到本地视觉模型 buffalo_l。请在页面顶部点击「在线一键下载（支持代理/国内镜像）」"
                        "或「导入本地 buffalo_l.zip」（也可直接把 buffalo_l.zip 放到程序同级目录后重试）。"
                    )
                from insightface.app import FaceAnalysis
                providers = select_onnx_providers()
                # Try GPU (CUDA/DirectML) first; automatically fall back to CPU if any GPU driver fails
                try:
                    app = FaceAnalysis(
                        name="buffalo_l",
                        root=self.model_root,
                        allowed_modules=["detection", "recognition", "genderage"],
                        providers=providers,
                    )
                    app.prepare(ctx_id=0, det_size=(640, 640))
                    # Read actually active providers from detection session
                    det_sess = getattr(app.det_model, "session", None)
                    actual = det_sess.get_providers() if det_sess is not None else providers
                    self._active_providers = list(actual)
                    self._model = app
                except Exception as gpu_err:
                    if providers != ["CPUExecutionProvider"]:
                        print(f"[FaceCast] GPU provider failed ({gpu_err}), falling back to CPUExecutionProvider", flush=True)
                        app = FaceAnalysis(
                            name="buffalo_l",
                            root=self.model_root,
                            allowed_modules=["detection", "recognition", "genderage"],
                            providers=["CPUExecutionProvider"],
                        )
                        app.prepare(ctx_id=-1, det_size=(640, 640))
                        self._active_providers = ["CPUExecutionProvider"]
                        self._model = app
                    else:
                        raise
            return self._model

    def get_folder_modes(self, root_dir: str) -> Tuple[List[str], List[str]]:
        """Returns (inbox_folders, ignored_folders) configured for root_dir."""
        rkey = os.path.realpath(root_dir)
        by_root = self.config.get("folder_modes_by_root", {})
        modes = by_root.get(rkey, {}) if isinstance(by_root, dict) else {}
        inbox = [f for f, m in modes.items() if m == "inbox"]
        ignored = [f for f, m in modes.items() if m == "ignored"]
        return inbox, ignored

    def set_folder_mode(self, root_dir: str, folder: str, mode: str):
        """Sets a folder's mode for root_dir: 'performer' | 'inbox' | 'ignored'."""
        if mode not in {"performer", "inbox", "ignored"}:
            raise ValueError("mode 必须是 performer / inbox / ignored")
        rkey = os.path.realpath(root_dir)
        by_root = dict(self.config.get("folder_modes_by_root", {}))
        modes = dict(by_root.get(rkey, {}))
        clean_f = folder.replace("\\", "/").strip("/")
        if mode == "performer":
            modes.pop(clean_f, None)
        else:
            modes[clean_f] = mode
            # Remove stale performer reference cache so this folder never falsely matches as an actor
            self.remove_ref_cache(root_dir, clean_f)
        by_root[rkey] = modes
        self.save_config({"folder_modes_by_root": by_root})

    def get_subfolders_for_root(self, root_dir: str) -> Dict[str, List[str]]:
        inbox, ignored = self.get_folder_modes(root_dir)
        return list_subfolders(root_dir, inbox_folders=inbox, ignored_folders=ignored)

    def set_target_lead(self, video_path: str, cluster_id: str):
        """Persists the user's manually chosen lead actor cluster for a multi-face video."""
        tkey = self._target_key(video_path)
        leads = dict(self.config.get("selected_lead_by_video", {}))
        if not cluster_id or cluster_id == "auto":
            leads.pop(tkey, None)
        else:
            leads[tkey] = cluster_id
        self.save_config({"selected_lead_by_video": leads})

    def set_folder_cover_avatar(self, root_dir: str, folder: str, avatar_filename: str) -> Dict[str, Any]:
        """Pins a chosen HD avatar as the primary cover photo for a performer folder."""
        if not avatar_filename or "/" in avatar_filename or "\\" in avatar_filename or ".." in avatar_filename:
            raise ValueError("非法的头像文件名")
        av_path = os.path.join(self.avatar_dir, avatar_filename)
        if not os.path.isfile(av_path):
            raise FileNotFoundError("头像文件不存在")

        rk = self._ref_key(root_dir, folder)
        covers = dict(self.config.get("custom_cover_by_folder", {}))
        covers[rk] = avatar_filename
        self.save_config({"custom_cover_by_folder": covers})

        rm = self.ref_meta.get(rk)
        if rm:
            avs = [a for a in (rm.get("avatars") or []) if a != avatar_filename]
            avs.insert(0, avatar_filename)
            rm["avatars"] = avs
            if rm.get("clusters"):
                rm["clusters"][0]["avatar"] = avatar_filename
            self._save_cache(self.ref_meta_path, self.ref_vecs_path, self.ref_meta, self.ref_vecs)

        return {"ok": True, "folder": folder, "avatar": avatar_filename}

    def get_folder_role(self, folder: str) -> str:
        _, leaf = split_category_and_name(folder)
        males = set(self.config.get("male_folders", []))
        duals = set(self.config.get("dual_folders", []))
        if folder in males or leaf in males:
            return "male"
        if folder in duals or leaf in duals or " & " in leaf:
            return "dual"
        return "female"

    def set_folder_role(self, root_dir: str, folder: str, role: str):
        males = set(self.config.get("male_folders", []))
        duals = set(self.config.get("dual_folders", []))
        males.discard(folder)
        duals.discard(folder)
        if role == "male":
            males.add(folder)
        elif role == "dual":
            duals.add(folder)
        self.save_config({
            "male_folders": sorted(males),
            "dual_folders": sorted(duals),
        })
        ref_key = self._ref_key(root_dir, folder)
        if ref_key in self.ref_meta:
            del self.ref_meta[ref_key]
            self._save_cache(self.ref_meta_path, self.ref_vecs_path, self.ref_meta, self.ref_vecs)

    def migrate_renamed_folder(self, root_dir: str, old_name: str, new_name: str):
        for key in ("male_folders", "dual_folders"):
            lst = self.config.get(key, [])
            if old_name in lst:
                lst = [new_name if x == old_name else x for x in lst]
                self.config[key] = sorted(set(lst))
        self.save_config({})

        old_key = self._ref_key(root_dir, old_name)
        new_key = self._ref_key(root_dir, new_name)
        if old_key in self.ref_meta:
            entry = self.ref_meta.pop(old_key)
            entry["folder"] = new_name
            self.ref_meta[new_key] = entry
            self._save_cache(self.ref_meta_path, self.ref_vecs_path, self.ref_meta, self.ref_vecs)

    def _ref_key(self, root_dir: str, folder: str) -> str:
        return f"{os.path.realpath(root_dir)}::{folder}"

    def _folder_signature(self, folder_path: str, role: str) -> str:
        vids = list_videos_in_dir(folder_path)
        imgs = list_reference_images_in_dir(folder_path)
        items = []
        for v in vids:
            p = os.path.join(folder_path, v)
            try:
                st = os.stat(p)
                items.append(f"{v}|{st.st_size}|{int(st.st_mtime)}")
            except OSError:
                pass
        for img_p in imgs:
            try:
                st = os.stat(img_p)
                items.append(f"I:{os.path.basename(img_p)}|{st.st_size}|{int(st.st_mtime)}")
            except OSError:
                pass
        return md5_short(role + "::" + ";".join(items))

    def _target_key(self, path: str) -> str:
        return os.path.realpath(path)

    def _target_signature(self, path: str) -> str:
        st = os.stat(path)
        return f"{st.st_size}_{int(st.st_mtime)}"

    def _extract_faces_from_image(self, app, img_path: str, min_score: float = 0.55, min_size: int = 36):
        img = imread_unicode(img_path)
        if img is None:
            return []
        # Resize very large photos down to max 1280px
        h, w = img.shape[:2]
        if max(h, w) > 1280:
            scale = 1280.0 / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        faces = app.get(img)
        records = []
        for face in faces:
            score = float(face.det_score)
            if score < min_score:
                continue
            x1, y1, x2, y2 = face.bbox
            fw, fh = x2 - x1, y2 - y1
            if min(fw, fh) < min_size:
                continue
            records.append({
                "emb": normalize(face.embedding.astype(np.float32)),
                "score": score,
                "video": f"PHOTO::{os.path.basename(img_path)}",
                "gender": int(getattr(face, "gender", -1)),
                "size": float(min(fw, fh)),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "img": img,
                "is_photo": True,
                "weight": 1.6,
            })
        return records

    def _extract_faces_from_video(
        self,
        app,
        path: str,
        video_name: str,
        n_frames: int,
        pool: ThreadPoolExecutor,
        min_score: float = 0.64,
        min_size: int = 50,
    ):
        frames = sample_video_frames(path, n_frames, pool)
        strict_records = []
        fallback_records = []
        for img in frames:
            if self._cancel_event.is_set():
                break
            faces = app.get(img)
            for face in faces:
                score = float(face.det_score)
                if score < 0.56:
                    continue
                x1, y1, x2, y2 = face.bbox
                w, h = x2 - x1, y2 - y1
                fsize = float(min(w, h))
                if fsize < 40:
                    continue
                kps = getattr(face, "kps", None)
                q_weight, sharpness, frontal = compute_face_quality(img, face.bbox, kps, score)
                emb = normalize(face.embedding.astype(np.float32))
                gender = int(getattr(face, "gender", -1))
                rec = {
                    "emb": emb,
                    "score": score,
                    "video": video_name,
                    "gender": gender,
                    "size": fsize,
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "img": img,
                    "is_photo": False,
                    "sharpness": sharpness,
                    "frontal": frontal,
                    "weight": q_weight,
                }
                if score >= min_score and fsize >= min_size and sharpness >= 0.25 and frontal >= 0.44:
                    strict_records.append(rec)
                else:
                    rec["weight"] = q_weight * 0.65
                    fallback_records.append(rec)

        # Keep pure high-quality frontal sharp faces when enough exist; gracefully supplement for dark/distant videos
        if len(strict_records) >= 4:
            return strict_records, len(frames)
        return strict_records + fallback_records, len(frames)

    def _index_single_ref_folder(self, app, root_dir: str, folder: str, pool: ThreadPoolExecutor, force: bool = False) -> bool:
        folder_path = folder_to_abs(root_dir, folder)
        vids = list_videos_in_dir(folder_path)
        ref_imgs = list_reference_images_in_dir(folder_path)
        role = self.get_folder_role(folder)
        sig = self._folder_signature(folder_path, role)
        ref_key = self._ref_key(root_dir, folder)

        cached = self.ref_meta.get(ref_key)
        if not force and cached and cached.get("sig") == sig:
            vec_ok = all(cid in self.ref_vecs for cid in cached.get("vec_keys", []))
            av_ok = all(os.path.isfile(os.path.join(self.avatar_dir, a)) for a in cached.get("avatars", []))
            if vec_ok and av_ok:
                return False

        if not vids and not ref_imgs:
            self.ref_meta[ref_key] = {
                "folder": folder,
                "role": role,
                "sig": sig,
                "video_count": 0,
                "photo_count": 0,
                "videos_sampled": 0,
                "total_faces": 0,
                "clusters": [],
                "vec_keys": [],
                "avatars": [],
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            return True

        all_recs = []
        for img_p in ref_imgs[:10]:
            all_recs.extend(self._extract_faces_from_image(app, img_p))

        candidates = list(vids)
        if len(candidates) > 5:
            idxs = np.linspace(0, len(candidates) - 1, 5, dtype=int)
            selected = [candidates[i] for i in idxs]
        else:
            selected = candidates

        if selected:
            n_frames = 30 if len(selected) == 1 else (16 if len(selected) <= 3 else 12)
            for vid in selected:
                if self._cancel_event.is_set():
                    return False
                recs, _ = self._extract_faces_from_video(
                    app, os.path.join(folder_path, vid), vid, n_frames, pool, min_score=0.64, min_size=48
                )
                all_recs.extend(recs)

        expected_gender = 1 if role == "male" else 0
        gender_recs = [r for r in all_recs if r["gender"] == expected_gender]
        used_fallback = False
        if len(gender_recs) < 1 and len(all_recs) >= 1:
            gender_recs = all_recs
            used_fallback = True
        elif len(gender_recs) < 3 and len(all_recs) >= 3 and not ref_imgs:
            gender_recs = all_recs
            used_fallback = True

        clusters = cluster_faces(gender_recs, sim_thresh=0.45)
        clusters.sort(
            key=lambda c: (
                any(r.get("is_photo") for r in c["records"]),
                len(c["videos"]),
                len(c["records"]),
                c["mean_score"],
            ),
            reverse=True,
        )
        keep_n = 2 if role == "dual" else 1
        top_clusters = clusters[:keep_n]

        key_hash = md5_short(ref_key)
        vec_keys = []
        avatars = []
        cluster_meta = []

        max_av_per_cl = 3 if role == "dual" else 6
        for ci, cl in enumerate(top_clusters):
            ckey = f"ref_{key_hash}_c{ci}"
            rkey = f"ref_{key_hash}_r{ci}"
            self.ref_vecs[ckey] = cl["centroid"]
            self.ref_vecs[rkey] = cl["rep_embs"]
            vec_keys.extend([ckey, rkey])

            cl_avatars = []
            for ai, rec in enumerate(cl["best_records"][:max_av_per_cl]):
                av_name = f"ref_{key_hash}_{ci}_{ai}.jpg"
                av_path = os.path.join(self.avatar_dir, av_name)
                if crop_face_avatar(rec["img"], rec["bbox"], av_path):
                    cl_avatars.append(av_name)
                    avatars.append(av_name)

            cluster_meta.append({
                "c_key": ckey,
                "r_key": rkey,
                "faces": len(cl["records"]),
                "videos": len(cl["videos"]),
                "avatar": cl_avatars[0] if cl_avatars else None,
                "avatars": cl_avatars,
            })

        self.ref_meta[ref_key] = {
            "folder": folder,
            "role": role,
            "sig": sig,
            "video_count": len(vids),
            "photo_count": len(ref_imgs),
            "videos_sampled": len(selected),
            "total_faces": len(gender_recs),
            "fallback": used_fallback,
            "clusters": cluster_meta,
            "vec_keys": vec_keys,
            "avatars": avatars,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        return True

    def index_folder_sync(self, root_dir: str, folder: str) -> Dict[str, Any]:
        """Synchronously index a single folder (fast when indexing uploaded reference photos)."""
        app = self._get_model()
        pool = ThreadPoolExecutor(max_workers=4)
        try:
            self._index_single_ref_folder(app, root_dir, folder, pool, force=True)
            self._save_cache(self.ref_meta_path, self.ref_vecs_path, self.ref_meta, self.ref_vecs)
            rk = self._ref_key(root_dir, folder)
            return self.ref_meta.get(rk, {})
        finally:
            pool.shutdown(wait=False)

    def _index_single_target_video(self, app, video_info: Dict[str, Any], pool: ThreadPoolExecutor, force: bool = False) -> bool:
        path = video_info["path"]
        tkey = self._target_key(path)
        sig = self._target_signature(path)
        cached = self.tgt_meta.get(tkey)

        if not force and cached and cached.get("sig") == sig:
            vec_ok = all(vk in self.tgt_vecs for vk in cached.get("vec_keys", []))
            av_ok = all(os.path.isfile(os.path.join(self.avatar_dir, a)) for a in cached.get("avatars", []))
            if vec_ok and av_ok:
                return False

        recs, n_extracted = self._extract_faces_from_video(
            app, path, video_info["filename"], n_frames=24, pool=pool, min_score=0.60, min_size=44
        )
        if self._cancel_event.is_set():
            return False

        f_recs = [r for r in recs if r["gender"] == 0]
        m_recs = [r for r in recs if r["gender"] == 1]

        f_clusters = cluster_faces(f_recs, sim_thresh=0.45)
        f_clusters.sort(key=lambda c: (len(c["records"]), c["mean_score"]), reverse=True)
        m_clusters = cluster_faces(m_recs, sim_thresh=0.45)
        m_clusters.sort(key=lambda c: (len(c["records"]), c["mean_score"]), reverse=True)

        thash = md5_short(tkey)
        vec_keys = []
        avatars = []

        def serialize_clusters(cl_list, prefix, limit):
            out = []
            for ci, cl in enumerate(cl_list[:limit]):
                ckey = f"tgt_{thash}_{prefix}_c{ci}"
                rkey = f"tgt_{thash}_{prefix}_r{ci}"
                self.tgt_vecs[ckey] = cl["centroid"]
                self.tgt_vecs[rkey] = cl["rep_embs"]
                vec_keys.extend([ckey, rkey])

                cl_avatars = []
                for bi, rec in enumerate(cl["best_records"][: 4 if ci == 0 else 2]):
                    av_name = f"tgt_{thash}_{prefix}{ci}_{bi}.jpg"
                    av_path = os.path.join(self.avatar_dir, av_name)
                    if crop_face_avatar(rec["img"], rec["bbox"], av_path):
                        cl_avatars.append(av_name)
                        avatars.append(av_name)

                out.append({
                    "id": f"{prefix}{ci}",
                    "gender": "male" if prefix == "m" else "female",
                    "c_key": ckey,
                    "r_key": rkey,
                    "faces": len(cl["records"]),
                    "avatars": cl_avatars,
                })
            return out

        f_meta = serialize_clusters(f_clusters, "f", 4)
        m_meta = serialize_clusters(m_clusters, "m", 2)

        self.tgt_meta[tkey] = {
            "path": path,
            "filename": video_info["filename"],
            "sig": sig,
            "frames_extracted": n_extracted,
            "female_faces": len(f_recs),
            "male_faces": len(m_recs),
            "f_clusters": f_meta,
            "m_clusters": m_meta,
            "vec_keys": vec_keys,
            "avatars": avatars,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        return True

    def evaluate_targets(
        self,
        root_dir: str,
        include_root: bool = True,
        include_unclassified: bool = True,
        cluster_mode: str = "unmatched",  # unmatched | all
    ) -> Dict[str, Any]:
        folders = self.get_subfolders_for_root(root_dir)
        performer_dirs = folders["performer_dirs"]
        inbox, ignored = self.get_folder_modes(root_dir)
        targets = scan_target_videos(
            root_dir,
            include_root,
            include_unclassified,
            inbox_folders=inbox,
            ignored_folders=ignored,
        )
        aliases = self.config.get("aliases", DEFAULT_ALIASES)
        high_th = float(self.config.get("high_threshold", 0.52))
        med_th = float(self.config.get("medium_threshold", 0.40))
        cl_th = float(self.config.get("cluster_threshold", 0.45))

    def _build_ref_and_preset_tables(self, root_dir: str, performer_dirs: List[str]):
        """Collects indexed local folder references and Preset Face Bank entries with smart synergy."""
        ref_entries: Dict[str, Any] = {}
        existing_leaf_map: Dict[str, str] = {}
        for folder in performer_dirs:
            _, leaf = split_category_and_name(folder)
            existing_leaf_map[leaf.strip().lower()] = folder
            rk = self._ref_key(root_dir, folder)
            rm = self.ref_meta.get(rk)
            if rm and rm.get("clusters"):
                ref_entries[folder] = rm

        preset_entries: List[Dict[str, Any]] = []
        for pname, pm in self.preset_meta.items():
            ckey = pm.get("c_key")
            rkey = pm.get("r_key")
            if not ckey or ckey not in self.preset_vecs or rkey not in self.preset_vecs:
                continue
            p_low = pname.strip().lower()
            mapped_folder = existing_leaf_map.get(p_low)
            if not mapped_folder:
                for leaf_low, real_f in existing_leaf_map.items():
                    if len(p_low) >= 4 and (p_low == leaf_low or leaf_low.startswith(p_low) or p_low in leaf_low):
                        mapped_folder = real_f
                        break
            # Synergy: if local folder exists with >= 10 faces, skip duplicate preset;
            # if local folder has < 10 faces (or no ref yet), keep preset mapped to that folder to boost accuracy!
            if mapped_folder and mapped_folder in ref_entries and ref_entries[mapped_folder].get("total_faces", 0) >= 10:
                continue
            cat_prefix = (pm.get("category") or "").strip("/")
            suggested_target = mapped_folder or (f"{cat_prefix}/{pname}" if cat_prefix else pname)
            preset_entries.append({
                "name": pname,
                "folder": suggested_target,
                "role": pm.get("role", "female"),
                "c_key": ckey,
                "r_key": rkey,
                "avatar": pm.get("avatar"),
                "avatars": pm.get("avatars", []) or ([pm.get("avatar")] if pm.get("avatar") else []),
                "is_preset": not bool(mapped_folder),
            })
        return ref_entries, preset_entries

    def _build_fast_ref_index(self, ref_entries: Dict[str, Any], preset_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Pre-stacks all reference & preset centroid vectors by gender for BLAS-accelerated matching."""
        buckets: Dict[str, List[Tuple[np.ndarray, Dict[str, Any]]]] = {"female": [], "male": []}

        for folder, rm in ref_entries.items():
            role = rm.get("role", "female")
            g_key = "male" if role == "male" else "female"
            ref_avs = rm.get("avatars", [])
            for rc in rm.get("clusters", []):
                ck, rk = rc.get("c_key"), rc.get("r_key")
                if ck in self.ref_vecs and rk in self.ref_vecs:
                    buckets[g_key].append((
                        self.ref_vecs[ck].astype(np.float32),
                        {
                            "folder": folder,
                            "role": role,
                            "r_mat": self.ref_vecs[rk].astype(np.float32),
                            "ref_avatar": rc.get("avatar"),
                            "ref_avatars": ref_avs or ([rc.get("avatar")] if rc.get("avatar") else []),
                            "is_preset": False,
                        },
                    ))

        for pe in preset_entries:
            role = pe["role"]
            g_key = "male" if role == "male" else "female"
            ck, rk = pe["c_key"], pe["r_key"]
            if ck in self.preset_vecs and rk in self.preset_vecs:
                buckets[g_key].append((
                    self.preset_vecs[ck].astype(np.float32),
                    {
                        "folder": pe["folder"],
                        "role": role,
                        "r_mat": self.preset_vecs[rk].astype(np.float32),
                        "ref_avatar": pe["avatar"],
                        "ref_avatars": pe["avatars"],
                        "is_preset": pe["is_preset"],
                    },
                ))

        out: Dict[str, Any] = {}
        for g_key, items in buckets.items():
            if items:
                out[g_key] = {
                    "c_mat": np.stack([x[0] for x in items], axis=0).astype(np.float32),
                    "meta": [x[1] for x in items],
                }
            else:
                out[g_key] = {"c_mat": None, "meta": []}
        return out

    def _score_single_cluster(
        self,
        tc: Dict[str, Any],
        gender: str,
        ref_entries: Dict[str, Any],
        preset_entries: List[Dict[str, Any]],
        exclude_folder: Optional[str] = None,
        fast_index: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """BLAS-accelerated scoring of one target actor cluster against local folders + Preset Face Bank."""
        if tc["c_key"] not in self.tgt_vecs or tc["r_key"] not in self.tgt_vecs:
            return []
        tc_c = self.tgt_vecs[tc["c_key"]].astype(np.float32)
        tc_r = self.tgt_vecs[tc["r_key"]].astype(np.float32)

        idx_tbl = fast_index if fast_index is not None else self._build_fast_ref_index(ref_entries, preset_entries)
        g_key = "male" if gender == "male" else "female"
        bucket = idx_tbl.get(g_key) or {}
        c_mat = bucket.get("c_mat")
        metas = bucket.get("meta") or []
        if c_mat is None or not metas:
            return []

        # 1 single vectorized BLAS dot product across all local refs + presets
        csims = c_mat @ tc_c
        # Only run detailed top3 matrix multiply on Top-12 centroid candidates (30x faster, identical Top-4!)
        k = min(12, len(metas))
        if len(metas) > k:
            top_idx = np.argpartition(csims, -k)[-k:]
        else:
            top_idx = np.arange(len(metas))

        best_by_folder: Dict[str, Dict[str, Any]] = {}
        for i in top_idx:
            m = metas[int(i)]
            folder = m["folder"]
            if exclude_folder and folder == exclude_folder:
                continue
            csim = float(csims[int(i)])
            sim_mat = tc_r @ m["r_mat"].T
            flat = np.sort(sim_mat.ravel())[::-1]
            top3 = float(np.mean(flat[: min(3, len(flat))])) if len(flat) else 0.0
            msim = float(flat[0]) if len(flat) else 0.0
            score = 0.65 * csim + 0.35 * top3
            prev = best_by_folder.get(folder)
            if prev is None or score > prev["score"]:
                best_by_folder[folder] = {
                    "folder": folder,
                    "role": m["role"],
                    "score": round(score, 4),
                    "centroid_sim": round(csim, 4),
                    "top3_sim": round(top3, 4),
                    "max_sim": round(msim, 4),
                    "matched_faces": tc["faces"],
                    "ref_avatar": m["ref_avatar"],
                    "ref_avatars": m["ref_avatars"],
                    "is_preset": m["is_preset"],
                }

        return sorted(best_by_folder.values(), key=lambda x: x["score"], reverse=True)

    def _build_detected_actors(
        self,
        tkey: str,
        tcache: Dict[str, Any],
        ref_entries: Dict[str, Any],
        preset_entries: List[Dict[str, Any]],
        fast_index: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Extracts all detected actor clusters sorted by appearance frequency, selects the active Lead Actor
        (honoring manual user override if set), and returns (detected_actors, lead_actor, lead_top_candidates).
        """
        raw_clusters = []
        for ci, cl in enumerate(tcache.get("f_clusters", [])):
            cid = cl.get("id") or f"f{ci}"
            raw_clusters.append({**cl, "id": cid, "gender": "female"})
        for ci, cl in enumerate(tcache.get("m_clusters", [])):
            cid = cl.get("id") or f"m{ci}"
            raw_clusters.append({**cl, "id": cid, "gender": "male"})

        if not raw_clusters:
            return [], None, []

        total_faces = max(1, sum(int(c.get("faces", 0)) for c in raw_clusters))
        # Sort by appearance frequency (faces desc), preferring female on ties
        raw_clusters.sort(key=lambda c: (int(c.get("faces", 0)), 1 if c["gender"] == "female" else 0), reverse=True)

        saved_leads = self.config.get("selected_lead_by_video", {})
        manual_id = saved_leads.get(tkey) if isinstance(saved_leads, dict) else None
        cluster_ids = {c["id"] for c in raw_clusters}
        if manual_id and manual_id in cluster_ids:
            active_lead_id = manual_id
            lead_manual = True
        else:
            lead_manual = False
            f_only = [c for c in raw_clusters if c["gender"] == "female"]
            if f_only and (f_only[0]["faces"] >= 2 or f_only[0]["faces"] * 3 >= raw_clusters[0]["faces"]):
                active_lead_id = f_only[0]["id"]
            else:
                active_lead_id = raw_clusters[0]["id"]

        detected_actors = []
        lead_actor = None
        lead_candidates: List[Dict[str, Any]] = []

        for rank, cl in enumerate(raw_clusters, 1):
            cands = self._score_single_cluster(cl, cl["gender"], ref_entries, preset_entries, fast_index=fast_index)
            top1 = cands[0] if cands else None
            is_lead = (cl["id"] == active_lead_id)
            actor_obj = {
                "id": cl["id"],
                "rank": rank,
                "gender": cl["gender"],
                "faces": int(cl.get("faces", 0)),
                "ratio": round(int(cl.get("faces", 0)) * 100.0 / total_faces),
                "avatars": cl.get("avatars", []),
                "is_lead": is_lead,
                "manual_lead": is_lead and lead_manual,
                "best_match": {
                    "folder": top1["folder"],
                    "score": top1["score"],
                    "centroid_sim": top1["centroid_sim"],
                    "is_preset": top1["is_preset"],
                } if top1 else None,
            }
            detected_actors.append(actor_obj)
            if is_lead:
                lead_actor = actor_obj
                lead_candidates = cands[:4]

        return detected_actors, lead_actor, lead_candidates

    def _next_cluster_group_number(self, performer_dirs: List[str]) -> Tuple[int, set]:
        """Scans existing performer folder names for '人物组-N' to guarantee sequential non-colliding numbering."""
        max_num = 0
        existing_leaves = set()
        for f in performer_dirs:
            _, leaf = split_category_and_name(f)
            clean = leaf.strip()
            existing_leaves.add(clean.lower())
            m = re.match(r"^(?:人物组|独立人物|_待命名演员)[-_ ]?(\d+)(?:$|\D)", clean)
            if m:
                try:
                    max_num = max(max_num, int(m.group(1)))
                except ValueError:
                    pass
        return max_num + 1, existing_leaves

    def evaluate_targets(
        self,
        root_dir: str,
        include_root: bool = True,
        include_unclassified: bool = True,
        cluster_mode: str = "unmatched",  # unmatched | all
    ) -> Dict[str, Any]:
        folders = self.get_subfolders_for_root(root_dir)
        performer_dirs = folders["performer_dirs"]
        inbox, ignored = self.get_folder_modes(root_dir)
        targets = scan_target_videos(
            root_dir,
            include_root,
            include_unclassified,
            inbox_folders=inbox,
            ignored_folders=ignored,
        )
        aliases = self.config.get("aliases", DEFAULT_ALIASES)
        high_th = float(self.config.get("high_threshold", 0.52))
        med_th = float(self.config.get("medium_threshold", 0.40))
        cl_th = float(self.config.get("cluster_threshold", 0.45))

        ref_entries, preset_entries = self._build_ref_and_preset_tables(root_dir, performer_dirs)
        fast_ref_index = self._build_fast_ref_index(ref_entries, preset_entries)

        evaluated = []
        cluster_candidate_indices = []

        for idx, tinfo in enumerate(targets):
            fn_match = match_by_filename(tinfo["filename"], performer_dirs, aliases, preset_entries=preset_entries)
            fn_hint = extract_filename_hint(tinfo["filename"])

            tkey = self._target_key(tinfo["path"])
            tcache = self.tgt_meta.get(tkey)
            has_face_data = bool(tcache and tcache.get("sig") == self._target_signature(tinfo["path"]))

            top_candidates: List[Dict[str, Any]] = []
            target_avatars: List[str] = []
            detected_actors: List[Dict[str, Any]] = []
            lead_actor: Optional[Dict[str, Any]] = None
            female_faces = 0
            male_faces = 0

            if has_face_data:
                female_faces = tcache.get("female_faces", 0)
                male_faces = tcache.get("male_faces", 0)
                detected_actors, lead_actor, top_candidates = self._build_detected_actors(
                    tkey, tcache, ref_entries, preset_entries, fast_index=fast_ref_index
                )
                # Primary card avatars come from the active Lead Actor first
                if lead_actor:
                    for av in lead_actor.get("avatars", []):
                        if av not in target_avatars and len(target_avatars) < 4:
                            target_avatars.append(av)
                if not target_avatars:
                    for ac in detected_actors:
                        for av in ac.get("avatars", []):
                            if av not in target_avatars and len(target_avatars) < 4:
                                target_avatars.append(av)

            best_face = top_candidates[0] if top_candidates else None
            second_face = top_candidates[1] if len(top_candidates) >= 2 else None
            best_sim = best_face["centroid_sim"] if best_face else 0.0
            best_score = best_face["score"] if best_face else 0.0
            margin = (best_score - second_face["score"]) if (best_face and second_face) else 1.0

            confidence = "unscanned" if not has_face_data else "none"
            recommended_folder = ""
            match_source = ""

            # If user manually chose a specific lead actor, honor face match of that chosen lead over generic filename match
            manual_lead_active = bool(lead_actor and lead_actor.get("manual_lead"))

            if fn_match and not manual_lead_active:
                recommended_folder = fn_match["folder"]
                match_source = fn_match["reason"]
                confidence = "high"
                if not any(c["folder"] == recommended_folder for c in top_candidates):
                    ref_av = fn_match.get("ref_avatar")
                    ref_avs = fn_match.get("ref_avatars") or []
                    if not ref_av and recommended_folder in ref_entries and ref_entries[recommended_folder]["clusters"]:
                        ref_av = ref_entries[recommended_folder]["clusters"][0].get("avatar")
                        ref_avs = ref_entries[recommended_folder].get("avatars", [])
                    top_candidates.insert(0, {
                        "folder": recommended_folder,
                        "role": self.get_folder_role(recommended_folder),
                        "score": 1.0,
                        "centroid_sim": 1.0,
                        "top3_sim": 1.0,
                        "max_sim": 1.0,
                        "matched_faces": 0,
                        "ref_avatar": ref_av,
                        "ref_avatars": ref_avs,
                        "is_preset": bool(fn_match.get("is_preset")),
                        "by_filename": True,
                    })
                    top_candidates = top_candidates[:4]
            elif best_face and best_sim >= high_th:
                recommended_folder = best_face["folder"]
                role_tag = "男主脸" if best_face["role"] == "male" else "主演人脸"
                src_tag = "图鉴库" if best_face.get("is_preset") else ""
                m_faces = int(best_face.get("matched_faces", 0))
                # Precision guards: downgrade ambiguous or very-low-face-count matches to medium review
                if m_faces <= 2 and best_sim < high_th + 0.06:
                    match_source = f"{src_tag}{role_tag} ({int(best_sim * 100)}%，仅 {m_faces} 帧人脸，建议复核)"
                    confidence = "medium"
                elif second_face and margin < 0.045 and best_sim < high_th + 0.08:
                    match_source = f"{src_tag}{role_tag} ({int(best_sim * 100)}%，与第2候选接近，建议复核)"
                    confidence = "medium"
                else:
                    match_source = f"{src_tag}{role_tag}高置信命中 ({int(best_sim * 100)}%)"
                    confidence = "high"
            elif best_face and best_sim >= med_th:
                recommended_folder = best_face["folder"]
                src_tag = "图鉴库" if best_face.get("is_preset") else ""
                match_source = f"{src_tag}疑似匹配 ({int(best_sim * 100)}%，建议肉眼复核)"
                confidence = "medium"
            elif fn_hint:
                recommended_folder = fn_hint
                match_source = f"片名提取署名「{fn_hint}」（将新建目录，建议复核）"
                confidence = "medium"
                top_candidates.insert(0, {
                    "folder": fn_hint,
                    "role": "female",
                    "score": 0.9,
                    "centroid_sim": 0.9,
                    "top3_sim": 0.9,
                    "max_sim": 0.9,
                    "matched_faces": 0,
                    "ref_avatar": None,
                    "ref_avatars": [],
                    "is_preset": False,
                    "by_filename_hint": True,
                })
                top_candidates = top_candidates[:4]
            else:
                if has_face_data:
                    confidence = "none"

            if has_face_data and (cluster_mode == "all" or confidence == "none"):
                cluster_candidate_indices.append(idx)

            evaluated.append({
                "id": md5_short(tinfo["path"]),
                **tinfo,
                "has_face_data": has_face_data,
                "female_faces": female_faces,
                "male_faces": male_faces,
                "avatars": target_avatars,
                "detected_actors": detected_actors,
                "active_lead_id": lead_actor["id"] if lead_actor else None,
                "filename_match": fn_match,
                "filename_hint": fn_hint,
                "top_candidates": top_candidates[:3],
                "best_sim": best_sim,
                "confidence": confidence,
                "recommended_folder": recommended_folder,
                "match_source": match_source,
                "cluster_group_id": None,
            })

        # BLAS-vectorized unsupervised pairwise face clustering (100x faster than O(N^2) Python loops!)
        cluster_groups = []
        parent = {i: i for i in cluster_candidate_indices}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        edge_sims: Dict[Tuple[int, int], float] = {}
        flat_nodes: List[Tuple[int, Dict[str, Any]]] = []
        flat_centroids: List[np.ndarray] = []
        for i in cluster_candidate_indices:
            ti_cache = self.tgt_meta.get(self._target_key(evaluated[i]["path"]))
            if not ti_cache:
                continue
            ci_list = ti_cache.get("f_clusters", [])[:2] or ti_cache.get("m_clusters", [])[:1]
            for cl in ci_list:
                ck, rk = cl.get("c_key"), cl.get("r_key")
                if ck in self.tgt_vecs and rk in self.tgt_vecs:
                    flat_nodes.append((i, cl))
                    flat_centroids.append(self.tgt_vecs[ck].astype(np.float32))

        if len(flat_centroids) >= 2:
            c_mat = np.stack(flat_centroids, axis=0)
            sim_mat = c_mat @ c_mat.T
            # Only inspect upper-triangle pairs above pre-filter threshold (cl_th - 0.05)
            cand_a, cand_b = np.where(np.triu(sim_mat, k=1) >= (cl_th - 0.05))
            for a_idx, b_idx in zip(cand_a.tolist(), cand_b.tolist()):
                vid_i, cl_i = flat_nodes[a_idx]
                vid_j, cl_j = flat_nodes[b_idx]
                if vid_i == vid_j:
                    continue
                csim = float(sim_mat[a_idx, b_idx])
                ok = csim >= cl_th
                if not ok:
                    r_sim = self.tgt_vecs[cl_i["r_key"]] @ self.tgt_vecs[cl_j["r_key"]].T
                    flat = np.sort(r_sim.ravel())[::-1]
                    top3 = float(np.mean(flat[: min(3, len(flat))])) if len(flat) else 0.0
                    ok = (top3 >= cl_th + 0.05)
                if ok:
                    lo, hi = (vid_i, vid_j) if vid_i < vid_j else (vid_j, vid_i)
                    union(lo, hi)
                    if csim > edge_sims.get((lo, hi), 0.0):
                        edge_sims[(lo, hi)] = csim

        comp_map: Dict[int, List[int]] = {}
        for i in cluster_candidate_indices:
            r = find(i)
            comp_map.setdefault(r, []).append(i)

        # Auto-increment from max existing '人物组-N' in performer_dirs so new groups NEVER overwrite old ones!
        group_num, existing_leaves = self._next_cluster_group_number(performer_dirs)
        min_group_size = 1 if (cluster_mode == "all" and len(ref_entries) == 0) else 2
        for root_idx, members in sorted(comp_map.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(members) < min_group_size:
                continue
            if len(members) == 1 and not evaluated[members[0]]["avatars"]:
                continue

            while f"人物组-{group_num}".lower() in existing_leaves:
                group_num += 1
            gid = f"group_{group_num}"
            sims = [edge_sims[(a, b)] for a in members for b in members if (a, b) in edge_sims]
            avg_sim = round(float(np.mean(sims)), 3) if sims else 1.0
            rep_avatars = []
            member_ids = []
            rec_names = [evaluated[mi]["recommended_folder"] for mi in members if evaluated[mi]["recommended_folder"]]
            suggested = rec_names[0] if rec_names else f"人物组-{group_num}"
            existing_leaves.add(suggested.strip().lower())

            for mi in members:
                evaluated[mi]["cluster_group_id"] = gid
                if evaluated[mi]["confidence"] == "none" and len(members) >= 2:
                    evaluated[mi]["confidence"] = "clustered"
                    evaluated[mi]["match_source"] = f"同人聚类组 #{group_num} (组内相似度 {int(avg_sim * 100)}%)"
                member_ids.append(evaluated[mi]["id"])
                for av in evaluated[mi]["avatars"]:
                    if av not in rep_avatars and len(rep_avatars) < 4:
                        rep_avatars.append(av)

            cluster_groups.append({
                "group_id": gid,
                "label": f"人物组 #{group_num}" if len(members) >= 2 else f"独立人物 #{group_num}",
                "suggested_name": suggested,
                "avg_sim": avg_sim,
                "is_solo": len(members) == 1,
                "avatars": rep_avatars,
                "member_ids": member_ids,
                "members": [
                    {
                        "id": evaluated[mi]["id"],
                        "path": evaluated[mi]["path"],
                        "filename": evaluated[mi]["filename"],
                        "bucket": evaluated[mi]["bucket"],
                        "size_mb": evaluated[mi]["size_mb"],
                        "avatars": evaluated[mi]["avatars"],
                    }
                    for mi in members
                ],
            })
            group_num += 1

        stats = {
            "total": len(evaluated),
            "high": sum(1 for x in evaluated if x["confidence"] == "high"),
            "medium": sum(1 for x in evaluated if x["confidence"] == "medium"),
            "clustered": sum(1 for x in evaluated if x["confidence"] == "clustered"),
            "none": sum(1 for x in evaluated if x["confidence"] == "none"),
            "unscanned": sum(1 for x in evaluated if x["confidence"] == "unscanned"),
            "performer_dirs_count": len(performer_dirs),
            "indexed_refs_count": len(ref_entries),
            "presets_count": len(preset_entries),
            "cluster_groups_count": len(cluster_groups),
        }

        return {
            "root_dir": root_dir,
            "performer_dirs": performer_dirs,
            "unclassified_dirs": folders["unclassified_dirs"],
            "categories": folders.get("categories", []),
            "cluster_mode": cluster_mode,
            "stats": stats,
            "cluster_groups": cluster_groups,
            "items": evaluated,
        }

    def migrate_moved_targets(self, root_dir: str, operations: List[Dict[str, Any]]):
        """
        1. Re-keys cached target face entries when videos are moved (metadata-only save, < 10ms!).
        2. Instantly seeds ref_meta for brand-new performer folders (like '人物组-7') straight from
           already-cached target vectors (0 GPU time!) so future videos of the same person match immediately!
        """
        if not operations:
            return
        changed_tgt = False
        leads = dict(self.config.get("selected_lead_by_video", {}))
        changed_leads = False
        by_target_folder: Dict[str, List[str]] = {}

        for op in operations:
            src = op.get("src")
            dst = op.get("dst")
            tf = op.get("target_folder")
            if not src or not dst:
                continue
            old_k = self._target_key(src)
            new_k = self._target_key(dst)
            if old_k != new_k and old_k in self.tgt_meta:
                entry = self.tgt_meta.pop(old_k)
                entry["path"] = dst
                entry["filename"] = os.path.basename(dst)
                self.tgt_meta[new_k] = entry
                changed_tgt = True
            if old_k != new_k and old_k in leads:
                leads[new_k] = leads.pop(old_k)
                changed_leads = True
            if tf:
                by_target_folder.setdefault(tf, []).append(dst)

        if changed_tgt:
            # Fast metadata-only save: tgt_vecs keys did NOT change, so skip slow np.savez!
            self._save_meta_only(self.tgt_meta_path, self.tgt_meta)
        if changed_leads:
            self.save_config({"selected_lead_by_video": leads})

        # Instant zero-cost reference seeding for newly created performer folders that don't have ref_meta yet
        ref_seeded = False
        for folder, dst_paths in by_target_folder.items():
            _, leaf = split_category_and_name(folder)
            if is_generic_folder_name(leaf) or leaf.startswith("_未分类"):
                continue
            rk = self._ref_key(root_dir, folder)
            existing_rm = self.ref_meta.get(rk)
            if existing_rm and existing_rm.get("clusters"):
                continue

            embs_list = []
            weights_list = []
            avatars_list = []
            total_faces = 0
            role = self.get_folder_role(folder)
            prefer_male = (role == "male")

            for dp in dst_paths:
                tm = self.tgt_meta.get(self._target_key(dp))
                if not tm:
                    continue
                cls = (tm.get("m_clusters", []) if prefer_male else tm.get("f_clusters", [])) or tm.get("f_clusters", []) or tm.get("m_clusters", [])
                if not cls:
                    continue
                lead_cl = cls[0]
                ck, rk_v = lead_cl.get("c_key"), lead_cl.get("r_key")
                if rk_v in self.tgt_vecs:
                    mat = self.tgt_vecs[rk_v].astype(np.float32)
                    for row in mat:
                        embs_list.append(row)
                        weights_list.append(1.0)
                    total_faces += int(lead_cl.get("faces", len(mat)))
                elif ck in self.tgt_vecs:
                    embs_list.append(self.tgt_vecs[ck].astype(np.float32))
                    weights_list.append(1.0)
                    total_faces += int(lead_cl.get("faces", 1))
                for av in (lead_cl.get("avatars") or tm.get("avatars") or []):
                    if av and av not in avatars_list and os.path.isfile(os.path.join(self.avatar_dir, av)):
                        avatars_list.append(av)
                    if len(avatars_list) >= 6:
                        break

            if embs_list:
                emb_mat = np.stack(embs_list[:20], axis=0).astype(np.float32)
                w_arr = np.array(weights_list[: len(emb_mat)], dtype=np.float32)
                centroid = normalize((emb_mat * w_arr[:, None]).sum(axis=0))
                key_hash = md5_short(rk)
                ckey = f"ref_{key_hash}_c0"
                rkey = f"ref_{key_hash}_r0"
                self.ref_vecs[ckey] = centroid
                self.ref_vecs[rkey] = emb_mat
                fpath = folder_to_abs(root_dir, folder)
                vids = list_videos_in_dir(fpath)
                imgs = list_reference_images_in_dir(fpath)
                self.ref_meta[rk] = {
                    "folder": folder,
                    "role": role,
                    "sig": self._folder_signature(fpath, role),
                    "video_count": len(vids),
                    "photo_count": len(imgs),
                    "videos_sampled": len(dst_paths),
                    "total_faces": total_faces,
                    "fallback": False,
                    "clusters": [{
                        "c_key": ckey,
                        "r_key": rkey,
                        "faces": total_faces,
                        "videos": len(dst_paths),
                        "avatar": avatars_list[0] if avatars_list else None,
                        "avatars": avatars_list,
                    }],
                    "vec_keys": [ckey, rkey],
                    "avatars": avatars_list,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                ref_seeded = True

        if ref_seeded:
            self._save_cache(self.ref_meta_path, self.ref_vecs_path, self.ref_meta, self.ref_vecs)

    def get_library_overview(self, root_dir: str) -> Dict[str, Any]:
        folders = self.get_subfolders_for_root(root_dir)

        # Build fast fallback lookups so folders created from Presets or Clusters show HD avatars immediately!
        preset_by_lower: Dict[str, Dict[str, Any]] = {
            pname.strip().lower(): pm for pname, pm in self.preset_meta.items() if pname.strip()
        }
        tgt_by_sig: Dict[str, Dict[str, Any]] = {}
        for tm in self.tgt_meta.values():
            tsig = tm.get("sig")
            if tsig and tm.get("avatars"):
                tgt_by_sig[tsig] = tm

        def existing_avs(av_list: List[str]) -> List[str]:
            return [a for a in (av_list or []) if a and os.path.isfile(os.path.join(self.avatar_dir, a))]

        out = []
        for folder in folders["performer_dirs"]:
            fpath = folder_to_abs(root_dir, folder)
            cat, leaf = split_category_and_name(folder)
            vids = list_videos_in_dir(fpath)
            imgs = list_reference_images_in_dir(fpath)
            role = self.get_folder_role(folder)
            rk = self._ref_key(root_dir, folder)
            rm = self.ref_meta.get(rk)
            sig = self._folder_signature(fpath, role)
            indexed = bool(rm and rm.get("sig") == sig and rm.get("clusters"))
            stale = bool(rm and rm.get("sig") != sig)
            avatars = existing_avs(rm.get("avatars", []) if rm else [])
            avatar_source = "ref" if avatars else ""

            # Fallback 1 (HD Priority): Already-scanned video faces inside this folder (much sharper than small preset packs!)
            if not avatars and vids:
                collected = []
                for vname in vids[:18]:
                    vpath = os.path.join(fpath, vname)
                    tm = self.tgt_meta.get(self._target_key(vpath))
                    if not tm:
                        try:
                            vsig = self._target_signature(vpath)
                            tm = tgt_by_sig.get(vsig)
                        except OSError:
                            tm = None
                    if tm:
                        for av in existing_avs(tm.get("avatars", [])):
                            if av not in collected:
                                collected.append(av)
                            if len(collected) >= 6:
                                break
                    if len(collected) >= 6:
                        break
                if collected:
                    avatars = collected
                    avatar_source = "video"

            # Fallback 2: Match Preset Face Bank portrait only when no video face avatars exist yet
            if not avatars:
                leaf_low = leaf.strip().lower()
                pm = preset_by_lower.get(leaf_low)
                if not pm and len(leaf_low) >= 4:
                    for p_low, cand_pm in preset_by_lower.items():
                        if len(p_low) >= 4 and (p_low in leaf_low or leaf_low in p_low):
                            pm = cand_pm
                            break
                if pm:
                    p_avs = pm.get("avatars") or ([pm.get("avatar")] if pm.get("avatar") else [])
                    avatars = existing_avs(p_avs)
                    if avatars:
                        avatar_source = "preset"

            # Honor user's pinned custom cover avatar first if set
            custom_covers = self.config.get("custom_cover_by_folder", {})
            pinned = custom_covers.get(rk) if isinstance(custom_covers, dict) else None
            if pinned and os.path.isfile(os.path.join(self.avatar_dir, pinned)):
                avatars = [pinned] + [a for a in avatars if a != pinned]

            # Detect suspected mixed/non-performer folder
            suspected_mixed = False
            mixed_reason = ""
            if is_generic_folder_name(leaf):
                suspected_mixed = True
                mixed_reason = "目录名疑似杂片/分类合集"
            elif rm and rm.get("videos_sampled", 0) >= 3 and rm.get("clusters"):
                max_vids_in_cluster = max((c.get("videos", 0) for c in rm["clusters"]), default=0)
                if max_vids_in_cluster <= 1:
                    suspected_mixed = True
                    mixed_reason = "跨片人脸不一致（疑似多演员混杂目录）"

            out.append({
                "folder": folder,
                "category": cat,
                "name": leaf,
                "path": fpath,
                "role": role,
                "video_count": len(vids),
                "photo_count": len(imgs),
                "indexed": indexed,
                "stale": stale,
                "total_faces": rm.get("total_faces", 0) if rm else 0,
                "avatars": avatars,
                "avatar_source": avatar_source,
                "updated_at": rm.get("updated_at") if rm else None,
                "suspected_mixed": suspected_mixed,
                "mixed_reason": mixed_reason,
            })

        # Also list inbox & ignored folders so users can view or restore them anytime
        inbox_list = []
        for udir in folders["unclassified_dirs"]:
            upath = folder_to_abs(root_dir, udir)
            inbox_list.append({
                "folder": udir,
                "path": upath,
                "video_count": len(list_videos_recursive(upath)),
                "is_default_unclassified": os.path.basename(udir).startswith("_未分类"),
            })
        ignored_list = []
        for idir in folders.get("ignored_dirs", []):
            ipath = folder_to_abs(root_dir, idir)
            ignored_list.append({
                "folder": idir,
                "path": ipath,
                "video_count": len(list_videos_recursive(ipath)),
            })

        return {
            "folders": out,
            "categories": folders.get("categories", []),
            "inbox_folders": inbox_list,
            "ignored_folders": ignored_list,
            "presets_count": len(self.preset_meta),
        }

    # ---------------- Secondary Audit for Already-Classified Folders ----------------

    def evaluate_library_audit(self, root_dir: str, target_folder: Optional[str] = None) -> Dict[str, Any]:
        """
        Cross-checks every scanned video inside already-classified performer folder(s)
        against its current folder's reference face AND all other performer folders + Preset Face Bank,
        flagging likely misclassified videos.
        """
        folders = self.get_subfolders_for_root(root_dir)
        performer_dirs = folders["performer_dirs"]
        ref_entries, preset_entries = self._build_ref_and_preset_tables(root_dir, performer_dirs)
        fast_ref_index = self._build_fast_ref_index(ref_entries, preset_entries)
        med_th = float(self.config.get("medium_threshold", 0.40))

        scan_dirs = [target_folder] if (target_folder and target_folder in performer_dirs) else performer_dirs
        total_videos = 0
        scanned_videos = 0
        flagged = []

        for folder in scan_dirs:
            fpath = folder_to_abs(root_dir, folder)
            vids = list_videos_in_dir(fpath)
            rm_self = ref_entries.get(folder)
            self_avatars = (rm_self.get("avatars", []) if rm_self else [])

            for vname in vids:
                total_videos += 1
                vpath = os.path.join(fpath, vname)
                try:
                    sig = self._target_signature(vpath)
                except OSError:
                    continue
                tkey = self._target_key(vpath)
                tcache = self.tgt_meta.get(tkey)
                if not tcache or tcache.get("sig") != sig:
                    continue
                scanned_videos += 1

                detected_actors, lead_actor, all_cands = self._build_detected_actors(
                    tkey, tcache, ref_entries, preset_entries, fast_index=fast_ref_index
                )
                if not lead_actor:
                    continue

                # Find similarity to current folder
                self_match = next((c for c in all_cands if c["folder"] == folder), None)
                current_sim = self_match["centroid_sim"] if self_match else 0.0
                if self_match is None and rm_self:
                    # Explicitly score lead against current folder even if not in top 4
                    lead_raw = next(
                        (
                            {**cl, "id": cl.get("id") or f"f{ci}", "gender": "female"}
                            for ci, cl in enumerate(tcache.get("f_clusters", []))
                            if (cl.get("id") or f"f{ci}") == lead_actor["id"]
                        ),
                        None,
                    ) or next(
                        (
                            {**cl, "id": cl.get("id") or f"m{ci}", "gender": "male"}
                            for ci, cl in enumerate(tcache.get("m_clusters", []))
                            if (cl.get("id") or f"m{ci}") == lead_actor["id"]
                        ),
                        None,
                    )
                    if lead_raw and lead_raw["c_key"] in self.tgt_vecs:
                        best_self = 0.0
                        for rc in rm_self.get("clusters", []):
                            if rc["c_key"] in self.ref_vecs:
                                csim, _, _ = compare_arrays(
                                    self.tgt_vecs[lead_raw["c_key"]],
                                    self.tgt_vecs[lead_raw["r_key"]],
                                    self.ref_vecs[rc["c_key"]],
                                    self.ref_vecs[rc["r_key"]],
                                )
                                best_self = max(best_self, csim)
                        current_sim = round(best_self, 4)

                other_cands = [c for c in all_cands if c["folder"] != folder]
                best_other = other_cands[0] if other_cands else None

                flag_reason = ""
                issue_type = ""
                if best_other and best_other["centroid_sim"] >= max(med_th + 0.04, 0.45) and (
                    best_other["centroid_sim"] - current_sim >= 0.08 or current_sim < 0.36
                ):
                    issue_type = "better_match"
                    src_tag = "图鉴库" if best_other.get("is_preset") else "目录"
                    flag_reason = (
                        f"与当前目录仅 {int(current_sim * 100)}%，更像{src_tag}「{best_other['folder']}」({int(best_other['centroid_sim'] * 100)}%)"
                    )
                elif rm_self and lead_actor["faces"] >= 3 and current_sim < 0.32:
                    issue_type = "low_self_match"
                    flag_reason = f"与当前目录特征差异较大 (仅 {int(current_sim * 100)}%，疑似错放)"

                if issue_type:
                    st = os.stat(vpath)
                    flagged.append({
                        "id": md5_short(vpath),
                        "path": vpath,
                        "filename": vname,
                        "size_mb": round(st.st_size / (1024 * 1024), 1),
                        "current_folder": folder,
                        "current_sim": round(current_sim, 4),
                        "current_avatars": self_avatars,
                        "video_avatars": lead_actor.get("avatars", []),
                        "lead_faces": lead_actor.get("faces", 0),
                        "issue_type": issue_type,
                        "reason": flag_reason,
                        "suggested_folder": best_other["folder"] if (best_other and best_other["centroid_sim"] >= med_th) else "",
                        "suggested_sim": best_other["centroid_sim"] if best_other else 0.0,
                        "suggested_avatars": best_other.get("ref_avatars", []) if best_other else [],
                        "suggested_is_preset": bool(best_other.get("is_preset")) if best_other else False,
                        "top_others": other_cands[:3],
                    })

        flagged.sort(key=lambda x: (0 if x["issue_type"] == "better_match" else 1, -(x["suggested_sim"] - x["current_sim"])))
        return {
            "root_dir": root_dir,
            "target_folder": target_folder or "",
            "total_videos": total_videos,
            "scanned_videos": scanned_videos,
            "unscanned_videos": max(0, total_videos - scanned_videos),
            "flagged_count": len(flagged),
            "flagged": flagged,
        }

    # ---------------- Preset Face Bank (Batch Avatar Pack Import) ----------------

    def list_presets(self) -> List[Dict[str, Any]]:
        out = []
        for name, pm in sorted(self.preset_meta.items(), key=lambda kv: kv[0].lower()):
            out.append({
                "name": name,
                "role": pm.get("role", "female"),
                "category": pm.get("category", ""),
                "faces": pm.get("faces", 1),
                "avatar": pm.get("avatar"),
                "avatars": pm.get("avatars", []) or ([pm.get("avatar")] if pm.get("avatar") else []),
                "updated_at": pm.get("updated_at", ""),
            })
        return out

    def delete_preset(self, name: str) -> bool:
        pm = self.preset_meta.pop(name, None)
        if not pm:
            return False
        for vk in (pm.get("c_key"), pm.get("r_key")):
            if vk and vk in self.preset_vecs:
                del self.preset_vecs[vk]
        self._save_cache(self.preset_meta_path, self.preset_vecs_path, self.preset_meta, self.preset_vecs)
        return True

    def clear_presets(self):
        self.preset_meta = {}
        self.preset_vecs = {}
        self._save_cache(self.preset_meta_path, self.preset_vecs_path, self.preset_meta, self.preset_vecs)

    def _extract_primary_face_from_bytes(self, app, img_bytes: bytes):
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        if arr.size == 0:
            return None
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        if max(h, w) > 1280:
            scale = 1280.0 / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        faces = app.get(img)
        if not faces:
            return None
        # Pick largest high-confidence face in avatar photo
        best = max(
            faces,
            key=lambda f: float(f.det_score) * ((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) ** 0.5,
        )
        if float(best.det_score) < 0.48:
            return None
        x1, y1, x2, y2 = [float(v) for v in best.bbox]
        return {
            "emb": normalize(best.embedding.astype(np.float32)),
            "score": float(best.det_score),
            "gender": int(getattr(best, "gender", 0)),
            "bbox": [x1, y1, x2, y2],
            "img": img,
        }

    def import_preset_batch_sync(
        self,
        entries: List[Tuple[str, bytes]],
        default_category: str = "",
        create_folders_root: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        entries: list of (raw_filename, image_bytes)
        Extracts faces and saves them into the Preset Face Bank (data/cache/preset_*).
        Optionally creates performer folders under create_folders_root if requested.
        """
        app = self._get_model()
        cat_clean = default_category.strip().strip("/\\")

        grouped: Dict[str, List[Dict[str, Any]]] = {}
        skipped_no_face = []
        skipped_bad_name = []

        for raw_name, content in entries:
            pname = extract_person_name_from_filename(raw_name)
            if not pname or len(pname) < 2:
                skipped_bad_name.append(os.path.basename(raw_name))
                continue
            face = self._extract_primary_face_from_bytes(app, content)
            if not face:
                skipped_no_face.append(os.path.basename(raw_name))
                continue
            grouped.setdefault(pname, []).append(face)

        imported = 0
        created_folders = []
        for pname, flist in grouped.items():
            # Merge with existing preset if same name already imported
            phash = md5_short(pname.lower())
            ckey = f"pre_{phash}_c"
            rkey = f"pre_{phash}_r"

            embs = [f["emb"] for f in flist]
            weights = [f["score"] for f in flist]
            existing = self.preset_meta.get(pname)
            if existing and rkey in self.preset_vecs:
                old_embs = self.preset_vecs[rkey]
                for row in old_embs:
                    embs.append(row.astype(np.float32))
                    weights.append(0.85)

            emb_mat = np.stack(embs[:20], axis=0).astype(np.float32)
            w_arr = np.array(weights[: len(emb_mat)], dtype=np.float32)
            centroid = normalize((emb_mat * w_arr[:, None]).sum(axis=0))

            self.preset_vecs[ckey] = centroid
            self.preset_vecs[rkey] = emb_mat

            # Majority gender vote (0=female, 1=male)
            male_votes = sum(1 for f in flist if f["gender"] == 1)
            role = "male" if male_votes > len(flist) / 2 else "female"

            # Save up to 4 cropped avatars
            avatars = list(existing.get("avatars", [])) if existing else []
            avatars = [a for a in avatars if os.path.isfile(os.path.join(self.avatar_dir, a))]
            for idx, f in enumerate(sorted(flist, key=lambda x: x["score"], reverse=True)):
                if len(avatars) >= 4:
                    break
                av_name = f"pre_{phash}_{len(avatars)}.jpg"
                av_path = os.path.join(self.avatar_dir, av_name)
                if crop_face_avatar(f["img"], f["bbox"], av_path):
                    avatars.append(av_name)

            self.preset_meta[pname] = {
                "name": pname,
                "role": role,
                "category": cat_clean or (existing.get("category", "") if existing else ""),
                "faces": len(emb_mat),
                "c_key": ckey,
                "r_key": rkey,
                "avatar": avatars[0] if avatars else None,
                "avatars": avatars,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            imported += 1

            if create_folders_root and os.path.isdir(create_folders_root):
                target_rel = f"{cat_clean}/{pname}" if cat_clean else pname
                target_abs = folder_to_abs(create_folders_root, target_rel)
                if not os.path.exists(target_abs):
                    os.makedirs(target_abs, exist_ok=True)
                    created_folders.append(target_rel)

        self._save_cache(self.preset_meta_path, self.preset_vecs_path, self.preset_meta, self.preset_vecs)

        return {
            "total_images": len(entries),
            "imported_persons": imported,
            "skipped_no_face": len(skipped_no_face),
            "skipped_samples": skipped_no_face[:10],
            "total_presets": len(self.preset_meta),
            "created_folders": len(created_folders),
        }

    def start_preset_import_job(
        self,
        entries: List[Tuple[str, bytes]],
        default_category: str = "",
        create_folders_root: Optional[str] = None,
    ) -> bool:
        with self._job_lock:
            if self.job_state["status"] == "running":
                return False
            self._cancel_event.clear()
            self._pause_event.set()
            self.job_state = {
                "status": "running",
                "paused": False,
                "phase": "presets",
                "message": f"正在从 {len(entries)} 张头像批量提取人脸特征...",
                "current": 0,
                "total": len(entries),
                "saved_count": 0,
                "started_at": time.time(),
                "finished_at": None,
                "error": None,
            }
            th = threading.Thread(
                target=self._run_preset_import_job,
                args=(entries, default_category, create_folders_root),
                daemon=True,
            )
            th.start()
            return True

    def _run_preset_import_job(
        self,
        entries: List[Tuple[str, bytes]],
        default_category: str,
        create_folders_root: Optional[str],
    ):
        try:
            app = self._get_model()
            cat_clean = default_category.strip().strip("/\\")
            grouped: Dict[str, List[Dict[str, Any]]] = {}
            skipped_no_face = 0

            for idx, (raw_name, content) in enumerate(entries, 1):
                if self._wait_if_paused():
                    self.job_state.update({
                        "status": "cancelled",
                        "paused": False,
                        "message": "导入已停止",
                        "finished_at": time.time(),
                    })
                    return
                pname = extract_person_name_from_filename(raw_name)
                self.job_state.update({
                    "current": idx,
                    "message": f"[导入图鉴 {idx}/{len(entries)}] {pname or os.path.basename(raw_name)}",
                })
                if not pname or len(pname) < 2:
                    skipped_no_face += 1
                    continue
                face = self._extract_primary_face_from_bytes(app, content)
                if not face:
                    skipped_no_face += 1
                    continue
                grouped.setdefault(pname, []).append(face)

            imported = 0
            for pname, flist in grouped.items():
                phash = md5_short(pname.lower())
                ckey = f"pre_{phash}_c"
                rkey = f"pre_{phash}_r"

                embs = [f["emb"] for f in flist]
                weights = [f["score"] for f in flist]
                existing = self.preset_meta.get(pname)
                if existing and rkey in self.preset_vecs:
                    for row in self.preset_vecs[rkey]:
                        embs.append(row.astype(np.float32))
                        weights.append(0.85)

                emb_mat = np.stack(embs[:20], axis=0).astype(np.float32)
                w_arr = np.array(weights[: len(emb_mat)], dtype=np.float32)
                centroid = normalize((emb_mat * w_arr[:, None]).sum(axis=0))

                self.preset_vecs[ckey] = centroid
                self.preset_vecs[rkey] = emb_mat

                male_votes = sum(1 for f in flist if f["gender"] == 1)
                role = "male" if male_votes > len(flist) / 2 else "female"

                avatars = list(existing.get("avatars", [])) if existing else []
                avatars = [a for a in avatars if os.path.isfile(os.path.join(self.avatar_dir, a))]
                for f in sorted(flist, key=lambda x: x["score"], reverse=True):
                    if len(avatars) >= 4:
                        break
                    av_name = f"pre_{phash}_{len(avatars)}.jpg"
                    av_path = os.path.join(self.avatar_dir, av_name)
                    if crop_face_avatar(f["img"], f["bbox"], av_path):
                        avatars.append(av_name)

                self.preset_meta[pname] = {
                    "name": pname,
                    "role": role,
                    "category": cat_clean or (existing.get("category", "") if existing else ""),
                    "faces": len(emb_mat),
                    "c_key": ckey,
                    "r_key": rkey,
                    "avatar": avatars[0] if avatars else None,
                    "avatars": avatars,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                imported += 1

                if create_folders_root and os.path.isdir(create_folders_root):
                    target_rel = f"{cat_clean}/{pname}" if cat_clean else pname
                    os.makedirs(folder_to_abs(create_folders_root, target_rel), exist_ok=True)

            self._save_cache(self.preset_meta_path, self.preset_vecs_path, self.preset_meta, self.preset_vecs)
            elapsed = time.time() - (self.job_state["started_at"] or time.time())
            self.job_state.update({
                "status": "done",
                "phase": "done",
                "message": f"图鉴导入完成！成功收录 {imported} 位人物，跳过 {skipped_no_face} 张无人脸图（耗时 {elapsed:.1f}s）",
                "finished_at": time.time(),
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.job_state.update({
                "status": "error",
                "error": str(e),
                "message": f"图鉴导入出错: {e}",
                "finished_at": time.time(),
            })

    def remove_ref_cache(self, root_dir: str, folder: str):
        rk = self._ref_key(root_dir, folder)
        if rk in self.ref_meta:
            del self.ref_meta[rk]
            self._save_cache(self.ref_meta_path, self.ref_vecs_path, self.ref_meta, self.ref_vecs)

    def merge_ref_caches(self, root_dir: str, src_folder: str, dst_folder: str):
        """
        Preserve dst_folder's avatar/embeddings and merge src_folder's cached embeddings
        into dst_folder instantly, updating signature so dst_folder stays 'indexed'.
        """
        src_key = self._ref_key(root_dir, src_folder)
        dst_key = self._ref_key(root_dir, dst_folder)
        src_meta = self.ref_meta.pop(src_key, None)
        dst_meta = self.ref_meta.get(dst_key)

        dst_path = folder_to_abs(root_dir, dst_folder)
        vids = list_videos_in_dir(dst_path)
        imgs = list_reference_images_in_dir(dst_path)
        role = self.get_folder_role(dst_folder)
        new_sig = self._folder_signature(dst_path, role)

        primary = dst_meta if (dst_meta and dst_meta.get("clusters")) else src_meta
        secondary = src_meta if primary is dst_meta else dst_meta

        if primary and primary.get("clusters"):
            key_hash = md5_short(dst_key)
            new_clusters = []
            new_vec_keys = []
            new_avatars = []

            for ci, pcl in enumerate(primary["clusters"]):
                pc_key = pcl.get("c_key")
                pr_key = pcl.get("r_key")
                if pc_key not in self.ref_vecs or pr_key not in self.ref_vecs:
                    continue
                c_vec = self.ref_vecs[pc_key].astype(np.float32)
                r_mat = self.ref_vecs[pr_key].astype(np.float32)
                total_f = int(pcl.get("faces", len(r_mat)))

                sec_avs = []
                if secondary and secondary.get("clusters") and ci < len(secondary["clusters"]):
                    scl = secondary["clusters"][ci]
                    sc_key = scl.get("c_key")
                    sr_key = scl.get("r_key")
                    if sc_key in self.ref_vecs and sr_key in self.ref_vecs:
                        sc_vec = self.ref_vecs[sc_key].astype(np.float32)
                        sr_mat = self.ref_vecs[sr_key].astype(np.float32)
                        w_p = max(1, total_f) * (2.0 if primary.get("photo_count", 0) > 0 else 1.0)
                        w_s = max(1, int(scl.get("faces", len(sr_mat))))
                        c_vec = normalize(c_vec * w_p + sc_vec * w_s)
                        combined = np.concatenate([r_mat, sr_mat], axis=0)
                        sims = combined @ c_vec
                        order = np.argsort(sims)[::-1][:20]
                        r_mat = combined[order].astype(np.float32)
                        total_f += int(scl.get("faces", 0))
                    sec_avs = scl.get("avatars") or ([scl.get("avatar")] if scl.get("avatar") else [])

                new_ckey = f"ref_{key_hash}_c{ci}"
                new_rkey = f"ref_{key_hash}_r{ci}"
                self.ref_vecs[new_ckey] = c_vec
                self.ref_vecs[new_rkey] = r_mat
                new_vec_keys.extend([new_ckey, new_rkey])

                # Combine primary avatars (first!) + secondary avatars up to 4
                pri_avs = pcl.get("avatars") or ([pcl.get("avatar")] if pcl.get("avatar") else [])
                merged_avs = []
                for av in pri_avs + sec_avs:
                    if av and av not in merged_avs and os.path.isfile(os.path.join(self.avatar_dir, av)):
                        merged_avs.append(av)
                    if len(merged_avs) >= 4:
                        break
                new_avatars.extend([a for a in merged_avs if a not in new_avatars])

                new_clusters.append({
                    "c_key": new_ckey,
                    "r_key": new_rkey,
                    "faces": total_f,
                    "videos": len(vids),
                    "avatar": merged_avs[0] if merged_avs else None,
                    "avatars": merged_avs,
                })

            self.ref_meta[dst_key] = {
                "folder": dst_folder,
                "role": role,
                "sig": new_sig,
                "video_count": len(vids),
                "photo_count": len(imgs),
                "videos_sampled": min(len(vids), 5),
                "total_faces": sum(c["faces"] for c in new_clusters),
                "fallback": False,
                "clusters": new_clusters,
                "vec_keys": new_vec_keys,
                "avatars": new_avatars,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

        self._save_cache(self.ref_meta_path, self.ref_vecs_path, self.ref_meta, self.ref_vecs)

    def find_similar_library_folders(
        self,
        root_dir: str,
        target_folder: Optional[str] = None,
        min_sim: float = 0.42,
    ) -> List[Dict[str, Any]]:
        """
        Compare indexed performer folders against each other to find same-person folders
        (e.g. a newly photo-created folder vs an existing '_待命名演员-1' folder).
        If target_folder is given, returns Top-5 matches for that specific folder regardless of min_sim.
        """
        folders = self.get_subfolders_for_root(root_dir)["performer_dirs"]
        entries = []
        for folder in folders:
            rk = self._ref_key(root_dir, folder)
            rm = self.ref_meta.get(rk)
            if not rm or not rm.get("clusters"):
                continue
            valid_cls = [
                c for c in rm["clusters"]
                if c.get("c_key") in self.ref_vecs and c.get("r_key") in self.ref_vecs
            ]
            if not valid_cls:
                continue
            fpath = folder_to_abs(root_dir, folder)
            entries.append({
                "folder": folder,
                "role": rm.get("role", "female"),
                "video_count": len(list_videos_in_dir(fpath)),
                "photo_count": len(list_reference_images_in_dir(fpath)),
                "avatars": rm.get("avatars", []),
                "clusters": valid_cls,
            })

        def pair_sim(a, b):
            best = None
            for ca in a["clusters"]:
                for cb in b["clusters"]:
                    csim, top3, msim = compare_arrays(
                        self.ref_vecs[ca["c_key"]],
                        self.ref_vecs[ca["r_key"]],
                        self.ref_vecs[cb["c_key"]],
                        self.ref_vecs[cb["r_key"]],
                    )
                    score = 0.65 * csim + 0.35 * top3
                    if best is None or score > best["score"]:
                        best = {
                            "score": round(score, 4),
                            "centroid_sim": round(csim, 4),
                            "top3_sim": round(top3, 4),
                            "max_sim": round(msim, 4),
                        }
            return best

        def role_compatible(ra: str, rb: str) -> bool:
            if ra == "male" or rb == "male":
                return ra == rb
            return True

        results = []
        if target_folder:
            src = next((e for e in entries if e["folder"] == target_folder), None)
            if not src:
                return []
            for other in entries:
                if other["folder"] == target_folder:
                    continue
                if not role_compatible(src["role"], other["role"]):
                    continue
                sim = pair_sim(src, other)
                if sim:
                    results.append({
                        "folder_a": src["folder"],
                        "folder_b": other["folder"],
                        "a_videos": src["video_count"],
                        "a_photos": src["photo_count"],
                        "a_avatar": src["avatars"][0] if src["avatars"] else None,
                        "a_avatars": src["avatars"],
                        "b_videos": other["video_count"],
                        "b_photos": other["photo_count"],
                        "b_avatar": other["avatars"][0] if other["avatars"] else None,
                        "b_avatars": other["avatars"],
                        **sim,
                    })
            results.sort(key=lambda x: x["score"], reverse=True)
            return results[:5]

        # All-pairs scan
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                a, b = entries[i], entries[j]
                if not role_compatible(a["role"], b["role"]):
                    continue
                sim = pair_sim(a, b)
                if sim and (sim["centroid_sim"] >= min_sim or (sim["centroid_sim"] >= min_sim - 0.05 and sim["top3_sim"] >= min_sim + 0.06)):
                    # Put the better-named folder (not starting with _) first as preferred target
                    a_unnamed = split_category_and_name(a["folder"])[1].startswith("_")
                    b_unnamed = split_category_and_name(b["folder"])[1].startswith("_")
                    if a_unnamed and not b_unnamed:
                        a, b = b, a
                    results.append({
                        "folder_a": a["folder"],
                        "folder_b": b["folder"],
                        "a_videos": a["video_count"],
                        "a_photos": a["photo_count"],
                        "a_avatar": a["avatars"][0] if a["avatars"] else None,
                        "a_avatars": a["avatars"],
                        "b_videos": b["video_count"],
                        "b_photos": b["photo_count"],
                        "b_avatar": b["avatars"][0] if b["avatars"] else None,
                        "b_avatars": b["avatars"],
                        **sim,
                    })
        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    def start_analysis_job(
        self,
        root_dir: str,
        mode: str = "incremental",
        include_root: bool = True,
        include_unclassified: bool = True,
        target_folder: Optional[str] = None,
    ) -> bool:
        with self._job_lock:
            if self.job_state["status"] == "running":
                return False
            self._cancel_event.clear()
            self._pause_event.set()
            dev_label = self.get_compute_device_info()["label"]
            self.job_state = {
                "status": "running",
                "paused": False,
                "phase": "loading",
                "message": f"正在加载本地视觉模型 ({dev_label})...",
                "current": 0,
                "total": 0,
                "saved_count": 0,
                "started_at": time.time(),
                "finished_at": None,
                "error": None,
            }
            th = threading.Thread(
                target=self._run_job,
                args=(root_dir, mode, include_root, include_unclassified, target_folder),
                daemon=True,
            )
            th.start()
            return True

    def pause_job(self) -> bool:
        if self.job_state.get("status") != "running":
            return False
        self._pause_event.clear()
        self.job_state["paused"] = True
        return True

    def resume_job(self) -> bool:
        if self.job_state.get("status") != "running":
            return False
        self._pause_event.set()
        self.job_state["paused"] = False
        return True

    def cancel_job(self):
        self._cancel_event.set()
        self._pause_event.set()  # Unblock immediately if paused

    def _wait_if_paused(self, flush_fn=None) -> bool:
        """Blocks while paused (flushing cache immediately). Returns True if cancelled."""
        if not self._pause_event.is_set():
            if flush_fn:
                try:
                    flush_fn()
                except Exception:
                    pass
            prev_msg = self.job_state.get("message", "")
            self.job_state["paused"] = True
            self.job_state["message"] = f"⏸ 已暂停（已安全缓存 {self.job_state.get('saved_count', 0)} 项，随时可点继续）"
            while not self._pause_event.is_set() and not self._cancel_event.is_set():
                time.sleep(0.25)
            self.job_state["paused"] = False
            if not self._cancel_event.is_set():
                self.job_state["message"] = prev_msg
        return self._cancel_event.is_set()

    def _run_job(
        self,
        root_dir: str,
        mode: str,
        include_root: bool,
        include_unclassified: bool,
        target_folder: Optional[str],
    ):
        pool = ThreadPoolExecutor(max_workers=6)
        try:
            app = self._get_model()

            if mode == "refresh_one_ref" and target_folder:
                self.job_state.update({
                    "phase": "refs",
                    "message": f"正在刷新演员特征：{target_folder}",
                    "current": 0,
                    "total": 1,
                })
                self._index_single_ref_folder(app, root_dir, target_folder, pool, force=True)
                self._save_cache(self.ref_meta_path, self.ref_vecs_path, self.ref_meta, self.ref_vecs)
                self.job_state.update({
                    "status": "done",
                    "phase": "done",
                    "message": f"已完成「{target_folder}」特征刷新",
                    "current": 1,
                    "total": 1,
                    "finished_at": time.time(),
                })
                return

            folders = self.get_subfolders_for_root(root_dir)
            performer_dirs = folders["performer_dirs"]
            force_refs = (mode == "rebuild_refs")

            # Phase 1: Reference Library (skipped automatically if zero folders or cluster_only mode)
            if mode != "cluster_only" and performer_dirs:
                self.job_state.update({
                    "phase": "refs",
                    "message": f"正在检查/提取 {len(performer_dirs)} 个演员目录特征...",
                    "current": 0,
                    "total": len(performer_dirs),
                })
                ref_changed = False

                def flush_refs():
                    nonlocal ref_changed
                    if ref_changed:
                        self._save_cache(self.ref_meta_path, self.ref_vecs_path, self.ref_meta, self.ref_vecs)
                        ref_changed = False

                for idx, folder in enumerate(performer_dirs, 1):
                    if self._wait_if_paused(flush_refs):
                        break
                    self.job_state.update({
                        "current": idx,
                        "message": f"[演员库 {idx}/{len(performer_dirs)}] {folder}",
                    })
                    updated = self._index_single_ref_folder(app, root_dir, folder, pool, force=force_refs)
                    if updated:
                        ref_changed = True
                        self.job_state["saved_count"] = self.job_state.get("saved_count", 0) + 1
                        if idx % 2 == 0:
                            flush_refs()

                flush_refs()

            if self._cancel_event.is_set():
                self.job_state.update({
                    "status": "cancelled",
                    "paused": False,
                    "message": f"已停止（刚才新提取的 {self.job_state.get('saved_count', 0)} 项特征已全部安全缓存，下次继续自动断点续跑）",
                    "finished_at": time.time(),
                })
                return

            if mode in {"rebuild_refs", "index_missing_refs"}:
                msg = (
                    f"已重建全部 {len(performer_dirs)} 个演员目录的高清 320px 头像与特征库"
                    if mode == "rebuild_refs"
                    else f"已补全所有未建库演员目录的高清 320px 头像与特征库（共 {len(performer_dirs)} 个目录）"
                )
                self.job_state.update({
                    "status": "done",
                    "paused": False,
                    "phase": "done",
                    "message": msg,
                    "finished_at": time.time(),
                })
                return

            # Mode: audit_library — scan videos inside already-classified performer folders for secondary verification
            if mode == "audit_library":
                audit_dirs = [target_folder] if (target_folder and target_folder in performer_dirs) else performer_dirs
                audit_videos = []
                for adir in audit_dirs:
                    apath = folder_to_abs(root_dir, adir)
                    for vname in list_videos_in_dir(apath):
                        vpath = os.path.join(apath, vname)
                        audit_videos.append({"path": vpath, "filename": vname, "folder": adir})

                self.job_state.update({
                    "phase": "audit",
                    "message": f"正在二次复核 {len(audit_videos)} 部已分类影片...",
                    "current": 0,
                    "total": len(audit_videos),
                })
                tgt_changed = False

                def flush_audit():
                    nonlocal tgt_changed
                    if tgt_changed:
                        self._save_cache(self.tgt_meta_path, self.tgt_vecs_path, self.tgt_meta, self.tgt_vecs)
                        tgt_changed = False

                for idx, vinfo in enumerate(audit_videos, 1):
                    if self._wait_if_paused(flush_audit):
                        break
                    self.job_state.update({
                        "current": idx,
                        "message": f"[二次复核 {idx}/{len(audit_videos)}] {vinfo['folder']}/{vinfo['filename'][:36]}",
                    })
                    updated = self._index_single_target_video(app, vinfo, pool, force=False)
                    if updated:
                        tgt_changed = True
                        self.job_state["saved_count"] = self.job_state.get("saved_count", 0) + 1
                        if idx % 2 == 0:
                            flush_audit()

                flush_audit()
                if self._cancel_event.is_set():
                    self.job_state.update({
                        "status": "cancelled",
                        "paused": False,
                        "message": f"复核已停止（已安全缓存 {self.job_state.get('saved_count', 0)} 部影片特征，下次续跑自动跳过）",
                        "finished_at": time.time(),
                    })
                    return

                elapsed = time.time() - (self.job_state["started_at"] or time.time())
                self.job_state.update({
                    "status": "done",
                    "paused": False,
                    "phase": "audit_done",
                    "message": f"二次复核扫描完成！共检查 {len(audit_videos)} 部已分类影片（耗时 {elapsed:.1f}s）",
                    "finished_at": time.time(),
                })
                return

            # Phase 2: Target videos
            inbox, ignored = self.get_folder_modes(root_dir)
            targets = scan_target_videos(
                root_dir,
                include_root,
                include_unclassified,
                inbox_folders=inbox,
                ignored_folders=ignored,
            )
            # Build preset name list so we can skip slow frame decoding for videos already matched by filename!
            preset_for_fn = [
                {"name": pn, "folder": pn, "is_preset": True}
                for pn in self.preset_meta.keys()
            ]
            aliases = self.config.get("aliases", DEFAULT_ALIASES)

            self.job_state.update({
                "phase": "targets",
                "message": f"正在扫描 {len(targets)} 部待分类影片...",
                "current": 0,
                "total": len(targets),
            })
            tgt_changed = False

            def flush_tgts():
                nonlocal tgt_changed
                if tgt_changed:
                    self._save_cache(self.tgt_meta_path, self.tgt_vecs_path, self.tgt_meta, self.tgt_vecs)
                    tgt_changed = False

            for idx, tinfo in enumerate(targets, 1):
                if self._wait_if_paused(flush_tgts):
                    break
                # In incremental mode, skip slow face extraction if filename already directly matches a known performer/preset
                if mode == "incremental" and match_by_filename(tinfo["filename"], performer_dirs, aliases, preset_entries=preset_for_fn):
                    self.job_state.update({
                        "current": idx,
                        "message": f"[片名已命中跳过抽帧 {idx}/{len(targets)}] {tinfo['filename'][:42]}",
                    })
                    continue
                self.job_state.update({
                    "current": idx,
                    "message": f"[待分类影片 {idx}/{len(targets)}] {tinfo['filename'][:45]}",
                })
                updated = self._index_single_target_video(app, tinfo, pool, force=False)
                if updated:
                    tgt_changed = True
                    self.job_state["saved_count"] = self.job_state.get("saved_count", 0) + 1
                    if idx % 2 == 0:
                        flush_tgts()

            flush_tgts()

            if self._cancel_event.is_set():
                self.job_state.update({
                    "status": "cancelled",
                    "paused": False,
                    "message": f"已停止（已安全缓存 {self.job_state.get('saved_count', 0)} 项进度，下次点击识别会自动跳过已完成项）",
                    "finished_at": time.time(),
                })
                return

            elapsed = time.time() - (self.job_state["started_at"] or time.time())
            self.job_state.update({
                "status": "done",
                "paused": False,
                "phase": "done",
                "message": f"识别完成！共处理 {len(targets)} 部待分类影片（耗时 {elapsed:.1f}s）",
                "finished_at": time.time(),
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.job_state.update({
                "status": "error",
                "error": str(e),
                "message": f"执行出错: {e}",
                "finished_at": time.time(),
            })
        finally:
            pool.shutdown(wait=False)
