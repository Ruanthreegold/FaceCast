import os
import sys
import time
import shutil
import zipfile
import platform
import threading
import subprocess
import urllib.request
from typing import Dict, List, Any, Optional

import requests

REQUIRED_ONNX_FILES = [
    "1k3d68.onnx",
    "2d106det.onnx",
    "det_10g.onnx",
    "genderage.onnx",
    "w600k_r50.onnx",
]

OFFICIAL_MODEL_URL = "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip"
MIRROR_URLS = [
    "https://ghfast.top/https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip",
    "https://gh-proxy.com/https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip",
    OFFICIAL_MODEL_URL,
]


def detect_system_proxy() -> str:
    """Detects active HTTP/HTTPS proxy from env, Windows registry, or macOS scutil."""
    for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        v = os.environ.get(k, "").strip()
        if v:
            return v

    # Python stdlib reads Windows Internet Settings registry automatically
    try:
        proxies = urllib.request.getproxies()
        for key in ("https", "http", "all"):
            val = (proxies.get(key) or "").strip()
            if val:
                if "://" not in val:
                    val = "http://" + val
                return val
    except Exception:
        pass

    # macOS scutil fallback
    if platform.system() == "Darwin":
        try:
            out = subprocess.run(["scutil", "--proxy"], capture_output=True, text=True, timeout=2).stdout
            lines = dict(
                (p[0].strip(), p[1].strip())
                for line in out.splitlines()
                if ":" in line
                for p in [line.split(":", 1)]
            )
            if lines.get("HTTPSEnable") == "1" and lines.get("HTTPSProxy") and lines.get("HTTPSPort"):
                return f"http://{lines['HTTPSProxy']}:{lines['HTTPSPort']}"
            if lines.get("HTTPEnable") == "1" and lines.get("HTTPProxy") and lines.get("HTTPPort"):
                return f"http://{lines['HTTPProxy']}:{lines['HTTPPort']}"
        except Exception:
            pass

    return ""


class ModelManager:
    """
    Manages the local InsightFace buffalo_l ONNX pack:
      - Auto-discovers & fixes misplaced folders or buffalo_l.zip sitting next to the app
      - Extracts uploaded/imported buffalo_l.zip cleanly (flattening nested folders)
      - Downloads with live progress, system proxy support, and mirror fallback
    """

    def __init__(self, data_dir: str, app_dir: Optional[str] = None):
        self.data_dir = data_dir
        self.app_dir = app_dir or os.path.dirname(data_dir)
        self.model_root = os.path.join(data_dir, "models")
        self.target_dir = os.path.join(self.model_root, "models", "buffalo_l")
        os.makedirs(self.model_root, exist_ok=True)

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self.dl_state: Dict[str, Any] = {
            "status": "idle",  # idle | downloading | extracting | done | error | cancelled
            "percent": 0.0,
            "downloaded_mb": 0.0,
            "total_mb": 0.0,
            "speed_mb": 0.0,
            "source": "",
            "message": "",
            "error": None,
        }

    def get_missing_files(self) -> List[str]:
        return [
            f for f in REQUIRED_ONNX_FILES
            if not os.path.isfile(os.path.join(self.target_dir, f))
            or os.path.getsize(os.path.join(self.target_dir, f)) < 100_000
        ]

    def is_ready(self) -> bool:
        return len(self.get_missing_files()) == 0

    def extract_zip_to_target(self, zip_path: str) -> int:
        """
        Extracts the 5 required .onnx files from any buffalo_l.zip regardless of nesting depth.
        Returns number of extracted .onnx files.
        """
        os.makedirs(self.target_dir, exist_ok=True)
        extracted = 0
        req_set = set(REQUIRED_ONNX_FILES)

        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                base = os.path.basename(info.filename)
                if base in req_set:
                    dst = os.path.join(self.target_dir, base)
                    tmp = dst + ".tmp"
                    with zf.open(info, "r") as src_f, open(tmp, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
                    os.replace(tmp, dst)
                    extracted += 1

        if extracted == 0 or not self.is_ready():
            missing = self.get_missing_files()
            raise ValueError(f"压缩包中缺少必要的模型文件: {', '.join(missing)}")
        return extracted

    def _candidate_search_dirs(self) -> List[str]:
        dirs = [
            self.target_dir,
            os.path.join(self.model_root, "models"),
            os.path.join(self.model_root, "buffalo_l"),
            self.model_root,
            self.data_dir,
            self.app_dir,
        ]
        if getattr(sys, "frozen", False):
            exe_dir = os.path.dirname(os.path.abspath(sys.executable))
            dirs.append(exe_dir)
            if platform.system() == "Darwin":
                # Also check directory containing FaceCast.app
                dirs.append(os.path.dirname(os.path.dirname(os.path.dirname(exe_dir))))
        # Deduplicate while preserving order
        seen = set()
        out = []
        for d in dirs:
            if d and os.path.isdir(d):
                rp = os.path.realpath(d)
                if rp not in seen:
                    seen.add(rp)
                    out.append(d)
        return out

    def auto_discover_and_repair(self) -> Dict[str, Any]:
        """
        If model isn't ready yet, scans nearby directories for:
          1) Misplaced .onnx files (e.g. extra/missing nested 'models' or 'buffalo_l' folder)
          2) A local 'buffalo_l.zip' dropped next to FaceCast.exe / FaceCast.app / data/
        """
        if self.is_ready():
            return {"ready": True, "repaired": False}

        # 1. Check for misplaced extracted .onnx files (e.g. buffalo_l/buffalo_l/*.onnx or models/buffalo_l/*.onnx)
        nested_candidates = [
            os.path.join(self.target_dir, "buffalo_l"),
            os.path.join(self.model_root, "buffalo_l"),
            os.path.join(self.data_dir, "buffalo_l"),
            os.path.join(self.app_dir, "buffalo_l"),
        ]
        if getattr(sys, "frozen", False):
            nested_candidates.append(os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "buffalo_l"))

        for cand in nested_candidates:
            if os.path.isdir(cand) and os.path.realpath(cand) != os.path.realpath(self.target_dir):
                if all(os.path.isfile(os.path.join(cand, f)) for f in REQUIRED_ONNX_FILES):
                    os.makedirs(self.target_dir, exist_ok=True)
                    for f in REQUIRED_ONNX_FILES:
                        shutil.copy2(os.path.join(cand, f), os.path.join(self.target_dir, f))
                    return {"ready": True, "repaired": True, "source": cand}

        # 2. Check for buffalo_l.zip in app/data/models directories
        for d in self._candidate_search_dirs():
            zp = os.path.join(d, "buffalo_l.zip")
            if os.path.isfile(zp) and os.path.getsize(zp) > 50 * 1024 * 1024:
                try:
                    self.extract_zip_to_target(zp)
                    return {"ready": True, "repaired": True, "source": zp}
                except Exception:
                    pass

        return {"ready": False, "repaired": False}

    def get_status(self) -> Dict[str, Any]:
        if not self.is_ready() and self.dl_state["status"] not in {"downloading", "extracting"}:
            self.auto_discover_and_repair()
        missing = self.get_missing_files()
        return {
            "ready": len(missing) == 0,
            "missing_files": missing,
            "target_dir": self.target_dir,
            "detected_proxy": detect_system_proxy(),
            "download": dict(self.dl_state),
        }

    def cancel_download(self):
        self._cancel_event.set()

    def start_download(
        self,
        proxy: str = "",
        use_mirror: bool = True,
        custom_url: str = "",
    ) -> bool:
        with self._lock:
            if self.dl_state["status"] in {"downloading", "extracting"}:
                return False
            self._cancel_event.clear()
            self.dl_state = {
                "status": "downloading",
                "percent": 0.0,
                "downloaded_mb": 0.0,
                "total_mb": 275.0,
                "speed_mb": 0.0,
                "source": "",
                "message": "正在连接下载源...",
                "error": None,
            }
            th = threading.Thread(
                target=self._run_download,
                args=(proxy.strip(), use_mirror, custom_url.strip()),
                daemon=True,
            )
            th.start()
            return True

    def _run_download(self, proxy: str, use_mirror: bool, custom_url: str):
        # Resolve effective proxy
        eff_proxy = proxy or detect_system_proxy()
        proxies = {"http": eff_proxy, "https": eff_proxy} if eff_proxy else None

        urls = []
        if custom_url:
            urls.append(("自定义链接", custom_url))
        if use_mirror:
            urls.append(("国内加速镜像 #1 (ghfast)", MIRROR_URLS[0]))
            urls.append(("国内加速镜像 #2 (gh-proxy)", MIRROR_URLS[1]))
            urls.append(("GitHub 官方源", OFFICIAL_MODEL_URL))
        else:
            urls.append(("GitHub 官方源", OFFICIAL_MODEL_URL))
            urls.append(("国内加速镜像 #1 (ghfast)", MIRROR_URLS[0]))

        os.makedirs(self.target_dir, exist_ok=True)
        tmp_zip = os.path.join(self.model_root, "buffalo_l_download.zip.part")
        last_err = ""

        for label, url in urls:
            if self._cancel_event.is_set():
                self.dl_state.update({"status": "cancelled", "message": "已取消下载"})
                return

            # Try with configured proxy first, then direct if proxy failed (especially for mirrors!)
            attempts = []
            if proxies:
                attempts.append((f"{label}（代理）", proxies))
                if "github.com/deepinsight" not in url or use_mirror:
                    attempts.append((f"{label}（直连）", None))
            else:
                attempts.append((label, None))

            for attempt_label, attempt_proxies in attempts:
                if self._cancel_event.is_set():
                    self.dl_state.update({"status": "cancelled", "message": "已取消下载"})
                    return
                try:
                    self.dl_state.update({
                        "status": "downloading",
                        "source": attempt_label,
                        "percent": 0.0,
                        "downloaded_mb": 0.0,
                        "message": f"正在连接 {attempt_label}...",
                        "error": None,
                    })
                    headers = {"User-Agent": "FaceCast/1.1"}
                    with requests.get(
                        url,
                        stream=True,
                        timeout=(15, 45),
                        proxies=attempt_proxies,
                        headers=headers,
                        allow_redirects=True,
                    ) as resp:
                        resp.raise_for_status()
                        total = int(resp.headers.get("content-length") or 0)
                        if total > 0 and total < 50 * 1024 * 1024:
                            raise ValueError("返回的不是有效的模型压缩包")

                        downloaded = 0
                        t_start = time.time()
                        last_ui = t_start

                        with open(tmp_zip, "wb") as fp:
                            for chunk in resp.iter_content(chunk_size=512 * 1024):
                                if self._cancel_event.is_set():
                                    self.dl_state.update({"status": "cancelled", "message": "已取消下载"})
                                    return
                                if not chunk:
                                    continue
                                fp.write(chunk)
                                downloaded += len(chunk)
                                now = time.time()
                                if now - last_ui >= 0.35:
                                    elapsed = max(0.1, now - t_start)
                                    spd = (downloaded / (1024 * 1024)) / elapsed
                                    tot_mb = (total / (1024 * 1024)) if total > 0 else 275.0
                                    dl_mb = downloaded / (1024 * 1024)
                                    pct = min(99.5, (downloaded / total) * 100.0) if total > 0 else min(95.0, (dl_mb / 275.0) * 100.0)
                                    self.dl_state.update({
                                        "percent": round(pct, 1),
                                        "downloaded_mb": round(dl_mb, 1),
                                        "total_mb": round(tot_mb, 1),
                                        "speed_mb": round(spd, 2),
                                        "message": f"正在从 {attempt_label} 下载：{dl_mb:.1f} / {tot_mb:.1f} MB ({spd:.2f} MB/s)",
                                    })
                                    last_ui = now

                    # Extract downloaded zip
                    self.dl_state.update({
                        "status": "extracting",
                        "percent": 99.5,
                        "message": "下载完成，正在校验并解压模型文件...",
                    })
                    self.extract_zip_to_target(tmp_zip)
                    try:
                        os.remove(tmp_zip)
                    except OSError:
                        pass

                    self.dl_state.update({
                        "status": "done",
                        "percent": 100.0,
                        "message": "视觉模型已就绪，可以开始人脸识别！",
                        "error": None,
                    })
                    return
                except Exception as e:
                    last_err = f"{attempt_label}: {e}"
                    try:
                        if os.path.exists(tmp_zip):
                            os.remove(tmp_zip)
                    except OSError:
                        pass

        self.dl_state.update({
            "status": "error",
            "error": last_err,
            "message": f"在线下载失败（可点击左侧「导入本地 buffalo_l.zip」离线安装）：{last_err}",
        })
