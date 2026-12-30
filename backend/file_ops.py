import os
import json
import uuid
import shutil
import platform
import subprocess
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".flv", ".wmv"}
SUBTITLE_EXTS = {".vtt", ".srt", ".ass", ".ssa", ".sub"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FACE_REFS_SUBDIR = ".face_refs"


def get_platform_info() -> Dict[str, str]:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return {"os": "macOS", "file_manager": "访达"}
    if sys_name == "Windows":
        return {"os": "Windows", "file_manager": "资源管理器"}
    return {"os": sys_name or "Linux", "file_manager": "文件管理器"}


def default_videos_dir() -> str:
    home = os.path.expanduser("~")
    if platform.system() == "Windows":
        cand = os.path.join(home, "Videos")
        return cand if os.path.isdir(cand) else home
    cand = os.path.join(home, "Movies")
    return cand if os.path.isdir(cand) else home


def is_video_file(filename: str) -> bool:
    if filename.startswith("."):
        return False
    _, ext = os.path.splitext(filename)
    return ext.lower() in VIDEO_EXTS


def is_image_file(filename: str) -> bool:
    if filename.startswith("."):
        return False
    _, ext = os.path.splitext(filename)
    return ext.lower() in IMAGE_EXTS


def is_unclassified_dir(dirname: str) -> bool:
    return dirname.startswith("_未分类")


def normalize_rel_folder(folder: str) -> str:
    """Normalizes path separators to '/' for logical folder IDs (1-level or 2-level)."""
    return folder.replace("\\", "/").strip("/")


def folder_to_abs(root_dir: str, rel_folder: str) -> str:
    parts = [p for p in rel_folder.replace("\\", "/").split("/") if p]
    return os.path.join(root_dir, *parts)


def split_category_and_name(rel_folder: str) -> Tuple[str, str]:
    """Returns (category, display_name). For 1-level folder returns ('', folder)."""
    norm = normalize_rel_folder(rel_folder)
    if "/" in norm:
        cat, name = norm.split("/", 1)
        return cat, name
    return "", norm


def sanitize_single_segment(seg: str, allow_existing_spaces: bool = False) -> str:
    cleaned = seg if allow_existing_spaces else seg.strip()
    invalid_chars = set('/\\:*?"<>|\x00')
    if not cleaned or cleaned.strip() in {"", ".", ".."} or any(c in invalid_chars for c in cleaned):
        raise ValueError(f"文件夹名包含非法字符（Windows/macOS 通用限制）: {seg!r}")
    if not allow_existing_spaces:
        cleaned = cleaned.rstrip(".")
    if not cleaned or cleaned.strip() in {"", ".", ".."}:
        raise ValueError(f"非法的文件夹名称: {seg!r}")
    return cleaned


def sanitize_folder_path(root_dir: str, raw_folder: str) -> str:
    """
    Validates a 1-level ('Creator A') or 2-level ('Region/Creator A') relative folder path.
    Preserves exact existing segment names (e.g. trailing space on an existing folder) if already on disk.
    """
    norm = raw_folder.replace("\\", "/")
    parts = [p for p in norm.split("/") if p != ""]
    if not parts:
        raise ValueError("文件夹名称不能为空")
    if len(parts) > 2:
        raise ValueError(f"最多支持二级目录（分类/演员），不支持更深层级: {raw_folder!r}")

    clean_parts = []
    cur_path = root_dir
    for part in parts:
        exact_candidate = os.path.join(cur_path, part)
        if os.path.isdir(exact_candidate) and part not in {".", ".."}:
            seg = sanitize_single_segment(part, allow_existing_spaces=True)
        else:
            seg = sanitize_single_segment(part, allow_existing_spaces=False)
        clean_parts.append(seg)
        cur_path = os.path.join(cur_path, seg)

    # Containment safety check
    root_real = os.path.realpath(root_dir)
    dst_real = os.path.realpath(os.path.join(root_dir, *clean_parts))
    if dst_real != root_real and not dst_real.startswith(root_real + os.sep):
        raise ValueError(f"安全限制：非法目标路径 {raw_folder!r}")

    return "/".join(clean_parts)


def find_companions(video_path: str) -> List[str]:
    parent = os.path.dirname(video_path)
    stem, _ = os.path.splitext(os.path.basename(video_path))
    companions = []
    if not os.path.isdir(parent):
        return companions
    for f in os.listdir(parent):
        if f.startswith("."):
            continue
        f_stem, f_ext = os.path.splitext(f)
        if f_stem == stem and f_ext.lower() in SUBTITLE_EXTS:
            full = os.path.join(parent, f)
            if os.path.isfile(full):
                companions.append(full)
    return sorted(companions)


def list_subfolders(
    root_dir: str,
    inbox_folders: Optional[List[str]] = None,
    ignored_folders: Optional[List[str]] = None,
) -> Dict[str, List[str]]:
    """
    Supports 1-level ('Creator A') and 2-level ('Category/Creator A') folders,
    plus user-designated inbox (to-be-sorted) and ignored folders.
    Rule:
      - Hidden dirs ('.*') are ignored.
      - '_未分类*' dirs or folders in inbox_folders are treated as unclassified/inbox buckets.
      - Folders in ignored_folders are completely excluded from both performer refs and target scanning.
      - If a 1st-level folder contains non-hidden subdirs (excluding '.face_refs'), it is treated
        as a category container and its child dirs become 'Category/Subdir'.
    """
    if not os.path.isdir(root_dir):
        return {
            "performer_dirs": [],
            "unclassified_dirs": [],
            "ignored_dirs": [],
            "categories": [],
        }

    inbox_set = {normalize_rel_folder(x) for x in (inbox_folders or []) if x}
    ignored_set = {normalize_rel_folder(x) for x in (ignored_folders or []) if x}

    performer_dirs = []
    unclassified_dirs = []
    ignored_dirs = []
    categories = []

    for name in sorted(os.listdir(root_dir)):
        if name.startswith("."):
            continue
        full = os.path.join(root_dir, name)
        if not os.path.isdir(full):
            continue
        if name in ignored_set:
            ignored_dirs.append(name)
            continue
        if is_unclassified_dir(name) or name in inbox_set:
            unclassified_dirs.append(name)
            continue

        child_dirs = sorted([
            c for c in os.listdir(full)
            if not c.startswith(".") and os.path.isdir(os.path.join(full, c))
        ])
        if child_dirs:
            categories.append(name)
            for child in child_dirs:
                rel = f"{name}/{child}"
                if rel in ignored_set:
                    ignored_dirs.append(rel)
                elif is_unclassified_dir(child) or rel in inbox_set:
                    unclassified_dirs.append(rel)
                else:
                    performer_dirs.append(rel)
        else:
            performer_dirs.append(name)

    return {
        "performer_dirs": sorted(performer_dirs),
        "unclassified_dirs": sorted(unclassified_dirs),
        "ignored_dirs": sorted(ignored_dirs),
        "categories": sorted(categories),
    }


def list_videos_in_dir(dir_path: str) -> List[str]:
    if not os.path.isdir(dir_path):
        return []
    return sorted([f for f in os.listdir(dir_path) if is_video_file(f) and os.path.isfile(os.path.join(dir_path, f))])


def list_reference_images_in_dir(dir_path: str) -> List[str]:
    imgs = []
    if not os.path.isdir(dir_path):
        return imgs
    for f in sorted(os.listdir(dir_path)):
        if is_image_file(f):
            full = os.path.join(dir_path, f)
            if os.path.isfile(full):
                imgs.append(full)
    ref_sub = os.path.join(dir_path, FACE_REFS_SUBDIR)
    if os.path.isdir(ref_sub):
        for f in sorted(os.listdir(ref_sub)):
            if is_image_file(f):
                full = os.path.join(ref_sub, f)
                if os.path.isfile(full):
                    imgs.append(full)
    return imgs


def scan_target_videos(
    root_dir: str,
    include_root: bool = True,
    include_unclassified: bool = True,
    inbox_folders: Optional[List[str]] = None,
    ignored_folders: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    targets = []
    if not os.path.isdir(root_dir):
        return targets

    folders = list_subfolders(root_dir, inbox_folders=inbox_folders, ignored_folders=ignored_folders)

    def add_video(bucket: str, full_path: str):
        st = os.stat(full_path)
        comps = find_companions(full_path)
        targets.append({
            "path": full_path,
            "rel_path": os.path.relpath(full_path, root_dir).replace("\\", "/"),
            "filename": os.path.basename(full_path),
            "bucket": bucket,
            "size_bytes": st.st_size,
            "size_mb": round(st.st_size / (1024 * 1024), 1),
            "mtime": round(st.st_mtime, 2),
            "companions": [os.path.basename(c) for c in comps],
        })

    if include_root:
        for f in list_videos_in_dir(root_dir):
            add_video("根目录", os.path.join(root_dir, f))
        # Also pick up loose unclassified videos placed directly inside a 1st-level category container
        for cat in folders["categories"]:
            cat_path = os.path.join(root_dir, cat)
            for f in list_videos_in_dir(cat_path):
                add_video(f"{cat}/ (待分演员)", os.path.join(cat_path, f))

    if include_unclassified:
        for udir in folders["unclassified_dirs"]:
            upath = folder_to_abs(root_dir, udir)
            for f in list_videos_in_dir(upath):
                add_video(udir, os.path.join(upath, f))

    return targets


def save_reference_photo_bytes(root_dir: str, folder_name: str, files: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not os.path.isdir(root_dir):
        raise ValueError(f"根目录不存在: {root_dir}")
    clean_folder = sanitize_folder_path(root_dir, folder_name)
    folder_path = folder_to_abs(root_dir, clean_folder)
    refs_dir = os.path.join(folder_path, FACE_REFS_SUBDIR)
    os.makedirs(refs_dir, exist_ok=True)

    saved = []
    for item in files:
        orig = os.path.basename(item["filename"] or "photo.jpg")
        _, ext = os.path.splitext(orig)
        ext = ext.lower() if ext.lower() in IMAGE_EXTS else ".jpg"
        out_name = f"ref_{uuid.uuid4().hex[:8]}{ext}"
        out_path = os.path.join(refs_dir, out_name)
        with open(out_path, "wb") as fp:
            fp.write(item["content"])
        saved.append(out_path)

    return {
        "folder": clean_folder,
        "folder_path": folder_path,
        "saved_paths": saved,
    }


def load_history(history_path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(history_path):
        return []
    try:
        with open(history_path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def save_history(history_path: str, history: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    tmp = history_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(history, fp, ensure_ascii=False, indent=2)
    os.replace(tmp, history_path)


def execute_batch_move(
    root_dir: str,
    items: List[Dict[str, str]],
    history_path: str,
) -> Dict[str, Any]:
    if not os.path.isdir(root_dir):
        raise ValueError(f"根目录不存在: {root_dir}")
    if not items:
        raise ValueError("没有需要移动的文件")

    root_real = os.path.realpath(root_dir)
    planned_ops = []
    seen_dst = set()
    created_dirs = []
    new_dir_set = set()

    for item in items:
        src = item["src"]
        target_folder = sanitize_folder_path(root_dir, item["target_folder"])

        if not os.path.isfile(src):
            raise FileNotFoundError(f"源文件不存在: {src}")
        src_real = os.path.realpath(src)
        if not src_real.startswith(root_real + os.sep):
            raise ValueError(f"安全限制：源文件不在当前根目录内: {src}")

        dst_dir = folder_to_abs(root_dir, target_folder)
        dst = os.path.join(dst_dir, os.path.basename(src))

        if os.path.realpath(os.path.dirname(src)) == os.path.realpath(dst_dir):
            continue

        if os.path.exists(dst) or dst in seen_dst:
            raise FileExistsError(f"目标已存在同名文件，取消移动: {dst}")
        seen_dst.add(dst)

        comp_ops = []
        for c_src in find_companions(src):
            c_dst = os.path.join(dst_dir, os.path.basename(c_src))
            if os.path.exists(c_dst) or c_dst in seen_dst:
                raise FileExistsError(f"目标已存在同名附属文件: {c_dst}")
            seen_dst.add(c_dst)
            comp_ops.append({"src": c_src, "dst": c_dst})

        if not os.path.exists(dst_dir) and dst_dir not in new_dir_set:
            new_dir_set.add(dst_dir)
            created_dirs.append(dst_dir)

        planned_ops.append({
            "src": src,
            "dst": dst,
            "filename": os.path.basename(src),
            "target_folder": target_folder,
            "companions": comp_ops,
        })

    if not planned_ops:
        return {"moved_count": 0, "batch": None, "message": "所选文件均已在目标文件夹中"}

    for d in created_dirs:
        os.makedirs(d, exist_ok=True)

    for op in planned_ops:
        shutil.move(op["src"], op["dst"])
        for comp in op["companions"]:
            shutil.move(comp["src"], comp["dst"])

    batch = {
        "batch_id": uuid.uuid4().hex[:10],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "root_dir": root_dir,
        "created_dirs": created_dirs,
        "operations": planned_ops,
        "undone": False,
    }
    history = load_history(history_path)
    history.insert(0, batch)
    save_history(history_path, history[:100])

    return {
        "moved_count": len(planned_ops),
        "created_dirs": [os.path.relpath(d, root_dir).replace("\\", "/") for d in created_dirs],
        "batch": batch,
    }


def undo_batch_move(batch_id: str, history_path: str) -> Dict[str, Any]:
    history = load_history(history_path)
    target_batch = None
    for b in history:
        if b.get("batch_id") == batch_id:
            target_batch = b
            break
    if not target_batch:
        raise ValueError(f"找不到历史批次: {batch_id}")
    if target_batch.get("undone"):
        raise ValueError("该批次已撤销过")

    ops = target_batch.get("operations", [])
    for op in ops:
        if not os.path.isfile(op["dst"]):
            raise FileNotFoundError(f"无法撤销，目标位置文件不存在: {op['dst']}")
        if os.path.exists(op["src"]):
            raise FileExistsError(f"无法撤销，原位置已存在同名文件: {op['src']}")
        for comp in op.get("companions", []):
            if os.path.isfile(comp["dst"]) and os.path.exists(comp["src"]):
                raise FileExistsError(f"无法撤销，原位置已存在同名附属文件: {comp['src']}")

    restored = 0
    for op in ops:
        os.makedirs(os.path.dirname(op["src"]), exist_ok=True)
        shutil.move(op["dst"], op["src"])
        restored += 1
        for comp in op.get("companions", []):
            if os.path.isfile(comp["dst"]):
                shutil.move(comp["dst"], comp["src"])

    removed_dirs = []
    for d in target_batch.get("created_dirs", []):
        if os.path.isdir(d):
            remaining = [f for f in os.listdir(d) if not f.startswith(".")]
            if not remaining:
                ds = os.path.join(d, ".DS_Store")
                if os.path.exists(ds):
                    os.remove(ds)
                try:
                    os.rmdir(d)
                    removed_dirs.append(os.path.basename(d))
                except OSError:
                    pass

    target_batch["undone"] = True
    target_batch["undone_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    save_history(history_path, history)

    return {
        "restored_count": restored,
        "removed_dirs": removed_dirs,
        "batch_id": batch_id,
    }


def rename_performer_folder(root_dir: str, old_name: str, new_name: str) -> Dict[str, str]:
    old_clean = sanitize_folder_path(root_dir, old_name)
    old_path = folder_to_abs(root_dir, old_clean)
    if not os.path.isdir(old_path):
        raise FileNotFoundError(f"文件夹不存在: {old_name}")
    new_clean = sanitize_folder_path(root_dir, new_name)
    if new_clean == old_clean:
        return {"old_name": old_clean, "new_name": new_clean}
    new_path = folder_to_abs(root_dir, new_clean)
    if os.path.exists(new_path):
        raise FileExistsError(f"目标文件夹已存在: {new_clean}")
    os.makedirs(os.path.dirname(new_path), exist_ok=True)
    shutil.move(old_path, new_path)
    return {"old_name": old_clean, "new_name": new_clean}


def merge_performer_folders(
    root_dir: str,
    src_folder: str,
    dst_folder: str,
    history_path: str,
) -> Dict[str, Any]:
    src_clean = sanitize_folder_path(root_dir, src_folder)
    dst_clean = sanitize_folder_path(root_dir, dst_folder)
    if src_clean == dst_clean:
        raise ValueError("源文件夹与目标文件夹不能相同")
    src_path = folder_to_abs(root_dir, src_clean)
    dst_path = folder_to_abs(root_dir, dst_clean)
    if not os.path.isdir(src_path):
        raise FileNotFoundError(f"源文件夹不存在: {src_clean}")
    if not os.path.isdir(dst_path):
        raise FileNotFoundError(f"目标文件夹不存在: {dst_clean}")

    vids = list_videos_in_dir(src_path)
    moved_count = 0
    batch = None
    if vids:
        items = [{"src": os.path.join(src_path, v), "target_folder": dst_clean} for v in vids]
        res = execute_batch_move(root_dir, items, history_path)
        moved_count = res.get("moved_count", 0)
        batch = res.get("batch")

    moved_photos = 0
    src_imgs = list_reference_images_in_dir(src_path)
    if src_imgs:
        dst_refs = os.path.join(dst_path, FACE_REFS_SUBDIR)
        os.makedirs(dst_refs, exist_ok=True)
        for img_p in src_imgs:
            base_name = os.path.basename(img_p)
            target_img = os.path.join(dst_refs, base_name)
            if os.path.exists(target_img):
                stem, ext = os.path.splitext(base_name)
                target_img = os.path.join(dst_refs, f"{stem}_{uuid.uuid4().hex[:6]}{ext}")
            shutil.move(img_p, target_img)
            moved_photos += 1

    src_refs = os.path.join(src_path, FACE_REFS_SUBDIR)
    if os.path.isdir(src_refs):
        rem_refs = [f for f in os.listdir(src_refs) if not f.startswith(".")]
        if not rem_refs:
            ds = os.path.join(src_refs, ".DS_Store")
            if os.path.exists(ds):
                os.remove(ds)
            try:
                os.rmdir(src_refs)
            except OSError:
                pass

    removed_src = False
    rem = [f for f in os.listdir(src_path) if not f.startswith(".")]
    if not rem:
        ds = os.path.join(src_path, ".DS_Store")
        if os.path.exists(ds):
            os.remove(ds)
        try:
            os.rmdir(src_path)
            removed_src = True
        except OSError:
            pass

    return {
        "src_folder": src_clean,
        "dst_folder": dst_clean,
        "moved_videos": moved_count,
        "moved_photos": moved_photos,
        "removed_src": removed_src,
        "batch": batch,
    }


def reveal_in_file_manager(path: str):
    norm = os.path.normpath(path)
    if not os.path.exists(norm):
        raise FileNotFoundError(f"路径不存在: {norm}")
    sys_name = platform.system()
    if sys_name == "Darwin":
        subprocess.Popen(["open", "-R", norm])
    elif sys_name == "Windows":
        if os.path.isdir(norm):
            subprocess.Popen(["explorer", norm])
        else:
            subprocess.Popen(["explorer", "/select,", norm])
    else:
        target = norm if os.path.isdir(norm) else os.path.dirname(norm)
        subprocess.Popen(["xdg-open", target])


reveal_in_finder = reveal_in_file_manager


def open_with_default_app(path: str):
    norm = os.path.normpath(path)
    if not os.path.exists(norm):
        raise FileNotFoundError(f"路径不存在: {norm}")
    sys_name = platform.system()
    if sys_name == "Darwin":
        subprocess.Popen(["open", norm])
    elif sys_name == "Windows":
        os.startfile(norm)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", norm])


def pick_directory_dialog(initial_dir: str = "") -> str:
    """Opens a native OS folder selection dialog and returns the selected path (or empty string if cancelled)."""
    sys_name = platform.system()
    init = initial_dir if (initial_dir and os.path.isdir(initial_dir)) else default_videos_dir()

    if sys_name == "Darwin":
        escaped = init.replace("\\", "\\\\").replace('"', '\\"')
        script = f'POSIX path of (choose folder with prompt "选择影片根目录" default location (POSIX file "{escaped}"))'
        r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if r.returncode != 0:
            return ""
        return r.stdout.strip().rstrip("/") or "/"

    if sys_name == "Windows":
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            chosen = filedialog.askdirectory(title="选择影片根目录", initialdir=init)
            root.destroy()
            return os.path.normpath(chosen) if chosen else ""
        except Exception as e:
            raise RuntimeError(f"无法打开目录选择框: {e}")

    # Linux fallback via zenity or tkinter
    try:
        r = subprocess.run(["zenity", "--file-selection", "--directory", f"--filename={init}/"], capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout.strip()
    except FileNotFoundError:
        pass
    return ""
