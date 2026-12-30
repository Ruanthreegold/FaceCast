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


def is_quarantine_dir(dirname: str) -> bool:
    return dirname in {"_重复待删", "_duplicates_trash", "_MP4副本"}


def normalize_rel_folder(folder: str) -> str:
    """Normalizes path separators to '/' for logical folder IDs (multi-level 1..6)."""
    return folder.replace("\\", "/").strip("/")


def folder_to_abs(root_dir: str, rel_folder: str) -> str:
    parts = [p for p in rel_folder.replace("\\", "/").split("/") if p]
    return os.path.join(root_dir, *parts)


def split_category_and_name(rel_folder: str) -> Tuple[str, str]:
    """Returns (category_path, leaf_name). For 1-level folder returns ('', folder)."""
    norm = normalize_rel_folder(rel_folder)
    if "/" in norm:
        cat, name = norm.rsplit("/", 1)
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
    Validates a 1-level to 6-level relative folder path (e.g. 'Creator A' or 'Region/Style/Creator A').
    Preserves exact existing segment names (e.g. trailing space on an existing folder) if already on disk.
    """
    norm = raw_folder.replace("\\", "/")
    parts = [p for p in norm.split("/") if p != ""]
    if not parts:
        raise ValueError("文件夹名称不能为空")
    if len(parts) > 6:
        raise ValueError(f"目录层级过深（最多支持 6 级）: {raw_folder!r}")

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
    max_depth: int = 6,
) -> Dict[str, List[str]]:
    """
    Recursively discovers 1-level to 6-level folders, supporting:
      - Hidden dirs ('.*') are ignored.
      - '_重复待删' quarantine dir is treated as ignored automatically.
      - '_未分类*' dirs or folders in inbox_folders are treated as unclassified/inbox buckets
        (all videos nested at ANY depth under them are scanned as target videos).
      - Folders in ignored_folders are completely excluded (along with their subtrees).
      - Any folder containing non-hidden subdirs is treated as a category container,
        and we recurse into its children; leaf dirs become performer_dirs.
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

    performer_dirs: List[str] = []
    unclassified_dirs: List[str] = []
    ignored_dirs: List[str] = []
    categories: List[str] = []

    def walk_dir(abs_dir: str, rel_prefix: str, depth: int):
        try:
            entries = sorted(os.listdir(abs_dir))
        except OSError:
            return
        for name in entries:
            if name.startswith("."):
                continue
            full = os.path.join(abs_dir, name)
            if not os.path.isdir(full):
                continue
            rel = f"{rel_prefix}/{name}" if rel_prefix else name

            if rel in ignored_set or is_quarantine_dir(name):
                ignored_dirs.append(rel)
                continue
            if is_unclassified_dir(name) or rel in inbox_set:
                unclassified_dirs.append(rel)
                continue

            try:
                child_dirs = sorted([
                    c for c in os.listdir(full)
                    if not c.startswith(".") and not is_quarantine_dir(c) and os.path.isdir(os.path.join(full, c))
                ])
            except OSError:
                child_dirs = []

            if child_dirs and depth < max_depth:
                categories.append(rel)
                walk_dir(full, rel, depth + 1)
            else:
                performer_dirs.append(rel)

    walk_dir(root_dir, "", 1)

    return {
        "performer_dirs": sorted(performer_dirs),
        "unclassified_dirs": sorted(unclassified_dirs),
        "ignored_dirs": sorted(ignored_dirs),
        "categories": sorted(categories),
    }


def list_videos_in_dir(dir_path: str) -> List[str]:
    if not os.path.isdir(dir_path):
        return []
    try:
        return sorted([f for f in os.listdir(dir_path) if is_video_file(f) and os.path.isfile(os.path.join(dir_path, f))])
    except OSError:
        return []


def list_videos_recursive(dir_path: str) -> List[Tuple[str, str]]:
    """
    Recursively finds all video files under dir_path (skipping hidden folders).
    Returns sorted list of (rel_dir_inside_dir_path, full_file_path).
    """
    if not os.path.isdir(dir_path):
        return []
    found: List[Tuple[str, str]] = []
    for cur_root, dirs, files in os.walk(dir_path):
        dirs[:] = sorted([d for d in dirs if not d.startswith(".") and not is_quarantine_dir(d)])
        rel_sub = os.path.relpath(cur_root, dir_path).replace("\\", "/")
        if rel_sub == ".":
            rel_sub = ""
        for f in sorted(files):
            if is_video_file(f):
                full = os.path.join(cur_root, f)
                if os.path.isfile(full):
                    found.append((rel_sub, full))
    return found


def list_all_videos_in_root(
    root_dir: str,
    ignored_folders: Optional[List[str]] = None,
    include_quarantine: bool = False,
) -> List[Dict[str, Any]]:
    """Recursively lists every video file across all depth levels of root_dir (for dedup & full audit)."""
    if not os.path.isdir(root_dir):
        return []
    ignored_set = {normalize_rel_folder(x) for x in (ignored_folders or []) if x}
    results: List[Dict[str, Any]] = []
    for cur_root, dirs, files in os.walk(root_dir):
        rel_dir = os.path.relpath(cur_root, root_dir).replace("\\", "/")
        if rel_dir == ".":
            rel_dir = ""
        kept_dirs = []
        for d in sorted(dirs):
            if d.startswith("."):
                continue
            if not include_quarantine and is_quarantine_dir(d):
                continue
            child_rel = f"{rel_dir}/{d}" if rel_dir else d
            if child_rel in ignored_set:
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for f in sorted(files):
            if not is_video_file(f):
                continue
            full = os.path.join(cur_root, f)
            if not os.path.isfile(full):
                continue
            try:
                st = os.stat(full)
            except OSError:
                continue
            results.append({
                "path": full,
                "rel_path": f"{rel_dir}/{f}" if rel_dir else f,
                "folder": rel_dir or "根目录",
                "filename": f,
                "size_bytes": st.st_size,
                "size_mb": round(st.st_size / (1024 * 1024), 1),
                "mtime": round(st.st_mtime, 2),
            })
    return results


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
    seen_paths = set()

    def add_video(bucket: str, full_path: str):
        rp = os.path.realpath(full_path)
        if rp in seen_paths:
            return
        seen_paths.add(rp)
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
        # Pick up loose unclassified videos placed directly inside ANY 1..5-level category container
        for cat in folders["categories"]:
            cat_path = folder_to_abs(root_dir, cat)
            for f in list_videos_in_dir(cat_path):
                add_video(f"{cat}/ (待分演员)", os.path.join(cat_path, f))

    if include_unclassified:
        for udir in folders["unclassified_dirs"]:
            upath = folder_to_abs(root_dir, udir)
            # Recursively scan 2nd/3rd/4th/5th-level subdirectories inside any inbox/unclassified folder!
            for rel_sub, full in list_videos_recursive(upath):
                bucket_label = f"{udir}/{rel_sub}" if rel_sub else udir
                add_video(bucket_label, full)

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


def _unique_dst_path(dst_dir: str, filename: str, reserved: set) -> Tuple[str, bool]:
    """Returns (unique_dst_path, was_renamed) avoiding existing files and reserved batch paths."""
    base_dst = os.path.join(dst_dir, filename)
    if not os.path.exists(base_dst) and base_dst not in reserved:
        return base_dst, False
    stem, ext = os.path.splitext(filename)
    idx = 2
    while True:
        cand = os.path.join(dst_dir, f"{stem} ({idx}){ext}")
        if not os.path.exists(cand) and cand not in reserved:
            return cand, True
        idx += 1


def execute_batch_move(
    root_dir: str,
    items: List[Dict[str, str]],
    history_path: str,
    conflict_policy: str = "rename",  # rename | skip | error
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
    renamed_count = 0
    skipped_count = 0

    for item in items:
        src = item["src"]
        target_folder = sanitize_folder_path(root_dir, item["target_folder"])

        if not os.path.isfile(src):
            raise FileNotFoundError(f"源文件不存在: {src}")
        src_real = os.path.realpath(src)
        if not src_real.startswith(root_real + os.sep):
            raise ValueError(f"安全限制：源文件不在当前根目录内: {src}")

        dst_dir = folder_to_abs(root_dir, target_folder)
        if os.path.realpath(os.path.dirname(src)) == os.path.realpath(dst_dir):
            skipped_count += 1
            continue

        base_name = os.path.basename(src)
        dst = os.path.join(dst_dir, base_name)
        was_renamed = False
        if os.path.exists(dst) or dst in seen_dst:
            if conflict_policy == "error":
                raise FileExistsError(f"目标已存在同名文件，取消移动: {dst}")
            if conflict_policy == "skip":
                skipped_count += 1
                continue
            dst, was_renamed = _unique_dst_path(dst_dir, base_name, seen_dst)
            if was_renamed:
                renamed_count += 1
        seen_dst.add(dst)

        dst_stem = os.path.splitext(os.path.basename(dst))[0]
        comp_ops = []
        for c_src in find_companions(src):
            _, c_ext = os.path.splitext(os.path.basename(c_src))
            c_name = f"{dst_stem}{c_ext}" if was_renamed else os.path.basename(c_src)
            c_dst, _ = _unique_dst_path(dst_dir, c_name, seen_dst)
            seen_dst.add(c_dst)
            comp_ops.append({"src": c_src, "dst": c_dst})

        if not os.path.exists(dst_dir) and dst_dir not in new_dir_set:
            new_dir_set.add(dst_dir)
            created_dirs.append(dst_dir)

        planned_ops.append({
            "src": src,
            "dst": dst,
            "filename": os.path.basename(dst),
            "target_folder": target_folder,
            "companions": comp_ops,
        })

    if not planned_ops:
        return {
            "moved_count": 0,
            "renamed_count": 0,
            "skipped_count": skipped_count,
            "created_dirs": [],
            "batch": None,
            "message": "所选文件均已在目标文件夹中或已跳过",
        }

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
        "renamed_count": renamed_count,
        "skipped_count": skipped_count,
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


def get_parent_dir(path: str) -> str:
    norm = os.path.normpath(path)
    parent = os.path.dirname(norm)
    return parent if parent and os.path.isdir(parent) else norm


def _trash_single_path(path: str):
    """Moves a single file safely to the OS Recycle Bin / Trash (never permanent unlink)."""
    norm = os.path.abspath(path)
    if not os.path.exists(norm):
        return
    sys_name = platform.system()
    if sys_name == "Windows":
        import ctypes
        from ctypes import wintypes

        class SHFILEOPSTRUCTW(ctypes.Structure):
            _fields_ = [
                ("hwnd", wintypes.HWND),
                ("wFunc", wintypes.UINT),
                ("pFrom", wintypes.LPCWSTR),
                ("pTo", wintypes.LPCWSTR),
                ("fFlags", ctypes.c_uint16),
                ("fAnyOperationsAborted", wintypes.BOOL),
                ("hNameMappings", ctypes.c_void_p),
                ("lpszProgressTitle", wintypes.LPCWSTR),
            ]

        FO_DELETE = 3
        FOF_SILENT = 0x0004
        FOF_NOCONFIRMATION = 0x0010
        FOF_ALLOWUNDO = 0x0040
        FOF_NOERRORUI = 0x0400

        op = SHFILEOPSTRUCTW()
        op.wFunc = FO_DELETE
        op.pFrom = norm + "\0\0"
        op.pTo = None
        op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
        res = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
        if res != 0:
            raise RuntimeError(f"移入 Windows 回收站失败 (code={res}): {norm}")
    elif sys_name == "Darwin":
        escaped = norm.replace("\\", "\\\\").replace('"', '\\"')
        r = subprocess.run(
            ["osascript", "-e", f'tell application "Finder" to delete POSIX file "{escaped}"'],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            # Fallback to ~/.Trash when Finder automation is unavailable
            trash_dir = os.path.expanduser("~/.Trash")
            os.makedirs(trash_dir, exist_ok=True)
            dst, _ = _unique_dst_path(trash_dir, os.path.basename(norm), set())
            shutil.move(norm, dst)
    else:
        trash_dir = os.path.expanduser("~/.local/share/Trash/files")
        os.makedirs(trash_dir, exist_ok=True)
        dst, _ = _unique_dst_path(trash_dir, os.path.basename(norm), set())
        shutil.move(norm, dst)


def trash_video_files(root_dir: str, paths: List[str]) -> Dict[str, Any]:
    """Safely moves one or more video files (and companion subtitles) inside root_dir to the OS Trash."""
    if not os.path.isdir(root_dir):
        raise ValueError(f"根目录不存在: {root_dir}")
    root_real = os.path.realpath(root_dir)
    trashed = []
    for p in paths:
        if not os.path.isfile(p):
            continue
        p_real = os.path.realpath(p)
        if not p_real.startswith(root_real + os.sep):
            raise ValueError(f"安全限制：文件不在当前根目录内: {p}")
        comps = find_companions(p)
        _trash_single_path(p)
        for c in comps:
            if os.path.isfile(c):
                _trash_single_path(c)
        trashed.append(p)
    return {"trashed_count": len(trashed), "trashed": trashed}


def rename_video_file(root_dir: str, src_path: str, new_filename: str) -> Dict[str, Any]:
    """Renames a single video file (and its companion subtitles) inside root_dir."""
    if not os.path.isdir(root_dir):
        raise ValueError(f"根目录不存在: {root_dir}")
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"文件不存在: {src_path}")
    root_real = os.path.realpath(root_dir)
    src_real = os.path.realpath(src_path)
    if not src_real.startswith(root_real + os.sep):
        raise ValueError("安全限制：文件不在当前根目录内")

    parent = os.path.dirname(src_path)
    old_base = os.path.basename(src_path)
    _, old_ext = os.path.splitext(old_base)
    clean_new = sanitize_single_segment(new_filename, allow_existing_spaces=False)
    new_stem, new_ext = os.path.splitext(clean_new)
    if not new_ext or new_ext.lower() not in VIDEO_EXTS:
        clean_new = f"{clean_new}{old_ext}"
        new_stem = os.path.splitext(clean_new)[0]

    dst_path = os.path.join(parent, clean_new)
    if os.path.realpath(dst_path) == src_real:
        return {"old_path": src_path, "new_path": dst_path, "filename": clean_new}


def remux_to_mp4_copy(
    root_dir: str,
    src_path: str,
    export_root: str = "",
) -> Dict[str, Any]:
    """
    Losslessly remuxes a non-MP4 video (e.g. .ts / .mkv / .flv) into a standard .mp4 copy
    WITHOUT modifying or deleting the original source file.
    Mirrors the original relative performer/category folder structure under:
      - export_root (if user configured one), OR
      - <root_dir>/_MP4副本/ (default, automatically ignored by library/dedup scans).
    """
    if not os.path.isdir(root_dir):
        raise ValueError(f"根目录不存在: {root_dir}")
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"源文件不存在: {src_path}")

    root_real = os.path.realpath(root_dir)
    src_real = os.path.realpath(src_path)
    if not src_real.startswith(root_real + os.sep):
        raise ValueError("安全限制：源文件不在当前根目录内")

    rel_parent = os.path.relpath(os.path.dirname(src_real), root_real)
    if rel_parent == ".":
        rel_parent = ""

    out_base = os.path.normpath(export_root.strip()) if (export_root and export_root.strip()) else os.path.join(root_dir, "_MP4副本")
    dst_dir = os.path.join(out_base, rel_parent) if rel_parent else out_base
    os.makedirs(dst_dir, exist_ok=True)

    stem, _ = os.path.splitext(os.path.basename(src_path))
    dst_path = os.path.join(dst_dir, f"{stem}.mp4")

    if os.path.isfile(dst_path) and os.path.getsize(dst_path) > 1024:
        return {
            "ok": True,
            "already_exists": True,
            "original_path": src_path,
            "mp4_path": dst_path,
            "size_mb": round(os.path.getsize(dst_path) / (1024 * 1024), 1),
            "audio_reencoded": False,
        }

    tmp_path = os.path.join(dst_dir, f".{stem}.{uuid.uuid4().hex[:6]}.tmp.mp4")
    creationflags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0

    # Attempt 1: 100% pure lossless video + audio copy
    cmd_copy = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        "-i", src_path,
        "-map", "0:v:0", "-map", "0:a:0?",
        "-c:v", "copy", "-c:a", "copy",
        "-movflags", "+faststart",
        tmp_path,
    ]
    audio_reencoded = False
    try:
        r = subprocess.run(cmd_copy, capture_output=True, text=True, timeout=300, creationflags=creationflags)
        if r.returncode != 0 or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) < 1024:
            # Attempt 2: Lossless video copy + AAC audio (for AC3/PCM/incompatible audio tracks in MKV/TS)
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            cmd_aac = [
                "ffmpeg", "-y", "-nostdin", "-v", "error",
                "-i", src_path,
                "-map", "0:v:0", "-map", "0:a:0?",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart",
                tmp_path,
            ]
            r2 = subprocess.run(cmd_aac, capture_output=True, text=True, timeout=600, creationflags=creationflags)
            if r2.returncode != 0 or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) < 1024:
                err_msg = (r2.stderr or r.stderr or "ffmpeg 封装失败").strip()
                raise RuntimeError(f"无损转 MP4 失败: {err_msg[:260]}")
            audio_reencoded = True

        os.replace(tmp_path, dst_path)
        return {
            "ok": True,
            "already_exists": False,
            "original_path": src_path,
            "mp4_path": dst_path,
            "size_mb": round(os.path.getsize(dst_path) / (1024 * 1024), 1),
            "audio_reencoded": audio_reencoded,
        }
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    if os.path.exists(dst_path):
        raise FileExistsError(f"目标文件名已存在: {clean_new}")

    comps = find_companions(src_path)
    shutil.move(src_path, dst_path)
    for c_src in comps:
        _, c_ext = os.path.splitext(os.path.basename(c_src))
        c_dst = os.path.join(parent, f"{new_stem}{c_ext}")
        if not os.path.exists(c_dst):
            shutil.move(c_src, c_dst)

    return {"old_path": src_path, "new_path": dst_path, "filename": clean_new}


def remux_to_mp4_copy(
    root_dir: str,
    src_path: str,
    export_root: str = "",
) -> Dict[str, Any]:
    """
    Losslessly remuxes a non-MP4 video (e.g. .ts / .mkv / .flv) into a standard .mp4 copy
    WITHOUT modifying or deleting the original source file.
    Mirrors the original relative performer/category folder structure under:
      - export_root (if user configured one), OR
      - <root_dir>/_MP4副本/ (default, automatically ignored by library/dedup scans).
    """
    if not os.path.isdir(root_dir):
        raise ValueError(f"根目录不存在: {root_dir}")
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"源文件不存在: {src_path}")

    root_real = os.path.realpath(root_dir)
    src_real = os.path.realpath(src_path)
    if not src_real.startswith(root_real + os.sep):
        raise ValueError("安全限制：源文件不在当前根目录内")

    rel_parent = os.path.relpath(os.path.dirname(src_real), root_real)
    if rel_parent == ".":
        rel_parent = ""

    out_base = os.path.normpath(export_root.strip()) if (export_root and export_root.strip()) else os.path.join(root_dir, "_MP4副本")
    dst_dir = os.path.join(out_base, rel_parent) if rel_parent else out_base
    os.makedirs(dst_dir, exist_ok=True)

    stem, _ = os.path.splitext(os.path.basename(src_path))
    dst_path = os.path.join(dst_dir, f"{stem}.mp4")

    if os.path.isfile(dst_path) and os.path.getsize(dst_path) > 1024:
        return {
            "ok": True,
            "already_exists": True,
            "original_path": src_path,
            "mp4_path": dst_path,
            "size_mb": round(os.path.getsize(dst_path) / (1024 * 1024), 1),
            "audio_reencoded": False,
        }

    tmp_path = os.path.join(dst_dir, f".{stem}.{uuid.uuid4().hex[:6]}.tmp.mp4")
    creationflags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0

    # Attempt 1: 100% pure lossless video + audio copy
    cmd_copy = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        "-i", src_path,
        "-map", "0:v:0", "-map", "0:a:0?",
        "-c:v", "copy", "-c:a", "copy",
        "-movflags", "+faststart",
        tmp_path,
    ]
    audio_reencoded = False
    try:
        r = subprocess.run(cmd_copy, capture_output=True, text=True, timeout=300, creationflags=creationflags)
        if r.returncode != 0 or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) < 1024:
            # Attempt 2: Lossless video copy + AAC audio (for AC3/PCM/incompatible audio tracks in MKV/TS)
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            cmd_aac = [
                "ffmpeg", "-y", "-nostdin", "-v", "error",
                "-i", src_path,
                "-map", "0:v:0", "-map", "0:a:0?",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart",
                tmp_path,
            ]
            r2 = subprocess.run(cmd_aac, capture_output=True, text=True, timeout=600, creationflags=creationflags)
            if r2.returncode != 0 or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) < 1024:
                err_msg = (r2.stderr or r.stderr or "ffmpeg 封装失败").strip()
                raise RuntimeError(f"无损转 MP4 失败: {err_msg[:260]}")
            audio_reencoded = True

        os.replace(tmp_path, dst_path)
        return {
            "ok": True,
            "already_exists": False,
            "original_path": src_path,
            "mp4_path": dst_path,
            "size_mb": round(os.path.getsize(dst_path) / (1024 * 1024), 1),
            "audio_reencoded": audio_reencoded,
        }
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
