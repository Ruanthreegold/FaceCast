import os
import sys
import shutil
import platform
import subprocess

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(ROOT_DIR, "backend")
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")
BIN_DIR = os.path.join(ROOT_DIR, "bin")
DIST_DIR = os.path.join(ROOT_DIR, "dist")
WORK_DIR = os.path.join(ROOT_DIR, "build", "work")


def main():
    sys_name = platform.system()
    sep = ";" if sys_name == "Windows" else ":"
    entry = os.path.join(BACKEND_DIR, "desktop_entry.py")

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name", "FaceCast",
        "--distpath", DIST_DIR,
        "--workpath", WORK_DIR,
        "--specpath", WORK_DIR,
        "--paths", BACKEND_DIR,
        "--add-data", f"{FRONTEND_DIR}{sep}frontend",
        # Core web & AI hidden imports / data
        "--collect-submodules", "uvicorn",
        "--collect-submodules", "fastapi",
        "--collect-submodules", "starlette",
        "--collect-submodules", "multipart",
        "--collect-all", "insightface",
        "--collect-all", "onnxruntime",
        "--collect-submodules", "yt_dlp",
        "--hidden-import", "cv2",
        "--hidden-import", "PIL",
        "--hidden-import", "requests",
        "--hidden-import", "skimage.transform",
        "--hidden-import", "dedup_engine",
    ]

    if sys_name == "Darwin":
        cmd.extend([
            "--windowed",
            "--osx-bundle-identifier", "com.ruanthreegold.facecast",
        ])
    else:
        cmd.append("--console")

    # Also copy insightface/data/objects -> <MEIPASS>/objects (insightface expects sys._MEIPASS/objects when frozen)
    try:
        import insightface
        ins_objects = os.path.join(os.path.dirname(insightface.__file__), "data", "objects")
        if os.path.isdir(ins_objects):
            cmd.extend(["--add-data", f"{ins_objects}{sep}objects"])
    except Exception:
        pass

    # Include bundled ffmpeg / ffprobe if present in ./bin
    if os.path.isdir(BIN_DIR):
        for fname in os.listdir(BIN_DIR):
            fpath = os.path.join(BIN_DIR, fname)
            if os.path.isfile(fpath) and not fname.startswith("."):
                cmd.extend(["--add-binary", f"{fpath}{sep}bin"])

    cmd.append(entry)

    print("Running PyInstaller:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT_DIR)

    # Package final archive
    if sys_name == "Darwin":
        app_path = os.path.join(DIST_DIR, "FaceCast.app")
        arch = platform.machine().lower()
        zip_name = f"FaceCast-macOS-{arch}.zip"
        zip_path = os.path.join(DIST_DIR, zip_name)
        if os.path.exists(zip_path):
            os.remove(zip_path)
        # Use ditto on macOS to preserve .app symlinks & executable permissions cleanly
        subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", app_path, zip_path], check=True)
        print(f"Built macOS bundle: {zip_path} ({os.path.getsize(zip_path) / (1024*1024):.1f} MB)")
    elif sys_name == "Windows":
        out_dir = os.path.join(DIST_DIR, "FaceCast")
        # Copy README inside portable folder for convenience
        shutil.copy2(os.path.join(ROOT_DIR, "README.md"), os.path.join(out_dir, "README.md"))
        zip_base = os.path.join(DIST_DIR, "FaceCast-Windows-x64")
        zip_path = shutil.make_archive(zip_base, "zip", DIST_DIR, "FaceCast")
        print(f"Built Windows portable package: {zip_path} ({os.path.getsize(zip_path) / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
