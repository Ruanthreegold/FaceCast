import os
import sys
import time
import socket
import threading
import webbrowser

# Guard against None stdout/stderr in macOS --windowed .app bundles
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

# Ensure backend directory is importable in both dev and frozen modes
if not getattr(sys, "frozen", False):
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)

import uvicorn
from server import app, DATA_DIR


def is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((host, port)) == 0


def open_browser_when_ready(host: str, port: int, url: str):
    for _ in range(60):
        if is_port_open(host, port):
            time.sleep(0.25)
            webbrowser.open(url)
            return
        time.sleep(0.25)


def main():
    host = "127.0.0.1"
    port = int(os.environ.get("PORT", "8765"))
    url = f"http://{host}:{port}"

    if is_port_open(host, port):
        print(f"FaceCast 识面已在运行，正在打开浏览器：{url}")
        webbrowser.open(url)
        return

    print("=====================================================")
    print("  FaceCast 识面 · 本地视频人脸智能归类工具")
    print(f"  访问地址：{url}")
    print(f"  数据目录：{DATA_DIR}")
    print("  提示：关闭此窗口或在页面右上角点击「退出服务」即可停止")
    print("=====================================================")

    threading.Thread(target=open_browser_when_ready, args=(host, port, url), daemon=True).start()

    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="warning",
        log_config=None,
    )


if __name__ == "__main__":
    main()
