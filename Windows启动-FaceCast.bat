@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

set PORT=8765
set URL=http://127.0.0.1:%PORT%

echo =====================================================
echo   FaceCast 识面 · 本地视频人脸智能归类工具 (Windows)
echo =====================================================
echo.

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo [提示] 未在 PATH 中检测到 ffmpeg，正在尝试通过 winget 安装...
    where winget >nul 2>nul
    if not errorlevel 1 (
        winget install -e --id Gyan.FFmpeg
    ) else (
        echo [警告] 请手动安装 ffmpeg 并加入系统环境变量 PATH（https://www.gyan.dev/ffmpeg/builds/）
        pause
        exit /b 1
    )
)

if not exist ".venv_win\Scripts\python.exe" (
    echo [首次运行] 正在创建 Windows Python 虚拟环境并安装依赖...
    where uv >nul 2>nul
    if not errorlevel 1 (
        uv venv --python 3.11 .venv_win
        uv pip install --python .venv_win\Scripts\python.exe -r requirements.txt
    ) else (
        py -3.11 -m venv .venv_win 2>nul || python -m venv .venv_win
        if errorlevel 1 (
            echo [错误] 未检测到 Python 3.10/3.11，请先安装 Python 3.11（https://www.python.org/downloads/）
            pause
            exit /b 1
        )
        .venv_win\Scripts\python.exe -m pip install --upgrade pip
        .venv_win\Scripts\python.exe -m pip install -r requirements.txt
    )
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络连接后重试。
        pause
        exit /b 1
    )
    echo [完成] Windows 环境初始化完成！
    echo.
)

echo 正在启动本地服务 %URL% ...
echo （关闭此黑色窗口即可停止服务）
start "" cmd /c "timeout /t 2 /nobreak >nul && start %URL%"
".venv_win\Scripts\python.exe" backend\server.py
pause
