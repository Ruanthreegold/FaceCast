#!/bin/zsh
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-8765}"
URL="http://127.0.0.1:${PORT}"

if lsof -iTCP:${PORT} -sTCP:LISTEN -n -P >/dev/null 2>&1; then
  echo "FaceCast 识面 已在运行：${URL}"
  open -a "Google Chrome" "${URL}" 2>/dev/null || open "${URL}"
  exit 0
fi

if [ ! -x "${DIR}/.venv/bin/python" ]; then
  echo "[首次运行] 正在创建 Python 虚拟环境并安装依赖..."
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.11 "${DIR}/.venv"
    uv pip install --python "${DIR}/.venv/bin/python" -r "${DIR}/requirements.txt"
  else
    python3 -m venv "${DIR}/.venv"
    "${DIR}/.venv/bin/pip" install --upgrade pip
    "${DIR}/.venv/bin/pip" install -r "${DIR}/requirements.txt"
  fi
fi

echo "正在启动 FaceCast 识面 (${URL})..."
echo "关闭此窗口即可停止本地服务。"

(
  sleep 1.4
  open -a "Google Chrome" "${URL}" 2>/dev/null || open "${URL}"
) &

cd "${DIR}"
exec "${DIR}/.venv/bin/python" "${DIR}/backend/server.py"
