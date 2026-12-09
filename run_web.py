"""Start the local Chinese web workbench (FastAPI + uvicorn).

Besides PDF conversion / preview, the workbench exposes the Milestone 4 USB
device console (``/api/device/*``): serial discovery, connect/disconnect,
jog/zero/pen/home/unlock, border tracing and the single/multi-page sender.
Select ``mock:grbl`` in the UI to exercise everything without real hardware.
The FastAPI lifespan closes the serial port safely when the server stops.

Examples
--------
    .venv\\Scripts\\python.exe run_web.py
    .venv\\Scripts\\python.exe run_web.py --port 8080 --host 127.0.0.1
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
_VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
if (
    _VENV_PYTHON.is_file()
    and os.environ.get("_HYBRID_PDF_REEXEC") != "1"
    and Path(sys.executable).resolve() != _VENV_PYTHON.resolve()
):
    env = os.environ.copy()
    env["_HYBRID_PDF_REEXEC"] = "1"
    print(f"[run_web] 检测到未使用项目虚拟环境，已自动切换至: {_VENV_PYTHON}")
    raise SystemExit(subprocess.call([str(_VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], env=env))

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
_VENDOR_CNCDRAW = PROJECT_ROOT / "vendor" / "CNCDraw"
if _VENDOR_CNCDRAW.is_dir() and str(_VENDOR_CNCDRAW) not in sys.path:
    sys.path.insert(0, str(_VENDOR_CNCDRAW))


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid PDF Plotter local web workbench")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--reload", action="store_true", help="enable uvicorn auto reload")
    args = parser.parse_args()

    import uvicorn

    url = f"http://{args.host}:{args.port}/"
    print("=" * 66)
    print("  Hybrid PDF Plotter · 本地中文 Web 工作台")
    print(f"  打开浏览器访问: {url}")
    print("  USB 设备面板   : 页面底部「USB 写字机连接与直发控制」")
    print("  无硬件演练     : 串口选择 mock:grbl（GRBL 1.1h 仿真）")
    print("  Ctrl+C 停止服务（会自动急停/安全抬笔并断开串口）")
    print("=" * 66)
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    uvicorn.run(
        "src.web_app:app",
        host=args.host,
        port=args.port,
        reload=bool(args.reload),
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
