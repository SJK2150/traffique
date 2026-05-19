"""Launcher for the packaged traffic analysis app.

Usage:
- Source mode: `python main.py`
- Server mode: `python main.py --server`

When packaged with PyInstaller, the same executable is used for both modes.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import requests


def wait_for_server(url: str, timeout_seconds: int = 60) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            response = requests.get(url, timeout=1)
            if response.ok:
                return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"Server did not start within {timeout_seconds} seconds")


def run_server() -> None:
    from api_server import app

    app.run(debug=False, host="0.0.0.0", port=5000)


def run_gui() -> int:
    from pyqt_gui import main as gui_main

    gui_main()
    return 0


def start_server_process(base_dir: Path) -> subprocess.Popen:
    if getattr(sys, "frozen", False):
        command = [sys.executable, "--server"]
    else:
        command = [sys.executable, str(base_dir / "main.py"), "--server"]

    return subprocess.Popen(command, cwd=base_dir)


def main() -> None:
    base_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent

    if "--server" in sys.argv:
        run_server()
        return

    server_process = start_server_process(base_dir)
    try:
        wait_for_server("http://localhost:5000/api/health")
        run_gui()
    finally:
        if server_process.poll() is None:
            server_process.terminate()
            try:
                server_process.wait(timeout=10)
            except Exception:
                server_process.kill()


if __name__ == "__main__":
    main()