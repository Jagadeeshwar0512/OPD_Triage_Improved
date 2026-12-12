"""Run Playwright against isolated, explicitly managed local services on Windows."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from backend.app.config import ROOT, WORK


def wait_for(url, process):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Test server exited before becoming ready")
        try:
            with urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError(url)


def main():
    node = shutil.which("node")
    if not node:
        raise SystemExit("Install Node.js before running browser tests.")
    WORK.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=WORK) as directory:
        env = {
            **os.environ,
            "DATABASE_URL": "sqlite:///"
            + (Path(directory) / "browser.sqlite3").as_posix(),
            "OPD_DEMO_ENABLED": "1",
            "OPD_DEMO_PASSWORD": "TriageDemo!26",
            "OPD_NLP_PATH": "",
            "OPD_PROJECT_PG_BIN": "",
            "OPD_API_PORT": "8001",
            "OPD_FRONTEND_PORT": "5174",
            "OPD_E2E_EXTERNAL_URL": "http://127.0.0.1:5174",
        }
        subprocess.run(
            [sys.executable, "-m", "scripts.bootstrap"], cwd=ROOT, env=env, check=True
        )
        processes = []
        try:
            for command, cwd, url in [
                (
                    [
                        sys.executable,
                        "-m",
                        "uvicorn",
                        "backend.app.main:app",
                        "--port",
                        "8001",
                    ],
                    ROOT,
                    "http://127.0.0.1:8001/api/health",
                ),
                (
                    [
                        node,
                        "node_modules/vite/bin/vite.js",
                        "--port",
                        "5174",
                        "--strictPort",
                    ],
                    ROOT / "frontend",
                    env["OPD_E2E_EXTERNAL_URL"],
                ),
            ]:
                process = subprocess.Popen(command, cwd=cwd, env=env)
                processes.append(process)
                wait_for(url, process)
            subprocess.run(
                [node, "node_modules/@playwright/test/cli.js", "test"],
                cwd=ROOT / "frontend",
                env=env,
                check=True,
            )
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    if os.name == "nt":
                        # The Windows venv launcher starts a child interpreter holding SQLite open.
                        subprocess.run(
                            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                            check=True,
                            stdout=subprocess.DEVNULL,
                        )
                    else:
                        process.terminate()
                    process.wait(timeout=20)


if __name__ == "__main__":
    main()
