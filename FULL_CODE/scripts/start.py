import os
import shutil
import socket
import subprocess
import sys
from time import sleep

from backend.app.config import ROOT, WORK, Settings


def ensure_project_postgres():
    bin_path = os.getenv("OPD_PROJECT_PG_BIN")
    if not bin_path:
        return
    from pathlib import Path

    executable = str(Path(bin_path) / "pg_ctl.exe")
    data = WORK / "pgdata"
    if not (data / "PG_VERSION").is_file():
        raise SystemExit("The project PostgreSQL directory is missing. Check DATABASE_URL in .env.")
    arguments = [executable, "status", "-D", str(data)]
    if subprocess.run(arguments, capture_output=True).returncode:
        subprocess.run([
            executable, "start", "-D", str(data), "-o", "-p 55432 -h 127.0.0.1",
            "-l", str(WORK / "pg-demo.log"), "-w",
        ], check=True)


def check_port(port: int, variable: str):
    try:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", port))
    except OSError:
        raise SystemExit(f"Port {port} is in use. Set {variable} in .env or stop the process using the port.") from None


def main():
    Settings.from_env()
    api_port = int(os.getenv("OPD_API_PORT", "8000"))
    frontend_port = int(os.getenv("OPD_FRONTEND_PORT", "5173"))
    check_port(api_port, "OPD_API_PORT")
    check_port(frontend_port, "OPD_FRONTEND_PORT")
    ensure_project_postgres()
    node = shutil.which("node")
    if not node or not (ROOT / "frontend" / "node_modules").is_dir():
        raise SystemExit("Run setup.bat to install the local frontend dependencies.")
    print(f"Dashboard http://127.0.0.1:{frontend_port}  |  API docs http://127.0.0.1:{api_port}/docs", flush=True)
    commands = [
        ([sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", str(api_port)], ROOT),
        ([node, "node_modules/vite/bin/vite.js", "--host", "127.0.0.1", "--port", str(frontend_port), "--strictPort"], ROOT / "frontend"),
    ]
    processes = []
    try:
        for command, directory in commands:
            processes.append(subprocess.Popen(command, cwd=directory))
        while all(process.poll() is None for process in processes):
            sleep(0.4)
        raise SystemExit("An application process exited. Review its output above.")
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], stdout=subprocess.DEVNULL)
                else:
                    process.terminate()
                process.wait(timeout=15)


if __name__ == "__main__":
    main()
