"""Starts the real Streamlit server headless, checks the health endpoint, then stops it."""
import socket
import subprocess
import sys
import time
import urllib.request

from src import config


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fetch(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.status, response.read().decode("utf-8", "replace")


def test_streamlit_server_starts_headless_and_is_healthy(tmp_path):
    port = free_port()
    log_path = tmp_path / "server.log"
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
             "--server.port", str(port), "--server.address", "127.0.0.1",
             "--browser.gatherUsageStats", "false"],
            cwd=config.PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)
    health, page = None, None
    try:
        deadline = time.time() + 90
        while time.time() < deadline and health is None:
            if proc.poll() is not None:
                break
            try:
                status, body = fetch(f"http://127.0.0.1:{port}/_stcore/health")
                if status == 200:
                    health = body.strip()
            except OSError:
                time.sleep(1)
        if health is not None:
            status, page = fetch(f"http://127.0.0.1:{port}/")
            print(f"\nSERVER RESULT: port={port} health={health!r} root_status={status}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    assert health == "ok", log_text[-2000:]
    assert page and "Streamlit" in page
    assert "Traceback" not in log_text
    assert proc.poll() is not None                        # the server was really stopped
