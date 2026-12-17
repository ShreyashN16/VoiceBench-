#!/usr/bin/env python3
"""Capture genuine VoiceBench UI screenshots from locally running services.

Run from the repository root:
  pip install playwright
  python -m playwright install chromium
  python scripts/capture_readme_screenshots.py

Expected entry points: backend/main.py and app.py.
"""
from __future__ import annotations
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
API = "http://127.0.0.1:8000"
DASH = "http://127.0.0.1:8501"


def port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.4)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_for(url: str, process: subprocess.Popen | None, timeout: int = 90) -> None:
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Service exited with code {process.returncode}: {url}")
        try:
            with urlopen(url, timeout=2) as response:
                if response.status < 500:
                    return
        except Exception as exc:
            last_error = exc
        time.sleep(1)
    raise TimeoutError(f"Timed out waiting for {url}: {last_error}")


def main() -> int:
    if not (ROOT / "backend" / "main.py").exists() or not (ROOT / "app.py").exists():
        print("ERROR: Run from the VoiceBench root; expected backend/main.py and app.py.")
        return 2
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Install with: pip install playwright")
        print("Then run: python -m playwright install chromium")
        return 2

    OUT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    started: list[subprocess.Popen] = []
    api_proc = dash_proc = None

    try:
        if not port_open(8000):
            print("Starting FastAPI...")
            api_proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "backend.main:app",
                 "--host", "127.0.0.1", "--port", "8000"],
                cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            started.append(api_proc)
        else:
            print("Using existing FastAPI service on port 8000.")

        if not port_open(8501):
            print("Starting Streamlit...")
            dash_proc = subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", "app.py",
                 "--server.port", "8501", "--server.address", "127.0.0.1",
                 "--server.headless", "true"],
                cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            started.append(dash_proc)
        else:
            print("Using existing Streamlit service on port 8501.")

        wait_for(API + "/health", api_proc)
        wait_for(DASH, dash_proc)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)

            page.goto(DASH, wait_until="networkidle", timeout=90000)
            page.wait_for_timeout(5000)
            page.screenshot(path=str(OUT / "dashboard.png"), full_page=True)
            print("Captured docs/screenshots/dashboard.png")

            page.screenshot(path=str(OUT / "metrics.png"), full_page=False)
            print("Captured docs/screenshots/metrics.png (dashboard viewport)")

            page.goto(API + "/docs", wait_until="networkidle", timeout=60000)
            page.wait_for_timeout(1500)
            page.screenshot(path=str(OUT / "api-docs.png"), full_page=True)
            print("Captured docs/screenshots/api-docs.png")

            browser.close()

        print("Done. Review screenshots before committing.")
        return 0
    except Exception as exc:
        print(f"Screenshot capture failed: {exc}")
        print("Check app dependencies, entry points, ports, and startup commands.")
        return 1
    finally:
        for proc in reversed(started):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
