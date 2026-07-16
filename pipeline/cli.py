from __future__ import annotations

import argparse
import socket
import threading
import time
import urllib.error
import urllib.request
import webbrowser

import uvicorn

from .config import load_pipeline_config
from .web import create_app


def available_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free dashboard port was found")


def main() -> None:
    parser = argparse.ArgumentParser(description="CineBraid Studio pipeline")
    parser.add_argument("command", choices=("serve",), nargs="?", default="serve")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    config = load_pipeline_config()
    host = str(config.get("dashboard_host", "127.0.0.1"))
    preferred = int(config.get("dashboard_port", 8765))
    existing_url = f"http://{host}:{preferred}"
    if _dashboard_is_running(existing_url):
        print(f"CineBraid Studio is already running: {existing_url}", flush=True)
        if not args.no_browser:
            webbrowser.open(existing_url)
        return
    port = available_port(host, preferred)
    url = f"http://{host}:{port}"
    (config.base_dir / ".dashboard-url").write_text(url, encoding="utf-8")
    print(f"CineBraid Studio: {url}", flush=True)
    if not args.no_browser and bool(config.get("open_browser_on_start", True)):
        threading.Thread(target=_open_browser, args=(url,), daemon=True).start()
    uvicorn.run(create_app(config), host=host, port=port, log_level="info")


def _open_browser(url: str) -> None:
    time.sleep(1.5)
    webbrowser.open(url)


def _dashboard_is_running(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/api/health", timeout=1) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


if __name__ == "__main__":
    main()
