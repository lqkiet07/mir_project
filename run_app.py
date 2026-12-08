"""Single-command launcher for MIR 12-Instrument Studio (FastAPI + pre-built React SPA)."""

import argparse
import os
from pathlib import Path
import sys
import threading
import webbrowser

import uvicorn

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.config import get_settings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Start MIR 12-Instrument Studio Web App.")
    parser.add_argument("--host", default=os.environ.get("MIR_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MIR_PORT", "8000")))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    bundle_path = get_settings().bundle_path
    url = f"http://{args.host}:{args.port}"
    print("=" * 68)
    print(f"MIR 12-Instrument Studio dang khoi dong tai: {url}")
    if not bundle_path.is_file():
        print(f"[LUU Y] Chua thay file trong so mo hinh: {bundle_path}")
        print("Hay tai 'fusion_mir_12_fp16.pt' dat vao thu muc weights/ hoac cau hinh MIR_BUNDLE_PATH trong .env.")
    print("Nhan Ctrl+C de dung may chu.")
    print("=" * 68)

    if not args.no_browser:
        threading.Timer(1.4, lambda: webbrowser.open(url)).start()

    uvicorn.run("backend.app:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
