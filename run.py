"""Entrypoint to run the AI-Based Traffic Violation Detection System."""

import os
import socket
import sys

from backend.app import create_app

app = create_app()


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    lan_mode = "--lan" in sys.argv or bool(os.environ.get("PORT") or os.environ.get("RENDER") or os.environ.get("HOST"))
    host = os.environ.get("HOST") or ("0.0.0.0" if lan_mode else "127.0.0.1")
    if host == "0.0.0.0":
        lan_ip = get_lan_ip()
        print(f"Local URL:  http://127.0.0.1:{port}")
        print(f"Phone URL (same Wi-Fi): http://{lan_ip}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)
