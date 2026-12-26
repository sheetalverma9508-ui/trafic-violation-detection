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
    local_only = "--local" in sys.argv
    host = os.environ.get("HOST") or ("127.0.0.1" if local_only else "0.0.0.0")
    if host == "0.0.0.0":
        lan_ip = get_lan_ip()
        print("==================================================")
        print(f"  Desktop URL : http://127.0.0.1:{port}")
        print(f"  Phone URL   : http://{lan_ip}:{port}  (same Wi-Fi)")
        print("==================================================")
    app.run(host=host, port=port, debug=False, threaded=True)
