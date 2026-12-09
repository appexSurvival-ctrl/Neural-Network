"""Single-command launcher for the interactive GlassBox NN GUI playground."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import webbrowser

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_scratch.web_gui import create_server  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch GlassBox NN Interactive Playground")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab")
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"GlassBox NN Playground running at {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down GlassBox NN Playground.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
