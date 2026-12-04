"""Serve the website and its prediction API locally: http://localhost:8000

Run from the project folder:
  macOS / Linux:  venv/bin/python scripts/serve_site.py
  Windows:        venv\\Scripts\\python scripts\\serve_site.py
"""
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
sys.path.insert(0, str(WEB / "api"))
import predict  # noqa: E402

predict.WEB_ROOT = WEB  # web/api/ may hold an older deploy copy of the page
predict.LOCAL_MODELS = ROOT / "models"  # use the models in this repo, no copy or download

PORT = 8000

try:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), predict.handler)
except OSError as e:
    sys.exit(f"Could not start on port {PORT} ({e}). Is the website already running?")

print(f"Website running at http://localhost:{PORT} (press Ctrl+C to stop)", flush=True)
try:
    server.serve_forever()
except KeyboardInterrupt:
    print("\nStopped.")
finally:
    server.server_close()
