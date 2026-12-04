"""Serve the website and its prediction API locally: http://localhost:8000"""
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"
sys.path.insert(0, str(WEB / "api"))
import predict  # noqa: E402

predict.WEB_ROOT = WEB  # web/api/ may hold an older deploy copy of the page

ThreadingHTTPServer(("127.0.0.1", 8000), predict.handler).serve_forever()
