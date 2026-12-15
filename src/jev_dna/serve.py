"""Zero-dependency HTTP server for the web app.

Serves the repo's static files. With TYPESAFE_API_KEY set, POST /api/dna and /api/verify
make live Jev calls; without it the web app replays the recorded traces in data/.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

from . import ASSETS, REPO_ROOT
from .client import JevClient, JevError, dna_request_image, dna_request_text, has_api_key, parse_dna
from .search import verdict, verify_request
from .segment import JEV_MIN_SIDE, png_bytes, segment

MAX_BODY = 4 * 1024 * 1024
MAX_TEXT = 500


def _ask(req):
    async def run():
        async with JevClient(concurrency=1) as jev:
            return await jev.ask(req)
    return asyncio.run(run())


def _decode_png(b64: str) -> bytes:
    if "," in b64[:64]:
        b64 = b64.split(",", 1)[1]
    img = Image.open(io.BytesIO(base64.b64decode(b64, validate=True))).convert("RGB")
    if min(img.size) < JEV_MIN_SIDE:
        scale = JEV_MIN_SIDE / min(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    if max(img.size) > 1568:
        img.thumbnail((1568, 1568))
    return png_bytes(img)


class Handler(SimpleHTTPRequestHandler):
    _seg = None

    def log_message(self, fmt, *args):  # quieter: one line per API call only
        if self.path.startswith("/api/"):
            super().log_message(fmt, *args)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/web/index.html")
            self.end_headers()
            return
        if self.path == "/api/status":
            return self._json({"live": has_api_key()})
        return super().do_GET()

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_BODY:
                return self._json({"error": "request body too large (max 4 MiB)"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            body = json.loads(self.rfile.read(length) or b"{}")
            if not has_api_key():
                return self._json({"error": "server has no TYPESAFE_API_KEY; offline replay only"}, HTTPStatus.SERVICE_UNAVAILABLE)
            if self.path == "/api/dna":
                return self._json(self._dna(body))
            if self.path == "/api/verify":
                return self._json(self._verify(body))
            return self._json({"error": f"unknown endpoint {self.path}"}, HTTPStatus.NOT_FOUND)
        except (ValueError, KeyError, binascii.Error, OSError) as e:
            return self._json({"error": f"bad request: {e}"}, HTTPStatus.BAD_REQUEST)
        except JevError as e:
            return self._json({"error": str(e)}, HTTPStatus.BAD_GATEWAY)

    def _dna(self, body: dict) -> dict:
        if "text" in body:
            text = str(body["text"]).strip()[:MAX_TEXT]
            if not text:
                raise ValueError("text is empty")
            resp = _ask(dna_request_text(text))
        else:
            resp = _ask(dna_request_image(_decode_png(body["image_png_b64"])))
        return {"dna": [round(v, 3) for v in parse_dna(resp.answers)], "usage": resp.usage()}

    def _verify(self, body: dict) -> dict:
        if Handler._seg is None:
            Handler._seg = segment(ASSETS / "challenge.jpg")
        ids = [int(i) for i in body["candidates"]][:8]
        ref = _decode_png(body["image_png_b64"]) if "image_png_b64" in body else (ASSETS / "typesafe_logo.png").read_bytes()
        resp = _ask(verify_request(ref, [Handler._seg.glyph_png_for_jev(i) for i in ids]))
        return {"candidates": ids, **verdict(resp.answers, ids), "usage": resp.usage()}

    def _json(self, obj, status=HTTPStatus.OK):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    httpd = ThreadingHTTPServer((host, port), partial(Handler, directory=str(REPO_ROOT)))
    mode = "LIVE (TYPESAFE_API_KEY set)" if has_api_key() else "OFFLINE replay (no TYPESAFE_API_KEY)"
    print(f"JevDNA on http://{host}:{port}/  [{mode}]  Ctrl-C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
