"""Zero-dependency HTTP server for the web app.

Serves an explicit allowlist of public static files. With TYPESAFE_API_KEY set,
POST /api/dna and /api/verify make live Jev calls; without it the web app replays
the recorded traces in data/.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import posixpath
import threading
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from PIL import Image

from . import ASSETS, REPO_ROOT
from .client import JevClient, JevError, dna_request_image, dna_request_text, has_api_key, parse_dna
from .search import verdict, verify_request
from .segment import JEV_MIN_SIDE, png_bytes, segment

MAX_BODY = 4 * 1024 * 1024
MAX_TEXT = 500
MAX_DECODED_SIDE = 4096
JEV_MAX_SIDE = 1568
LIVE_SEMAPHORE = threading.Semaphore(4)

PUBLIC_FILES = frozenset({
    "/web/index.html",
    "/web/app.js",
    "/web/style.css",
    "/web/data.js",
    "/data/dna_index.json",
    "/data/demo_traces.json",
    "/data/atlas.json",
    "/data/sprites.png",
    "/assets/challenge.jpg",
    "/assets/typesafe_logo.png",
})


def _ask(req):
    async def run():
        async with JevClient(concurrency=1) as jev:
            return await jev.ask(req)
    return asyncio.run(run())


def _decode_png(b64: str) -> bytes:
    if not isinstance(b64, str) or not b64:
        raise ValueError("image_png_b64 must be a non-empty string")
    if "," in b64[:64]:
        b64 = b64.split(",", 1)[1]
    raw = base64.b64decode(b64, validate=True)
    img = Image.open(io.BytesIO(raw))
    w, h = img.size
    if w <= 0 or h <= 0 or max(w, h) > MAX_DECODED_SIDE or w * h > MAX_DECODED_SIDE * MAX_DECODED_SIDE:
        raise ValueError(f"image dimensions {w}x{h} exceed safe bounds")
    img = img.convert("RGB")
    # Downscale oversized images first so extreme aspect ratios never blow up before bounding
    if max(img.size) > JEV_MAX_SIDE:
        img.thumbnail((JEV_MAX_SIDE, JEV_MAX_SIDE), Image.Resampling.LANCZOS)
    # Upscale small images only while keeping the long edge <= JEV_MAX_SIDE
    if min(img.size) < JEV_MIN_SIDE:
        scale = min(JEV_MIN_SIDE / min(img.size), JEV_MAX_SIDE / max(img.size))
        if scale > 1.0:
            img = img.resize(
                (max(1, min(JEV_MAX_SIDE, round(img.width * scale))),
                 max(1, min(JEV_MAX_SIDE, round(img.height * scale)))),
                Image.Resampling.LANCZOS,
            )
    # Pad narrow/extreme-aspect images onto black so both sides satisfy [JEV_MIN_SIDE, JEV_MAX_SIDE]
    if min(img.size) < JEV_MIN_SIDE:
        pw, ph = max(JEV_MIN_SIDE, img.width), max(JEV_MIN_SIDE, img.height)
        canvas = Image.new("RGB", (pw, ph), (0, 0, 0))
        canvas.paste(img, ((pw - img.width) // 2, (ph - img.height) // 2))
        img = canvas
    return png_bytes(img)


def _norm_path(raw_path: str) -> str:
    return posixpath.normpath(urlsplit(raw_path).path)


def _same_origin(origin_or_ref: str | None, host_header: str | None) -> bool:
    if not origin_or_ref:
        return True
    if not host_header:
        return False
    parsed = urlsplit(origin_or_ref)
    return parsed.scheme in ("http", "https") and parsed.netloc == host_header


class Handler(SimpleHTTPRequestHandler):
    _seg = None

    def log_message(self, fmt, *args):  # quieter: one line per API call only
        if self.path.startswith("/api/"):
            super().log_message(fmt, *args)

    def _is_public(self) -> bool:
        return _norm_path(self.path) in PUBLIC_FILES

    def do_HEAD(self):
        norm = _norm_path(self.path)
        if norm in ("/", "/index.html"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/web/index.html")
            self.end_headers()
            return
        if not self._is_public():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        return super().do_HEAD()

    def do_GET(self):
        norm = _norm_path(self.path)
        if norm in ("/", "/index.html"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/web/index.html")
            self.end_headers()
            return
        if norm == "/api/status":
            return self._json({"live": has_api_key()})
        if not self._is_public():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        return super().do_GET()

    def do_POST(self):
        norm = _norm_path(self.path)
        try:
            host = self.headers.get("Host")
            if not _same_origin(self.headers.get("Origin"), host) or not _same_origin(self.headers.get("Referer"), host):
                return self._json({"error": "cross-origin POST rejected"}, HTTPStatus.FORBIDDEN)
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                return self._json({"error": "Content-Type must be application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            length = int(self.headers.get("Content-Length", 0))
            if length < 0 or length > MAX_BODY:
                return self._json({"error": "request body too large (max 4 MiB)"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("JSON body must be an object")
            if not has_api_key():
                return self._json({"error": "server has no TYPESAFE_API_KEY; offline replay only"}, HTTPStatus.SERVICE_UNAVAILABLE)
            if not LIVE_SEMAPHORE.acquire(blocking=False):
                return self._json({"error": "too many concurrent live requests"}, HTTPStatus.TOO_MANY_REQUESTS)
            try:
                if norm == "/api/dna":
                    return self._json(self._dna(body))
                if norm == "/api/verify":
                    return self._json(self._verify(body))
                return self._json({"error": f"unknown endpoint {norm}"}, HTTPStatus.NOT_FOUND)
            finally:
                LIVE_SEMAPHORE.release()
        except (ValueError, KeyError, TypeError, binascii.Error, OSError) as e:
            return self._json({"error": f"bad request: {e}"}, HTTPStatus.BAD_REQUEST)
        except JevError as e:
            return self._json({"error": str(e)}, HTTPStatus.BAD_GATEWAY)

    def _dna(self, body: dict) -> dict:
        if "text" in body:
            if not isinstance(body["text"], str):
                raise ValueError("text must be a string")
            text = body["text"].strip()[:MAX_TEXT]
            if not text:
                raise ValueError("text is empty")
            resp = _ask(dna_request_text(text))
        else:
            resp = _ask(dna_request_image(_decode_png(body["image_png_b64"])))
        return {"dna": [round(v, 3) for v in parse_dna(resp.answers)], "usage": resp.usage()}

    def _verify(self, body: dict) -> dict:
        if Handler._seg is None:
            Handler._seg = segment(ASSETS / "challenge.jpg")
        raw_cands = body.get("candidates")
        if not isinstance(raw_cands, list) or not raw_cands:
            raise ValueError("candidates must be a non-empty list of glyph ids")
        ids: list[int] = []
        seen: set[int] = set()
        n_glyphs = len(Handler._seg.glyphs)
        for c in raw_cands[:8]:
            if isinstance(c, bool) or not isinstance(c, int):
                raise ValueError(f"invalid glyph id: {c!r}")
            if not (0 <= c < n_glyphs):
                raise ValueError(f"glyph id out of range: {c}")
            if c in seen:
                raise ValueError(f"duplicate glyph id: {c}")
            seen.add(c)
            ids.append(c)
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
