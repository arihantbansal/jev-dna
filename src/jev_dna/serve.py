"""Zero-dependency HTTP server for the built web app (web/dist/).

Only files inside web/dist/ are served, so the repo (.git, .env, data/cache/) is unreachable by
construction. With TYPESAFE_API_KEY set, same-origin POST /api/dna and /api/verify make live Jev
calls; without it the web app replays the recorded traces it was built with.
"""

from __future__ import annotations

import base64
import binascii
import functools
import json
import posixpath
import threading
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import ASSETS, REPO_ROOT
from .client import JevError, ask_once, dna_request_image, dna_request_text, has_api_key, parse_dna
from .search import verdict, verify_request
from .segment import Segmentation, jev_png, segment

DIST = REPO_ROOT / "web" / "dist"
MAX_BODY = 4 * 1024 * 1024
MAX_TEXT = 500
MAX_CANDIDATES = 8
LIVE_SEMAPHORE = threading.Semaphore(4)


def _decode_png(b64: str) -> bytes:
    """A base64 PNG (optionally a data: URL) -> a PNG sized for Jev."""
    if not isinstance(b64, str) or not b64:
        raise ValueError("image_png_b64 must be a non-empty string")
    if "," in b64[:64]:
        b64 = b64.split(",", 1)[1]
    return jev_png(base64.b64decode(b64, validate=True))


def _norm_path(raw_path: str) -> str | None:
    path = unquote(urlsplit(raw_path).path)
    if "\x00" in path:
        return None
    return posixpath.normpath(path)


def public_file(raw_path: str, root: Path = DIST) -> str | None:
    """The URL path to serve for a request, or None unless it names a regular, non-hidden file inside root."""
    norm = _norm_path(raw_path)
    if norm is None:
        return None
    rel = norm.lstrip("/") or "index.html"
    if any(part.startswith(".") for part in rel.split("/")):
        return None
    root_res = root.resolve()
    try:
        target = (root / rel).resolve()
        if target.is_dir() and target.is_relative_to(root_res):
            target = (target / "index.html").resolve()
            rel = rel.rstrip("/") + "/index.html"
        if not target.is_file() or not target.is_relative_to(root_res):
            return None
    except ValueError:
        return None
    return "/" + rel


LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _valid_host(host_header: str | None) -> bool:
    if not host_header:
        return False
    parsed = urlsplit(f"http://{host_header}")
    return parsed.hostname in LOCAL_HOSTS


def _same_origin(origin_or_ref: str | None, host_header: str | None) -> bool:
    if not origin_or_ref:
        return True
    if not host_header:
        return False
    parsed = urlsplit(origin_or_ref)
    return parsed.scheme == "http" and parsed.netloc == host_header


@functools.cache
def _wall() -> Segmentation:
    return segment(ASSETS / "challenge.jpg")


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quieter: one line per API call only
        if self.path.startswith("/api/"):
            super().log_message(fmt, *args)

    def _static(self) -> bool:
        """Point self.path at a public file and return True, or send 404 and return False."""
        path = public_file(self.path, Path(self.directory))
        if path is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return False
        self.path = path
        return True

    def do_HEAD(self):
        if self._static():
            super().do_HEAD()

    def do_GET(self):
        if _norm_path(self.path) == "/api/status":
            return self._json({"live": has_api_key()})
        if self._static():
            super().do_GET()

    def do_POST(self):
        norm = _norm_path(self.path)
        if norm is None:
            return self._json({"error": "invalid request path"}, HTTPStatus.BAD_REQUEST)
        try:
            host = self.headers.get("Host")
            if not _valid_host(host):
                return self._json({"error": "invalid Host header"}, HTTPStatus.FORBIDDEN)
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
            resp = ask_once(dna_request_text(text))
        else:
            resp = ask_once(dna_request_image(_decode_png(body["image_png_b64"])))
        return {"dna": [round(v, 3) for v in parse_dna(resp.answers)], "usage": resp.usage()}

    def _verify(self, body: dict) -> dict:
        wall = _wall()
        ids = body.get("candidates")
        if not isinstance(ids, list) or not 0 < len(ids) <= MAX_CANDIDATES:
            raise ValueError(f"candidates must be a list of 1-{MAX_CANDIDATES} glyph ids")
        if any(isinstance(c, bool) or not isinstance(c, int) or not 0 <= c < len(wall.glyphs) for c in ids):
            raise ValueError(f"glyph ids must be integers in [0, {len(wall.glyphs)})")
        if len(set(ids)) != len(ids):
            raise ValueError("glyph ids must be unique")
        ref = _decode_png(body["image_png_b64"]) if "image_png_b64" in body else (ASSETS / "typesafe_logo.png").read_bytes()
        resp = ask_once(verify_request(ref, [wall.glyph_png_for_jev(i) for i in ids]))
        return {"candidates": ids, **verdict(resp.answers, ids), "usage": resp.usage()}

    def _json(self, obj, status=HTTPStatus.OK):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    if not (DIST / "index.html").is_file():
        raise SystemExit("web/dist/ has not been built yet. Build it once with:\n  cd web && pnpm install && pnpm build")
    httpd = ThreadingHTTPServer((host, port), functools.partial(Handler, directory=str(DIST)))
    mode = "LIVE (TYPESAFE_API_KEY set)" if has_api_key() else "OFFLINE replay (no TYPESAFE_API_KEY)"
    print(f"JevDNA on http://{host}:{port}/  [{mode}]  Ctrl-C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
