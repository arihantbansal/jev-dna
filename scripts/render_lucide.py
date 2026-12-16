"""Deterministically download lucide-static@1.93.0 and render the 150-icon benchmark PNGs.

Sampling:
  - Single-word icons only (`"-" not in name`), sorted alphabetically (593 icons in 1.93.0).
  - 150 indexed icons: `random.Random(42).sample(single, 150)`, sorted.
  - 15 text targets: `icons[i * 10]` for i in 0..14.
  - 5 cross-style reference targets: `icons[5 + i * 30]` for i in 0..4 (inverted dark-on-light, 1.4x stroke).
  - 3 absent holdout targets: `random.Random(43).sample(remaining, 3)`, sorted (inverted dark-on-light, 1.4x stroke).

Usage:
  uv run python scripts/render_lucide.py --out data/cache/lucide_pngs --chrome /path/to/chrome
"""

from __future__ import annotations

import argparse
import base64
import http.server
import io
import json
import random
import shutil
import socketserver
import subprocess
import tarfile
import tempfile
import threading
import urllib.request
from pathlib import Path

LUCIDE_VERSION = "1.93.0"
TARBALL_URL = f"https://registry.npmjs.org/lucide-static/-/lucide-static-{LUCIDE_VERSION}.tgz"


def _find_chrome(explicit: str | None) -> str:
    if explicit:
        return explicit
    for cand in (
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        if cand and Path(cand).exists():
            return cand
    raise SystemExit("Chrome/Chromium executable not found; pass --chrome /path/to/chrome")


def render_all(out_dir: Path, chrome: str) -> Path:
    (out_dir / "icons").mkdir(parents=True, exist_ok=True)
    (out_dir / "refs").mkdir(parents=True, exist_ok=True)
    (out_dir / "absent").mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with urllib.request.urlopen(TARBALL_URL, timeout=30) as resp:
            raw = resp.read()
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            tf.extractall(tmp_path, filter="data")
        svg_dir = tmp_path / "package" / "icons"
        svgs = sorted(p.stem for p in svg_dir.glob("*.svg"))
        single = [s for s in svgs if "-" not in s]
        icons = sorted(random.Random(42).sample(single, 150))
        remaining = [s for s in single if s not in set(icons)]
        absent = sorted(random.Random(43).sample(remaining, 3))
        text_targets = [icons[i * 10] for i in range(15)]
        ref_targets = [icons[5 + i * 30] for i in range(5)]

        manifest = {
            "lucide_static_version": LUCIDE_VERSION,
            "icons": icons,
            "text_targets": text_targets,
            "ref_targets": ref_targets,
            "absent": absent,
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

        jobs = [
            {"kind": "icons", "name": name, "svg": (svg_dir / f"{name}.svg").read_text(), "bg": "#000000", "fg": "#ffffff", "sw": "2"}
            for name in icons
        ] + [
            {"kind": "refs", "name": name, "svg": (svg_dir / f"{name}.svg").read_text(), "bg": "#f4f4f6", "fg": "#111111", "sw": "2.8"}
            for name in ref_targets
        ] + [
            {"kind": "absent", "name": name, "svg": (svg_dir / f"{name}.svg").read_text(), "bg": "#f4f4f6", "fg": "#111111", "sw": "2.8"}
            for name in absent
        ]

    done_evt = threading.Event()
    err: list[str] = []
    html = """<!doctype html><meta charset="utf-8"><script>
    (async () => {
      try {
        const jobs = await (await fetch('/jobs.json')).json();
        const c = document.createElement('canvas'); c.width = 280; c.height = 280;
        const ctx = c.getContext('2d');
        const results = [];
        for (const j of jobs) {
          const svg = j.svg
            .replace(/stroke="currentColor"/g, `stroke="${j.fg}"`)
            .replace(/stroke-width="2"/g, `stroke-width="${j.sw}"`);
          const img = new Image();
          await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg); });
          ctx.fillStyle = j.bg; ctx.fillRect(0, 0, 280, 280);
          ctx.drawImage(img, 40, 40, 200, 200);
          results.push({ kind: j.kind, name: j.name, b64: c.toDataURL('image/png').split(',')[1] });
        }
        await fetch('/done', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(results) });
      } catch (e) {
        await fetch('/err', { method: 'POST', body: String(e) });
      }
    })();
    </script>"""

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if self.path == "/":
                b = html.encode()
                self.send_response(200); self.send_header("Content-Type", "text/html"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            elif self.path == "/jobs.json":
                b = json.dumps(jobs).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            else:
                self.send_response(404); self.end_headers()
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/err":
                err.append(raw.decode())
            else:
                for it in json.loads(raw):
                    (out_dir / it["kind"] / f"{it['name']}.png").write_bytes(base64.b64decode(it["b64"]))
            self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
            done_evt.set()

    srv = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    proc = subprocess.Popen([chrome, "--headless=new", "--disable-gpu", "--remote-debugging-port=0", f"http://127.0.0.1:{port}/"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not done_evt.wait(45):
            raise RuntimeError("Timed out rasterizing Lucide SVGs")
    finally:
        proc.terminate()
        proc.wait(5)
        srv.shutdown()
    if err:
        raise RuntimeError(err[0])
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/cache/lucide_pngs"))
    ap.add_argument("--chrome", default=None)
    args = ap.parse_args()
    out = render_all(args.out, _find_chrome(args.chrome))
    print(f"Rendered 158 Lucide v{LUCIDE_VERSION} PNGs → {out}")


if __name__ == "__main__":
    main()
