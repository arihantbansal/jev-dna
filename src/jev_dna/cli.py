"""jev-dna command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import ASSETS, DATA
from .client import ask_once, dna_request_image, dna_request_text, parse_dna
from .search import Akinator, Index, rank
from .traits import TRAITS


def _live_dna(req) -> tuple[list[float], dict]:
    resp = ask_once(req)
    return parse_dna(resp.answers), resp.usage()


def _print_ranking(dna: list[float], usage: dict, k: int) -> None:
    idx = Index.load(DATA / "dna_index.json")
    r = rank(np.array(dna), idx.dna)
    print("DNA:", " ".join(f"{t.key}={v:.2f}" for t, v in zip(TRAITS, dna)))
    print(f"usage: {usage}")
    print(f"margin #1 vs #2: {r.margin():.3f} nats")
    for pos, row in enumerate(r.top(k), 1):
        x, y, w, h = idx.bboxes[row["id"]]
        print(f"{pos:>3}. glyph #{row['id']:<5} at ({x + w // 2},{y + h // 2})  loglik {row['loglik']:.3f}  posterior {row['posterior']:.4f}")


def cmd_segment(a):
    from .segment import glyph_at, segment
    seg = segment(ASSETS / "challenge.jpg")
    print(f"{len(seg.glyphs)} glyphs")
    if a.at:
        x, y = a.at
        print(f"glyph under ({x},{y}): {glyph_at(seg, x, y)}")


def cmd_index(a):
    from .indexer import build
    build(batch=a.batch, concurrency=a.concurrency, limit_batches=1 if a.dry_run else None)


def cmd_demo(_):
    from .demo import record
    record()


def cmd_lucide(a):
    from .lucide_bench import run
    png_dir = Path(a.png_dir)
    if not (png_dir / "manifest.json").exists():
        raise SystemExit(f"Missing {png_dir / 'manifest.json'}. First run:\n  uv run python scripts/render_lucide.py --out {png_dir}")
    run(png_dir, concurrency=a.concurrency)


def cmd_text(a):
    _print_ranking(*_live_dna(dna_request_text(a.description)), a.k)


def cmd_image(a):
    from .segment import jev_png
    _print_ranking(*_live_dna(dna_request_image(jev_png(Path(a.path).read_bytes()))), a.k)


def cmd_akinator(a):
    idx = Index.load(DATA / "dna_index.json")
    if a.interactive:
        witness = None
    elif a.target is not None:
        witness = idx.dna[a.target]
    else:
        witness = np.array(json.loads((DATA / "demo_traces.json").read_text())["logo"]["dna"])
    game = Akinator.start(idx.dna)
    print(f"start: {game.entropy:.2f} bits over {len(idx)} glyphs")
    answers = {"y": 1.0, "py": 0.75, "?": 0.5, "pn": 0.25, "n": 0.0}
    while (nq := game.next_question()) is not None:
        j, ig = nq
        q = TRAITS[j].question.format(x="your icon")
        if witness is None:
            raw = input(f"{q}  [y/py/?/pn/n] (expected gain {ig:.2f} bits) > ").strip().lower()
            val = answers.get(raw, 0.5)
        else:
            val = float(witness[j])
            print(f"Q{len(game.asked) + 1}: {TRAITS[j].label:<18} IG={ig:.3f} bits  witness={val:.2f}", end="  ")
        game.answer(j, val)
        leader, p = game.leader()
        print(f"-> H={game.entropy:.2f} bits, leader #{leader} (p={p:.3f})")


def cmd_serve(a):
    from .serve import serve
    serve(a.host, a.port)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="jev-dna", description=__doc__)
    sub = p.add_subparsers(required=True)
    s = sub.add_parser("segment", help="segment the wall and report glyph count")
    s.add_argument("--at", type=int, nargs=2, metavar=("X", "Y"))
    s.set_defaults(fn=cmd_segment)
    s = sub.add_parser("index", help="live: score every glyph's 16 traits (cached per batch)")
    s.add_argument("--batch", type=int, default=6)
    s.add_argument("--concurrency", type=int, default=12)
    s.add_argument("--dry-run", action="store_true", help="request only the first batch and print its usage")
    s.set_defaults(fn=cmd_index)
    s = sub.add_parser("demo", help="live: record logo/text/sketch/verification traces and the atlas")
    s.set_defaults(fn=cmd_demo)
    s = sub.add_parser("lucide", help="live: index and evaluate the 150-icon Lucide generalization benchmark")
    s.add_argument("--png-dir", default="data/cache/lucide_pngs", help="directory produced by scripts/render_lucide.py")
    s.add_argument("--concurrency", type=int, default=10)
    s.set_defaults(fn=cmd_lucide)
    s = sub.add_parser("text", help="live: search the wall with a plain-English description")
    s.add_argument("description")
    s.add_argument("-k", type=int, default=10)
    s.set_defaults(fn=cmd_text)
    s = sub.add_parser("image", help="live: search the wall with a reference image (decoupled)")
    s.add_argument("path")
    s.add_argument("-k", type=int, default=10)
    s.set_defaults(fn=cmd_image)
    s = sub.add_parser("akinator", help="offline: information-gain twenty questions over the index")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--target", type=int, help="auto-witness answers from this glyph's DNA")
    g.add_argument("--interactive", action="store_true", help="you answer each question")
    s.set_defaults(fn=cmd_akinator)
    s = sub.add_parser("serve", help="serve the built web app in web/dist/ (live queries if TYPESAFE_API_KEY is set)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(fn=cmd_serve)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
