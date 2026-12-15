"""Record the live demo traces the web app replays offline (data/demo_traces.json).

Every live response is cached under data/cache/, so re-running only recomputes analysis.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math

import numpy as np
from PIL import Image, ImageDraw

from . import ASSETS, DATA
from .atlas import atlas
from .client import JevClient, Request, dna_request_image, dna_request_text, parse_dna
from .search import Index, play, rank, verdict, verify_request
from .segment import png_bytes, segment

TRUE_GLYPH = 948  # ground truth for scoring only: never an input to search, ranking or the Akinator

TEXT_QUERIES = {
    "typesafe": "a tall logo made of interlocking three-dimensional isometric boxes that together form a letter S, "
                "drawn as a thin wireframe outline with several window-like openings",
    "flower": "a four-petal flower",
    "donut": "a hollow circular donut ring",
    "cube": "an isometric cube drawn inside a hexagon",
    "star": "a solid five-pointed star",
}

SKETCH_SIDE = 320
SKETCH_COLOR = (255, 32, 140)

# Doodles as strokes in unit coordinates, so the web Sketch Pad can replay them stroke by stroke.
DOODLES: dict[str, dict] = {
    "ring": {"label": "Donut ring", "width": 0.14, "strokes": [
        [[0.5 + 0.3 * np.cos(t), 0.5 + 0.3 * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 48)]]},
    "clover": {"label": "Four-petal flower", "width": 0.1, "strokes": [
        [[cx + 0.13 * np.cos(t), cy + 0.13 * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 32)]
        for cx, cy in ((0.5, 0.3), (0.7, 0.5), (0.5, 0.7), (0.3, 0.5))]},
    "iso_s": {"label": "Isometric S (logo from memory)", "width": 0.045, "strokes": [
        [[0.25, 0.31], [0.5, 0.13], [0.64, 0.22], [0.64, 0.34], [0.76, 0.41], [0.76, 0.69],
         [0.5, 0.87], [0.37, 0.78], [0.37, 0.64], [0.25, 0.56], [0.25, 0.31]],
        [[0.37, 0.4], [0.5, 0.31], [0.64, 0.4], [0.64, 0.55], [0.5, 0.64], [0.37, 0.55], [0.37, 0.4]],
        [[0.5, 0.31], [0.5, 0.46], [0.64, 0.55]], [[0.5, 0.46], [0.37, 0.55]],
        [[0.37, 0.64], [0.5, 0.73], [0.76, 0.56]], [[0.5, 0.73], [0.5, 0.87]]]},
}


def render_doodle(doodle: dict, side: int = SKETCH_SIDE) -> Image.Image:
    img = Image.new("RGB", (side, side), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    w = max(2, int(doodle["width"] * side))
    for stroke in doodle["strokes"]:
        pts = [(x * side, y * side) for x, y in stroke]
        draw.line(pts, fill=SKETCH_COLOR, width=w, joint="curve")
        for x, y in (pts[0], pts[-1]):
            draw.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=SKETCH_COLOR)
    return img


def _req_fingerprint(req: Request) -> str:
    # Canonicalize random per-call asset UUID keys to deterministic content hashes before hashing.
    key_map: dict[str, str] = {}
    canon_assets: dict[str, dict] = {}
    for key, asset in sorted(req.assets.items()):
        digest = hashlib.sha256(json.dumps(asset, sort_keys=True).encode()).hexdigest()[:12]
        cname = f"asset_{digest}"
        key_map[key] = cname
        canon_assets[cname] = asset

    def _canon(obj):
        if isinstance(obj, str):
            out = obj
            for old, new in key_map.items():
                out = out.replace(old, new)
            return out
        if isinstance(obj, list):
            return [_canon(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _canon(v) for k, v in obj.items()}
        return obj

    payload = {"state": _canon(req.state), "questions": _canon(req.questions), "assets": canon_assets}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


async def _cached(jev_factory, name: str, req_fn) -> dict:
    path = DATA / "cache" / f"demo_{name}.json"
    req = req_fn()
    fp = _req_fingerprint(req)
    if path.exists():
        rec = json.loads(path.read_text())
        if "fingerprint" not in rec or rec["fingerprint"] == fp:
            return rec
    jev = await jev_factory()
    resp = await jev.ask(req)
    rec = {"fingerprint": fp, "answers": resp.answers, "usage": resp.usage()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    return rec


def _search_trace(idx: Index, dna: list[float], usage: dict, **extra) -> dict:
    r = rank(np.array(dna), idx.dna)
    return {**extra, "dna": [round(v, 3) for v in dna], "usage": usage, "top": r.top(12),
            "margin_nats": round(r.margin(), 3), "rank_of_true_glyph": r.rank_of(TRUE_GLYPH)}


async def _record(idx: Index) -> dict:
    seg = segment(ASSETS / "challenge.jpg")
    state = {"client": None}

    async def jev():
        if state["client"] is None:
            state["client"] = await JevClient(concurrency=8).__aenter__()
        return state["client"]

    logo_png = (ASSETS / "typesafe_logo.png").read_bytes()
    jobs = {"logo": lambda: dna_request_image(logo_png)}
    jobs |= {f"text_{k}": (lambda t=t: dna_request_text(t)) for k, t in TEXT_QUERIES.items()}
    jobs |= {f"doodle_{k}": (lambda d=d: dna_request_image(png_bytes(render_doodle(d)))) for k, d in DOODLES.items()}
    keys = list(jobs)
    recs = dict(zip(keys, await asyncio.gather(*(_cached(jev, k, jobs[k]) for k in keys))))

    logo_dna = parse_dna(recs["logo"]["answers"])
    with_target = rank(np.array(logo_dna), idx.dna)
    without = rank(np.array(logo_dna), idx.dna, exclude={TRUE_GLYPH})
    k = 5
    pos_ids = [int(i) for i in with_target.order[:k]]
    neg_ids = [int(i) for i in without.order[:k]]

    def vreq(ids):
        return lambda: verify_request(logo_png, [seg.glyph_png_for_jev(i) for i in ids])

    pos, neg = await asyncio.gather(_cached(jev, "verify_with_target", vreq(pos_ids)),
                                    _cached(jev, "verify_target_removed", vreq(neg_ids)))
    if state["client"] is not None:
        await state["client"].__aexit__(None, None, None)

    logo = _search_trace(idx, logo_dna, recs["logo"]["usage"], query="assets/typesafe_logo.png")
    logo["likelihood_ratio_vs_runner_up"] = round(math.exp(logo["margin_nats"]), 2)
    logo["posterior_of_true_glyph"] = round(float(with_target.posterior()[TRUE_GLYPH]), 4)
    return {
        "logo": logo,
        "text": {k: _search_trace(idx, parse_dna(recs[f"text_{k}"]["answers"]), recs[f"text_{k}"]["usage"], query=t)
                 for k, t in TEXT_QUERIES.items()},
        "doodles": {k: _search_trace(idx, parse_dna(recs[f"doodle_{k}"]["answers"]), recs[f"doodle_{k}"]["usage"],
                                     label=d["label"], width=d["width"],
                                     strokes=[[[round(float(x), 3), round(float(y), 3)] for x, y in s] for s in d["strokes"]])
                    for k, d in DOODLES.items()},
        "verification": {
            "with_target": {"candidates": pos_ids, **verdict(pos["answers"], pos_ids), "usage": pos["usage"]},
            "target_removed": {"candidates": neg_ids, **verdict(neg["answers"], neg_ids), "usage": neg["usage"]},
        },
    }


def akinator_stats(idx: Index) -> dict:
    """Offline: every glyph plays the auto-witness game against its own DNA."""
    n = len(idx)
    curves = np.zeros((n, 17))
    final_rank = np.zeros(n, int)
    for g in range(n):
        steps = play(idx.dna, idx.dna[g], g)
        curves[g] = [s["entropy_bits"] for s in steps]
        final_rank[g] = steps[-1]["target_rank"]
    return {
        "mean_entropy_by_step": np.round(curves.mean(0), 3).tolist(),
        "final_top1": round(float((final_rank == 1).mean()), 4),
        "final_top5": round(float((final_rank <= 5).mean()), 4),
        "final_top20": round(float((final_rank <= 20).mean()), 4),
        "median_final_rank": int(np.median(final_rank)),
    }


def record(log=print) -> dict:
    idx = Index.load(DATA / "dna_index.json")
    traces = asyncio.run(_record(idx))
    logo_dna = np.array(traces["logo"]["dna"])
    traces["akinator"] = {
        "logo_witness": play(idx.dna, logo_dna, TRUE_GLYPH),
        "glyph_948_witness": play(idx.dna, idx.dna[TRUE_GLYPH], TRUE_GLYPH),
        "all_glyphs_self_witness": akinator_stats(idx),
    }
    calls = [traces["logo"]["usage"], *(t["usage"] for t in traces["text"].values()),
             *(t["usage"] for t in traces["doodles"].values()),
             *(v["usage"] for v in traces["verification"].values())]
    traces["query_usage"] = {"requests": len(calls), "input_tokens": sum(u["input_tokens"] for u in calls),
                             "cost_usd": round(sum(u["cost_usd"] for u in calls), 6)}
    (DATA / "demo_traces.json").write_text(json.dumps(traces, separators=(",", ":")))
    (DATA / "atlas.json").write_text(json.dumps(atlas(idx.dna, [t["label"] for t in idx.meta["traits"]]), separators=(",", ":")))
    log(f"wrote data/demo_traces.json and data/atlas.json; query usage {traces['query_usage']}")
    return traces
