"""Build the JevDNA index: every glyph on the wall -> 16 calibrated noul probabilities.

Each request carries BATCH glyph crops in its state and asks all 16 traits about each one
(BATCH * 16 nouls fan out in a single call). Every completed batch is cached to disk, so an
interrupted run never pays twice for the same batch.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path

from . import ASSETS, DATA
from .client import MODEL, JevClient, dna_request_batch, parse_dna
from .segment import Segmentation, save_sprite_sheet, segment, sprite_sheet
from .traits import STYLE_NOTE, TRAITS
from . import segment as seg_mod

BATCH = 6
SPRITE_CELL = 40


def _index_fingerprint(source_hash: str) -> str:
    payload = {
        "model": MODEL,
        "style": STYLE_NOTE,
        "traits": [(t.key, t.question) for t in TRAITS],
        "seg": (seg_mod.RED_MIN, seg_mod.RED_OVER_GREEN, seg_mod.DILATE, seg_mod.MIN_AREA),
        "source_sha256": source_hash,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def _collection_fingerprint(source_hash: str) -> str:
    payload = {
        "model": MODEL,
        "style": STYLE_NOTE,
        "traits": [(t.key, t.question) for t in TRAITS],
        "source_sha256": source_hash,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


async def _run_batch(jev: JevClient, png_fn, ids: list[int], path: Path, fp: str) -> dict:
    # PNG encoding is CPU-bound: keep it off the event loop so in-flight requests keep flowing
    req = await asyncio.to_thread(lambda: dna_request_batch([png_fn(i) for i in ids]))
    resp = await jev.ask(req)
    rec = {
        "fingerprint": fp,
        "ids": ids,
        "dna": [parse_dna(resp.answers, prefix=f"g{k}.") for k in range(len(ids))],
        "usage": resp.usage(),
    }
    path.write_text(json.dumps(rec))
    return rec


async def score_items(png_fn, count: int, cache_dir: Path, fp: str, batch: int = BATCH,
                      concurrency: int = 12, limit_batches: int | None = None, log=print) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, count, batch))
    if limit_batches is not None:
        starts = starts[:limit_batches]
    done, todo = [], []
    for s in starts:
        ids = list(range(s, min(s + batch, count)))
        path = cache_dir / f"b{batch}_{s:04d}.json"
        if path.exists():
            cached = json.loads(path.read_text())
            if cached.get("ids") == ids and cached.get("fingerprint") == fp:
                done.append(cached)
                continue
        todo.append((ids, path))
    log(f"{len(done)} batches cached, {len(todo)} to request (batch={batch}, concurrency={concurrency})")
    if todo:
        t0 = time.perf_counter()
        async with JevClient(concurrency=concurrency) as jev:
            tasks = [_run_batch(jev, png_fn, ids, path, fp) for ids, path in todo]
            for i, fut in enumerate(asyncio.as_completed(tasks), 1):
                done.append(await fut)
                if i % 20 == 0 or i == len(tasks):
                    log(f"  {i}/{len(tasks)} batches in {time.perf_counter() - t0:.1f}s")
        log(f"wall time for new batches: {time.perf_counter() - t0:.2f}s")
    return sorted(done, key=lambda r: r["ids"][0])


async def score_wall(seg: Segmentation, cache_dir: Path, source_hash: str, batch: int = BATCH, concurrency: int = 12,
                     limit_batches: int | None = None, log=print) -> list[dict]:
    fp = _index_fingerprint(source_hash)
    return await score_items(seg.glyph_png_for_jev, len(seg.glyphs), cache_dir, fp, batch, concurrency, limit_batches, log)


def assemble(seg: Segmentation, records: list[dict]) -> dict:
    dna: dict[int, list[float]] = {}
    for rec in records:
        for gid, vec in zip(rec["ids"], rec["dna"]):
            dna[gid] = vec
    missing = [g.id for g in seg.glyphs if g.id not in dna]
    if missing:
        raise RuntimeError(f"{len(missing)} glyphs have no DNA yet (first: {missing[:5]}); rerun `jev-dna index`.")
    usage = [r["usage"] for r in records]
    h, w = seg.image.shape[:2]
    return {
        "meta": {
            "model": usage[0]["model"],
            "source_image": "assets/challenge.jpg",
            "image_size": [w, h],
            "segmentation": {"red_min": seg_mod.RED_MIN, "red_over_green": seg_mod.RED_OVER_GREEN,
                             "dilate": seg_mod.DILATE, "min_area": seg_mod.MIN_AREA},
            "traits": [{"key": t.key, "label": t.label, "question": t.question} for t in TRAITS],
            "indexing": {
                "requests": len(usage),
                "glyphs_per_request": max(len(r["ids"]) for r in records),
                "questions": sum(u["questions"] for u in usage),
                "input_tokens": sum(u["input_tokens"] for u in usage),
                "output_tokens": sum(u["output_tokens"] for u in usage),
                "cost_usd": round(sum(u["cost_usd"] for u in usage), 5),
                "mean_latency_s": round(sum(u["latency_s"] for u in usage) / len(usage), 3),
            },
            "sprites": {"path": "data/sprites.png", "cell": SPRITE_CELL},
        },
        "glyphs": [
            {"id": g.id, "bbox": g.bbox(), "dna": [round(v, 3) for v in dna[g.id]]} for g in seg.glyphs
        ],
    }


def build(cache_dir: Path | None = None, out: Path | None = None, batch: int = BATCH, concurrency: int = 12,
          limit_batches: int | None = None, log=print) -> dict | None:
    cache_dir = cache_dir or DATA / "cache"
    out = out or DATA / "dna_index.json"
    source = ASSETS / "challenge.jpg"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    seg = segment(source)
    log(f"segmented {len(seg.glyphs)} glyphs")
    records = asyncio.run(score_wall(seg, cache_dir, source_hash, batch, concurrency, limit_batches, log))
    if limit_batches is not None:
        for r in records:
            log(json.dumps(r["usage"]))
        return None
    index = assemble(seg, records)
    sheet, cols = sprite_sheet(seg, SPRITE_CELL)
    index["meta"]["sprites"]["cols"] = cols
    save_sprite_sheet(sheet, DATA / "sprites.png")
    out.write_text(json.dumps(index, separators=(",", ":")))
    log(f"wrote {out} ({out.stat().st_size // 1024} KiB) and data/sprites.png; indexing usage: {index['meta']['indexing']}")
    return index
