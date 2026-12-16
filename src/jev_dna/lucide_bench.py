"""Independent generalization benchmark: 150 public Lucide icons (ISC license).

Uses the exact same frozen 16 visual traits (`traits.py`), batching (`indexer.score_items`),
ranking (`search.rank`), and Choice+Noul verifier (`search.verify_request`) with zero
color-mask segmentation and zero prompt tuning.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import DATA
from .atlas import atlas
from .client import JevClient, dna_request_image, dna_request_text, parse_dna, req_fingerprint
from .indexer import BATCH, SPRITE_CELL, _collection_fingerprint, score_items
from .search import Index, rank, verdict, verify_request
from .traits import TRAITS

LUCIDE_DIR = DATA / "lucide"

# 15 blind text queries written from standard Lucide icon concepts (icons[i * 10], seed=42),
# without seeing indexed DNA or naming the 16 trait prompts.
TEXT_QUERIES: dict[str, str] = {
    "activity": "a zigzag heartbeat pulse line inside a horizontal graph",
    "blend": "two overlapping circles forming a Venn diagram",
    "camera": "a compact photographic camera with a circular lens in the center and a small rectangular viewfinder bump on top",
    "component": "four small diamonds arranged symmetrically in a cross pattern",
    "drill": "a handheld power drill with a handle and pointed bit",
    "frame": "a square crop frame with four intersecting straight lines extending past the corners",
    "grid": "a symmetric square grid divided into equal small square cells",
    "joystick": "an arcade joystick with a round knob on a vertical stick over a rectangular base",
    "loader": "short straight spokes arranged radially in a circle like a loading spinner",
    "octagon": "a clean empty eight-sided octagon outline",
    "play": "a simple right-pointing triangle play button outline",
    "scale": "a balanced justice scale with a central vertical post and two hanging pans",
    "soup": "a bowl of hot soup with curved wavy steam lines rising above it",
    "turtle": "a side-view outline of a turtle with a rounded shell, head, and short legs",
    "volume": "a speaker horn icon pointing left",
}


def rank_manhattan(query: np.ndarray, dna: np.ndarray) -> np.ndarray:
    """Rank icon indices by negative L1 distance (-sum |q - p|), best first."""
    q = np.asarray(query, dtype=float)
    scores = -np.abs(dna - q).sum(axis=1)
    return np.argsort(-scores, kind="stable")


def _rank_pos(order: np.ndarray, target_id: int) -> int:
    return int(np.flatnonzero(order == target_id)[0]) + 1


def _metrics(ranks: list[int]) -> dict:
    arr = np.array(ranks, dtype=float)
    return {
        "n": len(ranks),
        "top1": int((arr == 1).sum()),
        "top5": int((arr <= 5).sum()),
        "top10": int((arr <= 10).sum()),
        "median_rank": float(np.median(arr)),
        "mrr": round(float((1.0 / arr).mean()), 4),
    }


def _build_sprite_sheet(png_paths: list[Path], cols: int = 15, cell: int = SPRITE_CELL) -> Image.Image:
    rows = (len(png_paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell), (0, 0, 0))
    for i, path in enumerate(png_paths):
        tile = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        sheet.paste(tile, ((i % cols) * cell, (i // cols) * cell))
    return sheet


async def _run_benchmark(png_root: Path, cache_dir: Path, concurrency: int = 10, log=print) -> dict:
    manifest = json.loads((png_root / "manifest.json").read_text())
    icons: list[str] = manifest["icons"]
    text_targets: list[str] = manifest["text_targets"]
    ref_targets: list[str] = manifest["ref_targets"]
    absent_targets: list[str] = manifest["absent"]

    icon_paths = [png_root / "icons" / f"{name}.png" for name in icons]
    icon_bytes = [p.read_bytes() for p in icon_paths]
    hasher = hashlib.sha256()
    for name, raw in zip(icons, icon_bytes):
        hasher.update(name.encode())
        hasher.update(hashlib.sha256(raw).digest())
    source_hash = hasher.hexdigest()
    fp = _collection_fingerprint(source_hash)

    records = await score_items(lambda i: icon_bytes[i], len(icons), cache_dir / "index", fp, BATCH, concurrency, log=log)

    dna_map: dict[int, list[float]] = {}
    for rec in records:
        for gid, vec in zip(rec["ids"], rec["dna"]):
            dna_map[gid] = vec
    dna = np.array([dna_map[i] for i in range(len(icons))], dtype=float)
    index_usage = [r["usage"] for r in records]

    cols, cell, pad = 15, 96, 12
    step = cell + pad
    grid_w, grid_h = cols * step + pad, ((len(icons) + cols - 1) // cols) * step + pad
    LUCIDE_DIR.mkdir(parents=True, exist_ok=True)
    sheet = _build_sprite_sheet(icon_paths, cols=cols, cell=SPRITE_CELL)
    sheet.save(LUCIDE_DIR / "sprites.png", format="PNG", optimize=True)

    index_obj = {
        "meta": {
            "collection": "lucide-static",
            "license": "ISC",
            "selection": "random.Random(42).sample(sorted(single_word_lucide_icons), 150)",
            "model": index_usage[0]["model"],
            "image_size": [grid_w, grid_h],
            "traits": [{"key": t.key, "label": t.label, "question": t.question} for t in TRAITS],
            "indexing": {
                "requests": len(index_usage),
                "glyphs_per_request": max(len(r["ids"]) for r in records),
                "questions": sum(u["questions"] for u in index_usage),
                "input_tokens": sum(u["input_tokens"] for u in index_usage),
                "output_tokens": sum(u["output_tokens"] for u in index_usage),
                "cost_usd": round(sum(u["cost_usd"] for u in index_usage), 5),
                "mean_latency_s": round(sum(u["latency_s"] for u in index_usage) / len(index_usage), 3),
            },
            "sprites": {"path": "data/lucide/sprites.png", "cell": SPRITE_CELL, "cols": cols},
        },
        "glyphs": [
            {
                "id": i,
                "name": name,
                "bbox": [pad + (i % cols) * step, pad + (i // cols) * step, cell, cell],
                "dna": [round(v, 3) for v in dna_map[i]],
            }
            for i, name in enumerate(icons)
        ],
    }
    (LUCIDE_DIR / "dna_index.json").write_text(json.dumps(index_obj, separators=(",", ":")))
    (LUCIDE_DIR / "atlas.json").write_text(
        json.dumps(atlas(dna, [t.label for t in TRAITS]), separators=(",", ":"))
    )

    name_to_id = {name: i for i, name in enumerate(icons)}
    q_cache = cache_dir / "queries"
    q_cache.mkdir(parents=True, exist_ok=True)

    async with JevClient(concurrency=concurrency) as jev:
        async def cached_ask(key: str, req) -> dict:
            p = q_cache / f"{key}.json"
            fp = req_fingerprint(req)
            if p.exists():
                cached = json.loads(p.read_text())
                if cached.get("fingerprint") == fp:
                    return cached
            resp = await jev.ask(req)
            rec = {"fingerprint": fp, "answers": resp.answers, "usage": resp.usage()}
            p.write_text(json.dumps(rec))
            return rec

        text_recs = await asyncio.gather(*(cached_ask(f"text_{name}", dna_request_text(TEXT_QUERIES[name])) for name in text_targets))
        ref_bytes = {name: (png_root / "refs" / f"{name}.png").read_bytes() for name in ref_targets}
        ref_recs = await asyncio.gather(*(cached_ask(f"ref_{name}", dna_request_image(ref_bytes[name])) for name in ref_targets))
        abs_bytes = {name: (png_root / "absent" / f"{name}.png").read_bytes() for name in absent_targets}
        abs_recs = await asyncio.gather(*(cached_ask(f"abs_{name}", dna_request_image(abs_bytes[name])) for name in absent_targets))

        # Run Choice+Noul verification over top-5 for both cross-style present refs and absent holdouts
        present_ver_jobs = []
        present_top5s = []
        for name, rec in zip(ref_targets, ref_recs):
            q = np.array(parse_dna(rec["answers"]))
            top5 = [int(i) for i in rank(q, dna).order[:5]]
            present_top5s.append(top5)
            present_ver_jobs.append(cached_ask(f"verify_ref_{name}", verify_request(ref_bytes[name], [icon_bytes[i] for i in top5])))

        absent_ver_jobs = []
        absent_top5s = []
        for name, rec in zip(absent_targets, abs_recs):
            q = np.array(parse_dna(rec["answers"]))
            top5 = [int(i) for i in rank(q, dna).order[:5]]
            absent_top5s.append(top5)
            absent_ver_jobs.append(cached_ask(f"verify_abs_{name}", verify_request(abs_bytes[name], [icon_bytes[i] for i in top5])))

        present_vers = await asyncio.gather(*present_ver_jobs)
        absent_vers = await asyncio.gather(*absent_ver_jobs)

    text_rows = []
    for name, rec in zip(text_targets, text_recs):
        q = parse_dna(rec["answers"])
        tid = name_to_id[name]
        r_ag = rank(np.array(q), dna)
        ord_l1 = rank_manhattan(np.array(q), dna)
        text_rows.append({
            "target": name,
            "target_id": tid,
            "query": TEXT_QUERIES[name],
            "dna": [round(v, 3) for v in q],
            "rank_agreement": r_ag.rank_of(tid),
            "rank_manhattan": _rank_pos(ord_l1, tid),
            "top5": [{"id": row["id"], "name": icons[row["id"]], "posterior": row["posterior"]} for row in r_ag.top(5)],
            "usage": rec["usage"],
        })

    ref_rows = []
    for name, rec, top5, vrec in zip(ref_targets, ref_recs, present_top5s, present_vers):
        q = parse_dna(rec["answers"])
        tid = name_to_id[name]
        r_ag = rank(np.array(q), dna)
        ord_l1 = rank_manhattan(np.array(q), dna)
        v = verdict(vrec["answers"], top5)
        ref_rows.append({
            "target": name,
            "target_id": tid,
            "style": "inverted dark-on-light, 1.4x stroke",
            "dna": [round(v_, 3) for v_ in q],
            "rank_agreement": r_ag.rank_of(tid),
            "rank_manhattan": _rank_pos(ord_l1, tid),
            "top5": [{"id": row["id"], "name": icons[row["id"]], "posterior": row["posterior"]} for row in r_ag.top(5)],
            "verification": {"candidates": top5, "candidate_names": [icons[i] for i in top5], **v, "usage": vrec["usage"]},
            "usage": rec["usage"],
        })

    absent_rows = []
    for name, rec, top5, vrec in zip(absent_targets, abs_recs, absent_top5s, absent_vers):
        q = parse_dna(rec["answers"])
        v = verdict(vrec["answers"], top5)
        absent_rows.append({
            "target": name,
            "dna": [round(v_, 3) for v_ in q],
            "verification": {"candidates": top5, "candidate_names": [icons[i] for i in top5], **v, "usage": vrec["usage"]},
            "usage": rec["usage"],
        })

    all_query_usages = (
        [r["usage"] for r in text_rows]
        + [r["usage"] for r in ref_rows]
        + [r["verification"]["usage"] for r in ref_rows]
        + [r["usage"] for r in absent_rows]
        + [r["verification"]["usage"] for r in absent_rows]
    )
    bench = {
        "summary": {
            "collection_size": len(icons),
            "text_agreement": _metrics([r["rank_agreement"] for r in text_rows]),
            "text_manhattan": _metrics([r["rank_manhattan"] for r in text_rows]),
            "ref_agreement": _metrics([r["rank_agreement"] for r in ref_rows]),
            "ref_manhattan": _metrics([r["rank_manhattan"] for r in ref_rows]),
            "ref_verified_correct": sum(1 for r in ref_rows if r["verification"]["accepted_glyph"] == r["target_id"]),
            "ref_verified_total": len(ref_rows),
            "absent_abstained": sum(1 for r in absent_rows if r["verification"]["abstained"]),
            "absent_total": len(absent_rows),
            "query_usage": {
                "requests": len(all_query_usages),
                "input_tokens": sum(u["input_tokens"] for u in all_query_usages),
                "cost_usd": round(sum(u["cost_usd"] for u in all_query_usages), 5),
            },
        },
        "text": text_rows,
        "reference": ref_rows,
        "absent": absent_rows,
    }
    (LUCIDE_DIR / "benchmark.json").write_text(json.dumps(bench, separators=(",", ":")))
    log("Lucide benchmark summary:", json.dumps(bench["summary"], indent=2))
    return bench


def run(png_root: Path, cache_dir: Path | None = None, concurrency: int = 10) -> dict:
    return asyncio.run(_run_benchmark(png_root, cache_dir or (DATA / "cache" / "lucide"), concurrency))
