"""Integrity of the committed live recordings that the web app replays offline."""

import json
import re

import numpy as np
import pytest

from jev_dna import DATA, REPO_ROOT
from jev_dna.search import Index, play, rank, verdict
from jev_dna.traits import N_TRAITS

TRACES = json.loads((DATA / "demo_traces.json").read_text())


@pytest.fixture(scope="module")
def idx():
    return Index.load(DATA / "dna_index.json")


def test_index_shape_and_ranges(idx, seg):
    assert idx.dna.shape == (1458, N_TRAITS)
    assert ((idx.dna >= 0) & (idx.dna <= 1)).all()
    assert [list(b) for b in idx.bboxes] == [g.bbox() for g in seg.glyphs]
    assert idx.meta["indexing"]["questions"] == 1458 * N_TRAITS


def test_recorded_search_results_reproduce_from_index(idx):
    for t in [TRACES["logo"], *TRACES["text"].values(), *TRACES["doodles"].values()]:
        r = rank(np.array(t["dna"]), idx.dna)
        assert [x["id"] for x in t["top"]] == [int(i) for i in r.order[:12]]
        assert t["rank_of_true_glyph"] == r.rank_of(948)


def test_logo_decoupled_and_text_queries_rank_true_glyph_first():
    assert TRACES["logo"]["rank_of_true_glyph"] == 1
    assert TRACES["text"]["typesafe"]["rank_of_true_glyph"] == 1


def test_recorded_verification_accepts_then_abstains():
    v = TRACES["verification"]
    assert 948 in v["with_target"]["candidates"] and 948 not in v["target_removed"]["candidates"]
    assert v["with_target"]["accepted_glyph"] == 948
    assert v["target_removed"]["abstained"]


def test_verdicts_recompute_from_recorded_answers():
    for name in ("with_target", "target_removed"):
        rec = TRACES["verification"][name]
        answers = {
            "pick": {
                "choice": rec["choice"],
                "probabilities": rec["choice_probabilities"],
                "confidence": rec.get("choice_confidence"),
            },
            **{f"same.c{k}": {"noul": v} for k, v in enumerate(rec["same_design_nouls"])},
        }
        recomputed = verdict(answers, rec["candidates"])
        assert recomputed["abstained"] == rec["abstained"]
        assert recomputed["accepted_glyph"] == rec["accepted_glyph"]


def test_six_trait_ablation_still_ranks_true_glyph_first(idx):
    # Neutralize the six traits closest to the logo's geometry and verify all three logo queries still rank #948 #1.
    trait_keys = [t["key"] for t in idx.meta["traits"]]
    drop_keys = {
        "is_3d_isometric",
        "taller_than_wide",
        "wireframe_hollow",
        "interlocking_stacked",
        "letter_like",
        "multiple_windows",
    }
    drop_idx = [i for i, k in enumerate(trait_keys) if k in drop_keys]
    assert len(drop_idx) == 6
    for q_dna in (TRACES["logo"]["dna"], TRACES["text"]["typesafe"]["dna"], TRACES["doodles"]["iso_s"]["dna"]):
        ablated = np.array(q_dna, dtype=float)
        ablated[drop_idx] = 0.5
        r = rank(ablated, idx.dna)
        assert r.rank_of(948) == 1
        assert r.margin() > 0.20


def test_akinator_trace_matches_engine(idx):
    replay = play(idx.dna, np.array(TRACES["logo"]["dna"]), 948)
    assert replay == TRACES["akinator"]["logo_witness"]
    assert replay[-1]["leader"] == TRACES["logo"]["top"][0]["id"]


def test_web_bundle_matches_data_files():
    js = (REPO_ROOT / "web" / "data.js").read_text()
    payload = json.loads(js[js.index("=") + 1: js.rstrip().rindex(";")])
    assert payload["index"] == json.loads((DATA / "dna_index.json").read_text())
    assert payload["traces"] == TRACES
    assert len(payload["atlas"]["tsne"]) == 1458


def test_solver_modules_never_mention_ground_truth():
    for mod in ("segment", "traits", "client", "indexer", "search", "atlas", "serve"):
        src = (REPO_ROOT / "src" / "jev_dna" / f"{mod}.py").read_text()
        assert not re.search(r"\b(948|1186|614)\b", src), f"{mod}.py references the ground-truth glyph"
