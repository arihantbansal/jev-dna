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
        raw = json.loads((DATA / "cache" / f"demo_verify_{name}.json").read_text()) if (DATA / "cache").exists() else None
        if raw is None:
            pytest.skip("raw cache not present (gitignored)")
        assert verdict(raw["answers"], TRACES["verification"][name]["candidates"])["abstained"] == \
            TRACES["verification"][name]["abstained"]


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
