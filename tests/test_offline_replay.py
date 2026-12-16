import itertools
import json

import numpy as np
import pytest

from jev_dna import ASSETS, DATA
from jev_dna.lucide_bench import LUCIDE_DIR, rank_manhattan
from jev_dna.search import Index, play, rank, verdict
from jev_dna.segment import glyph_at, segment

TRACES = json.loads((DATA / "demo_traces.json").read_text())


@pytest.fixture(scope="module")
def idx():
    return Index.load(DATA / "dna_index.json")


def test_wall_matches_index_and_locates_logo(idx):
    wall = segment(ASSETS / "challenge.jpg")
    assert len(wall.glyphs) == 1458
    assert glyph_at(wall, 1186, 614) == 948
    assert idx.bboxes.tolist() == [g.bbox() for g in wall.glyphs]
    assert ((0 <= idx.dna) & (idx.dna <= 1)).all()


def test_recorded_searches_reproduce_from_index(idx):
    for trace in [TRACES["logo"], *TRACES["text"].values(), *TRACES["doodles"].values()]:
        result = rank(trace["dna"], idx.dna)
        assert result.top(12) == trace["top"]
        assert result.rank_of(948) == trace["rank_of_true_glyph"]


def test_logo_wins_across_modalities_without_six_geometry_traits(idx):
    keys = [t["key"] for t in idx.meta["traits"]]
    drop = [keys.index(key) for key in (
        "is_3d_isometric", "taller_than_wide", "wireframe_hollow",
        "interlocking_stacked", "letter_like", "multiple_windows",
    )]
    for trace in (TRACES["logo"], TRACES["text"]["typesafe"], TRACES["doodles"]["iso_s"]):
        assert trace["rank_of_true_glyph"] == 1
        query = np.array(trace["dna"])
        query[drop] = 0.5
        result = rank(query, idx.dna)
        assert result.rank_of(948) == 1
        assert result.margin() > 0.20


def test_recorded_akinator_games_reproduce_from_index(idx):
    games = TRACES["akinator"]
    assert play(idx.dna, np.array(TRACES["logo"]["dna"]), 948) == games["logo_witness"]
    assert play(idx.dna, idx.dna[948], 948) == games["glyph_948_witness"]


def test_recorded_verifier_abstains_only_after_target_removal(idx):
    for name, exclude, expected in (("with_target", set(), 948), ("target_removed", {948}, None)):
        rec = TRACES["verification"][name]
        ranking = rank(TRACES["logo"]["dna"], idx.dna, exclude=exclude)
        assert ranking.order[:5].tolist() == rec["candidates"]
        answers = {
            "pick": {"choice": rec["choice"], "probabilities": rec["choice_probabilities"]},
            **{f"same.c{k}": {"noul": v} for k, v in enumerate(rec["same_design_nouls"])},
        }
        result = verdict(answers, rec["candidates"])
        assert result["accepted_glyph"] == rec["accepted_glyph"] == expected
        assert result["abstained"] == rec["abstained"] == (expected is None)


def test_exhaustive_8008_six_trait_ablations_preserve_logo_ranking(idx):
    p = np.clip(idx.dna, 0.02, 0.98)
    neutral = np.log(0.5)
    expected = {"logo": (7876, 8008), "text": (7323, 7996), "sketch": (8008, 8008)}
    queries = {"logo": TRACES["logo"]["dna"], "text": TRACES["text"]["typesafe"]["dna"], "sketch": TRACES["doodles"]["iso_s"]["dna"]}
    for name, q_list in queries.items():
        q = np.clip(np.array(q_list, float), 0.02, 0.98)
        contrib = np.log(q * p + (1 - q) * (1 - p))
        base = contrib.sum(axis=1)
        top1 = top5 = 0
        for drop in itertools.combinations(range(16), 6):
            s = base - contrib[:, drop].sum(axis=1) + 6 * neutral
            r = int((s > s[948]).sum()) + 1
            if r == 1 and int((s == s[948]).sum()) == 1:
                top1 += 1
            if r <= 5:
                top5 += 1
        assert (top1, top5) == expected[name], name


def test_lucide_150_icon_benchmark_reproduces_offline():
    idx = Index.load(LUCIDE_DIR / "dna_index.json")
    bench = json.loads((LUCIDE_DIR / "benchmark.json").read_text())
    assert len(idx) == 150
    for row in bench["text"] + bench["reference"]:
        q = np.array(row["dna"], float)
        assert rank(q, idx.dna).rank_of(row["target_id"]) == row["rank_agreement"]
        assert int(np.flatnonzero(rank_manhattan(q, idx.dna) == row["target_id"])[0]) + 1 == row["rank_manhattan"]
    for row in bench["absent"]:
        v = row["verification"]
        answers = {
            "pick": {"choice": v["choice"], "probabilities": v["choice_probabilities"]},
            **{f"same.c{k}": {"noul": val} for k, val in enumerate(v["same_design_nouls"])},
        }
        res = verdict(answers, v["candidates"])
        assert res["abstained"] is True
