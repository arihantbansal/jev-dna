import json

import numpy as np
import pytest

from jev_dna import ASSETS, DATA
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
