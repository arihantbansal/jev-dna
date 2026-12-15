import math

import numpy as np
import pytest

from jev_dna.search import EPS, log_likelihood, rank


def test_log_likelihood_matches_formula():
    q = np.array([0.9, 0.2, 0.5])
    dna = np.array([[0.8, 0.1, 0.3], [0.1, 0.9, 0.99]])
    expected = [sum(math.log(qj * pj + (1 - qj) * (1 - pj)) for qj, pj in zip(q, np.clip(row, EPS, 1 - EPS)))
                for row in dna]
    assert log_likelihood(q, dna) == pytest.approx(expected)


def test_probability_floor_prevents_single_trait_veto():
    q = np.array([1.0, 1.0, 1.0])
    dna = np.array([[0.0, 1.0, 1.0]])
    assert np.isfinite(log_likelihood(q, dna)).all()


def test_each_distinct_glyph_retrieves_itself_first():
    rng = np.random.default_rng(1)
    dna = (rng.random((200, 16)) > 0.5) * 0.9 + 0.05
    for i in range(0, 200, 17):
        assert rank(dna[i], dna).rank_of(i) == 1


def test_ranking_margin_and_posterior():
    dna = np.array([[0.9] * 4, [0.6] * 4, [0.1] * 4])
    r = rank(np.array([0.9] * 4), dna)
    assert list(r.order) == [0, 1, 2]
    assert r.margin() == pytest.approx(r.scores[0] - r.scores[1])
    assert r.posterior().sum() == pytest.approx(1.0)
    assert r.top(2)[0]["id"] == 0


def test_exclude_removes_glyph_from_ranking():
    dna = np.array([[0.9] * 4, [0.6] * 4, [0.1] * 4])
    r = rank(np.array([0.9] * 4), dna, exclude={0})
    assert list(r.order) == [1, 2]
