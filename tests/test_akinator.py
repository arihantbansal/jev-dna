import math

import numpy as np
import pytest

from jev_dna.search import EPS, Akinator, entropy_bits, expected_info_gain, play, update


def test_uniform_entropy_is_log2_n():
    assert entropy_bits(np.full(1458, 1 / 1458)) == pytest.approx(math.log2(1458))  # 10.51 bits


def test_perfect_split_trait_gains_one_bit_minus_floor_noise():
    n = 64
    dna = np.zeros((n, 1))
    dna[: n // 2, 0] = 1.0
    gain = expected_info_gain(np.full(n, 1 / n), dna)[0]
    # binary channel with crossover EPS: 1 - H2(EPS)
    h2 = -(EPS * math.log2(EPS) + (1 - EPS) * math.log2(1 - EPS))
    assert gain == pytest.approx(1 - h2)


def test_uninformative_trait_has_zero_gain_and_gains_are_nonnegative():
    rng = np.random.default_rng(0)
    dna = np.hstack([np.full((50, 1), 0.5), rng.random((50, 5))])
    gains = expected_info_gain(rng.dirichlet(np.ones(50)), dna)
    assert gains[0] == pytest.approx(0.0, abs=1e-12)
    assert (gains >= -1e-12).all()


def test_dont_know_answer_leaves_posterior_unchanged():
    rng = np.random.default_rng(0)
    prior = rng.dirichlet(np.ones(30))
    assert update(prior, rng.random((30, 4)), 2, 0.5) == pytest.approx(prior)


def test_akinator_asks_max_gain_question_and_never_repeats():
    rng = np.random.default_rng(3)
    dna = rng.random((100, 16))
    game = Akinator.start(dna)
    seen = []
    while (nq := game.next_question()) is not None:
        j, ig = nq
        gains = expected_info_gain(game.posterior, dna)
        remaining = [t for t in range(16) if t not in seen]
        assert ig == pytest.approx(max(gains[t] for t in remaining))
        assert j not in seen
        seen.append(j)
        game.answer(j, float(dna[7, j]))
    assert sorted(seen) == list(range(16))


def test_auto_witness_collapses_entropy_on_crisp_dna():
    rng = np.random.default_rng(5)
    dna = (rng.random((256, 16)) > 0.5) * 0.98 + 0.01
    steps = play(dna, dna[42], target=42)
    assert steps[0]["entropy_bits"] == pytest.approx(8.0)
    assert steps[-1]["entropy_bits"] < 1.0
    assert steps[-1]["leader"] == 42 and steps[-1]["target_rank"] == 1
