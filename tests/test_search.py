import numpy as np
import pytest

from jev_dna.search import Akinator, expected_info_gain, rank, verdict


def test_independent_trait_likelihood_and_posterior():
    dna = np.array([[0.1, 0.9, 0.8], [0.9, 0.1, 0.2]])
    result = rank([0.75, 0.25, 0.5], dna)
    # Agreement is 30% or 70% on each informative trait, 50% on the unknown one.
    assert result.scores == pytest.approx(np.log([0.045, 0.245]))
    assert result.posterior() == pytest.approx([9 / 58, 49 / 58])


def test_akinator_prefers_a_noisy_binary_split_and_skips_unknown_answers():
    dna = np.array([[0.5, 1, 0.2], [0.5, 0, 0.8]])
    game = Akinator.start(dna)
    gains = expected_info_gain(game.posterior, dna)
    assert gains[0] == pytest.approx(0)
    # A balanced split through a 2% error channel yields 1 - H₂(0.02) bits.
    assert game.next_question() == pytest.approx((1, 0.85855946))
    game.answer(1, 1)
    assert game.posterior == pytest.approx([0.9608, 0.0392])
    game.answer(2, 0.5)
    assert game.posterior == pytest.approx([0.9608, 0.0392])


@pytest.mark.parametrize("choice, probability, match, rival, expected", [
    ("c1", 0.50, 0.50, 0.60, 7),
    ("c1", 0.49, 0.80, 0.10, None),
    ("c1", 0.90, 0.49, 0.10, None),
    ("c1", 0.90, 0.60, 0.71, None),
    ("none", 0.90, 0.90, 0.90, None),
    ("c99", 0.90, 0.90, 0.90, None),
])
def test_verifier_requires_a_valid_choice_and_corroborating_match(choice, probability, match, rival, expected):
    answers = {
        "pick": {"choice": choice, "probabilities": {choice: probability, "c0": 1 - probability}},
        "same.c0": {"noul": rival},
        "same.c1": {"noul": match},
    }
    result = verdict(answers, [3, 7])
    assert result["accepted_glyph"] == expected
    assert result["abstained"] is (expected is None)
