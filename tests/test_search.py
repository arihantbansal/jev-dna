import asyncio
import json

import numpy as np
import pytest

from jev_dna import indexer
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


def test_index_cache_rejects_mismatched_source_hash_and_unfingerprinted_batches(tmp_path, monkeypatch):
    calls = []

    class FakeClient:
        def __init__(self, concurrency=12): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def ask(self, req):
            calls.append(req)
            class Resp:
                answers = {k: {"noul": 0.5} for k in req.questions}
                def usage(self): return {"model": "fake", "questions": len(req.questions), "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0, "latency_s": 0.0}
            return Resp()

    monkeypatch.setattr(indexer, "JevClient", FakeClient)
    monkeypatch.setattr(indexer, "dna_request_batch", lambda pngs: type("R", (), {"questions": {f"g{k}.{t.key}": {} for k in range(len(pngs)) for t in indexer.TRAITS}})())

    # Legacy un-fingerprinted cache must not be reused.
    (tmp_path / "b2_0000.json").write_text(json.dumps({"ids": [0, 1], "dna": [[0.1] * 16, [0.2] * 16], "usage": {}}))
    fp_a = indexer._index_fingerprint("hash_a")
    fp_b = indexer._index_fingerprint("hash_b")
    assert fp_a != fp_b

    asyncio.run(indexer.score_items(lambda i: b"png", 2, tmp_path, fp_a, batch=2, log=lambda *a: None))
    assert len(calls) == 1
    # Same fingerprint hits cache cleanly.
    asyncio.run(indexer.score_items(lambda i: b"png", 2, tmp_path, fp_a, batch=2, log=lambda *a: None))
    assert len(calls) == 1
    # Changing source hash invalidates cache.
    asyncio.run(indexer.score_items(lambda i: b"png", 2, tmp_path, fp_b, batch=2, log=lambda *a: None))
    assert len(calls) == 2


def test_req_fingerprint_tracks_model_prompt_image_and_candidate_order():
    from jev_dna.client import dna_request_text, req_fingerprint
    from jev_dna.search import verify_request

    r_text = dna_request_text("a ring")
    assert req_fingerprint(r_text, model="m1") == req_fingerprint(dna_request_text("a ring"), model="m1")
    assert req_fingerprint(r_text, model="m1") != req_fingerprint(r_text, model="m2")
    assert req_fingerprint(r_text) != req_fingerprint(dna_request_text("a star"))

    v1 = verify_request(b"ref", [b"candA", b"candB"])
    v2 = verify_request(b"ref", [b"candA", b"candB"])
    v_swapped = verify_request(b"ref", [b"candB", b"candA"])
    assert req_fingerprint(v1) == req_fingerprint(v2)
    assert req_fingerprint(v1) != req_fingerprint(v_swapped)
