import json

from jev_dna.search import verdict, verify_request


def _answers(choice, nouls):
    probs = {f"c{k}": 0.0 for k in range(len(nouls))} | {"none": 0.0}
    probs[choice] = 1.0
    out = {"pick": {"type": "choice", "choice": choice, "probabilities": probs, "confidence": 1.0}}
    out |= {f"same.c{k}": {"type": "noul", "noul": v} for k, v in enumerate(nouls)}
    return out


def test_accepts_when_choice_and_companion_noul_agree():
    v = verdict(_answers("c0", [0.8, 0.1, 0.1]), [948, 1, 2])
    assert v["accepted_glyph"] == 948 and not v["abstained"]


def test_abstains_on_explicit_none():
    v = verdict(_answers("none", [0.2, 0.1, 0.3]), [5, 6, 7])
    assert v["abstained"] and v["accepted_glyph"] is None


def test_abstains_when_companion_noul_disagrees_with_choice():
    v = verdict(_answers("c1", [0.2, 0.4, 0.3]), [5, 6, 7])
    assert v["abstained"]


def test_verify_request_references_every_asset_and_offers_none():
    req = verify_request(b"ref", [b"a", b"b", b"c"])
    body = json.dumps(req.body())
    assert len(req.assets) == 4
    for key in req.assets:
        assert body.count(key) >= 2  # declared once in assets, referenced at least once
    assert set(req.questions["pick"]["criteria"]) == {"c0", "c1", "c2", "none"}
    assert {k for k in req.questions if k.startswith("same.")} == {"same.c0", "same.c1", "same.c2"}
