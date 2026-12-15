import base64
import io
import json

import pytest
from PIL import Image

from jev_dna.client import JevClient, JevError, dna_request_batch, dna_request_text, parse_dna
from jev_dna.serve import _decode_png
from jev_dna.traits import N_TRAITS, TRAIT_KEYS


def test_batch_request_fans_out_16_nouls_per_glyph():
    req = dna_request_batch([b"p0", b"p1", b"p2", b"p3", b"p4", b"p5"])
    assert len(req.questions) == 6 * N_TRAITS == 96
    assert all(q["type"] == "noul" for q in req.questions.values())
    assert set(req.state["icons"].values()) == set(req.assets)
    assert "`icons.g5`" in req.questions[f"g5.{TRAIT_KEYS[0]}"]["instructions"]


def test_text_request_has_no_images():
    req = dna_request_text("a four-petal flower")
    assert "assets" not in req.body() and "four-petal" in req.state["icon"]


def test_parse_dna_orders_by_trait():
    answers = {f"g1.{k}": {"type": "noul", "noul": i / 100} for i, k in enumerate(TRAIT_KEYS)}
    assert parse_dna(answers, "g1.") == [i / 100 for i in range(N_TRAITS)]


def test_client_requires_env_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(JevError, match="TYPESAFE_API_KEY"):
        JevClient()


def test_server_upscales_small_sketches_to_jev_minimum():
    buf = io.BytesIO()
    Image.new("RGB", (100, 140)).save(buf, format="PNG")
    out = Image.open(io.BytesIO(_decode_png(base64.b64encode(buf.getvalue()).decode())))
    assert min(out.size) >= 280
