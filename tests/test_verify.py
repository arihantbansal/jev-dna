import base64
import io
import json

from PIL import Image

from jev_dna.search import verdict, verify_request
from jev_dna.serve import _decode_png, public_file


def _answers(choice, nouls, probs=None):
    if probs is None:
        probs = {f"c{k}": 0.0 for k in range(len(nouls))} | {"none": 0.0}
        probs[choice] = 1.0
    out = {"pick": {"type": "choice", "choice": choice, "probabilities": probs, "confidence": probs.get(choice, 0.0)}}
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


def test_abstains_on_weak_choice_or_stronger_contender_or_bad_label():
    weak = _answers("c0", [0.50, 0.99, 0.10], probs={"c0": 0.34, "c1": 0.33, "c2": 0.03, "none": 0.30})
    assert verdict(weak, [5, 6, 7])["abstained"]
    bad = _answers("c99", [0.9, 0.1], probs={"c0": 0.9, "c1": 0.05, "none": 0.05})
    v = verdict(bad, [5, 6])
    assert v["abstained"] and v["accepted_glyph"] is None


def test_decode_png_handles_extreme_aspect_ratios_within_jev_bounds():
    buf = io.BytesIO()
    Image.new("RGB", (10, 100), (255, 0, 128)).save(buf, format="PNG")
    out = Image.open(io.BytesIO(_decode_png(base64.b64encode(buf.getvalue()).decode())))
    assert 280 <= min(out.size) and max(out.size) <= 1568


def test_server_serves_only_regular_files_inside_the_built_site(tmp_path):
    dist = tmp_path / "dist"
    (dist / "_astro").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html>")
    (dist / "_astro" / "app.js").write_text("")
    (dist / ".hidden").write_text("")
    (tmp_path / ".env").write_text("TYPESAFE_API_KEY=secret")
    (tmp_path / "outside.txt").write_text("")
    (dist / "escape").symlink_to(tmp_path / "outside.txt")

    assert public_file("/", dist) == "/index.html"
    assert public_file("/_astro/app.js?v=1", dist) == "/_astro/app.js"
    for blocked in ("/_astro", "/.hidden", "/../.env", "/%2e%2e/.env", "/_astro/../../outside.txt", "/escape",
                    "/.git/config", "/data/cache/b6_0000.json", "/missing.html"):
        assert public_file(blocked, dist) is None, blocked


def test_verify_request_references_every_asset_and_offers_none():
    req = verify_request(b"ref", [b"a", b"b", b"c"])
    body = json.dumps(req.body())
    assert len(req.assets) == 4
    for key in req.assets:
        assert body.count(key) >= 2  # declared once in assets, referenced at least once
    assert set(req.questions["pick"]["criteria"]) == {"c0", "c1", "c2", "none"}
    assert {k for k in req.questions if k.startswith("same.")} == {"same.c0", "same.c1", "same.c2"}
