import io

from PIL import Image

from jev_dna.segment import JEV_MIN_SIDE, glyph_at, sprite_sheet


def test_wall_segments_into_1458_glyphs(seg):
    assert len(seg.glyphs) == 1458
    assert [g.id for g in seg.glyphs] == list(range(1458))


def test_logo_glyph_ground_truth_location(seg):
    # Ground truth used only for scoring: the TypeSafe glyph sits at (1186, 614).
    assert glyph_at(seg, 1186, 614) == 948
    g = seg.glyphs[948]
    assert g.x0 <= 1186 < g.x1 and g.y0 <= 614 < g.y1


def test_glyph_sizes_are_plausible(seg):
    sides = [max(g.x1 - g.x0, g.y1 - g.y0) for g in seg.glyphs]
    assert min(sides) >= 10 and max(sides) <= 60


def test_jev_crop_meets_api_minimum_and_excludes_neighbours(seg):
    png = seg.glyph_png_for_jev(948)
    img = Image.open(io.BytesIO(png))
    assert img.size == (JEV_MIN_SIDE, JEV_MIN_SIDE) and img.format == "PNG"
    rgba = seg.glyph_rgba(948)
    g = seg.glyphs[948]
    assert rgba.size == (g.x1 - g.x0, g.y1 - g.y0)
    # pixels belonging to other components are fully transparent
    own = seg.labels[g.y0:g.y1, g.x0:g.x1] == seg.label_of[948]
    alpha = rgba.getchannel("A")
    assert all(alpha.getpixel((x, y)) == 0 for y in range(own.shape[0]) for x in range(own.shape[1]) if not own[y, x])


def test_sprite_sheet_holds_every_glyph(seg):
    sheet, cols = sprite_sheet(seg, 40)
    rows = -(-len(seg.glyphs) // cols)
    assert sheet.size == (cols * 40, rows * 40)
