"""Segment the pink glyphs on the puzzle wall into individual crops.

Pipeline: pink mask -> 2px dilation (joins the pieces of broken / wireframe glyphs)
-> connected components -> drop specks under MIN_AREA mask pixels. Components keep
scipy's raster label order, so glyph ids are stable and reproducible.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

RED_MIN = 80
RED_OVER_GREEN = 40
DILATE = 2
MIN_AREA = 30
JEV_MIN_SIDE = 280


@dataclass(frozen=True)
class Glyph:
    id: int
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive
    area: int

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)

    def bbox(self) -> list[int]:
        return [self.x0, self.y0, self.x1 - self.x0, self.y1 - self.y0]


@dataclass
class Segmentation:
    image: np.ndarray  # H x W x 3 uint8
    labels: np.ndarray  # H x W int32, component label per pixel (dilated mask)
    mask: np.ndarray  # H x W bool, raw pink mask
    glyphs: list[Glyph]
    label_of: list[int]  # glyph id -> label value in `labels`

    def glyph_rgba(self, gid: int) -> Image.Image:
        """Tight crop of one glyph: its own pink pixels on transparent, neighbours removed."""
        g = self.glyphs[gid]
        sl = (slice(g.y0, g.y1), slice(g.x0, g.x1))
        own = self.labels[sl] == self.label_of[gid]
        rgb = self.image[sl]
        # keep anti-aliased edge pixels that sit inside the dilated component
        alpha = np.where(own, np.clip(rgb[..., 0].astype(int) * 2, 0, 255), 0).astype(np.uint8)
        return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")

    def glyph_png_for_jev(self, gid: int, side: int = JEV_MIN_SIDE) -> bytes:
        """Glyph on black, padded square and upscaled to Jev's 280px minimum side."""
        return png_bytes(to_jev_square(self.glyph_rgba(gid), side))


def to_jev_square(rgba: Image.Image, side: int = JEV_MIN_SIDE, pad_frac: float = 0.18) -> Image.Image:
    w, h = rgba.size
    s = int(max(w, h) * (1 + 2 * pad_frac)) + 1
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(rgba, ((s - w) // 2, (s - h) // 2), rgba)
    return canvas.resize((side, side), Image.Resampling.LANCZOS)


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def pink_mask(rgb: np.ndarray) -> np.ndarray:
    r, g = rgb[..., 0].astype(int), rgb[..., 1].astype(int)
    return (r > RED_MIN) & (r > g + RED_OVER_GREEN)


def segment(path: Path) -> Segmentation:
    rgb = np.asarray(Image.open(path).convert("RGB"))
    mask = pink_mask(rgb)
    labels, n = ndi.label(ndi.binary_dilation(mask, iterations=DILATE))
    areas = ndi.sum(mask, labels, index=np.arange(1, n + 1))
    slices = ndi.find_objects(labels)
    glyphs: list[Glyph] = []
    label_of: list[int] = []
    for lab in range(1, n + 1):
        area = int(areas[lab - 1])
        if area < MIN_AREA:
            continue
        ys, xs = slices[lab - 1]
        glyphs.append(Glyph(len(glyphs), xs.start, ys.start, xs.stop, ys.stop, area))
        label_of.append(lab)
    return Segmentation(rgb, labels.astype(np.int32), mask, glyphs, label_of)


def glyph_at(seg: Segmentation, x: int, y: int) -> int | None:
    """Glyph id under a pixel (used only by tests and the README's ground-truth check)."""
    lab = int(seg.labels[y, x])
    return seg.label_of.index(lab) if lab in seg.label_of else None


def sprite_sheet(seg: Segmentation, cell: int = 40) -> tuple[Image.Image, int]:
    """All glyphs as RGBA tiles (row-major by glyph id). Oversized glyphs are shrunk to fit."""
    cols = int(np.ceil(np.sqrt(len(seg.glyphs))))
    rows = int(np.ceil(len(seg.glyphs) / cols))
    sheet = Image.new("RGBA", (cols * cell, rows * cell), (0, 0, 0, 0))
    for g in seg.glyphs:
        tile = seg.glyph_rgba(g.id)
        if max(tile.size) > cell:
            tile.thumbnail((cell, cell), Image.Resampling.LANCZOS)
        cx, cy = (g.id % cols) * cell, (g.id // cols) * cell
        sheet.paste(tile, (cx + (cell - tile.width) // 2, cy + (cell - tile.height) // 2))
    return sheet, cols


def save_sprite_sheet(sheet: Image.Image, path: Path) -> None:
    """Palette PNG: the glyphs are one hue, so 96 colours keep them visually lossless at ~1/5 the size."""
    sheet.quantize(colors=96, method=Image.Quantize.FASTOCTREE).save(path, optimize=True)
