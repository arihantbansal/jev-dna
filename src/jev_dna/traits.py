"""The 16 JevDNA traits: generic visual yes/no questions, phrased so they apply equally to
an image of an icon or to a plain-English description of one. Nothing here names the
target logo or any puzzle-specific shape."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Trait:
    key: str
    label: str
    question: str  # `{x}` is replaced by a reference to the icon, e.g. "the icon `icon`"


TRAITS: tuple[Trait, ...] = (
    Trait("is_3d_isometric", "3D / isometric",
          "Does {x} depict a three-dimensional object drawn in isometric or oblique perspective, with visible top and side faces, rather than a flat 2D shape?"),
    Trait("taller_than_wide", "Taller than wide",
          "Is the overall silhouette of {x} noticeably taller than it is wide?"),
    Trait("wireframe_hollow", "Wireframe / outline",
          "Is {x} drawn mainly with thin outline strokes, like line art or a wireframe, rather than as a solid filled silhouette?"),
    Trait("has_sharp_angles", "Sharp angles",
          "Is {x} built mainly from straight edges meeting at sharp corners?"),
    Trait("has_curves", "Curves",
          "Is {x} dominated by smooth curves or rounded contours?"),
    Trait("interlocking_stacked", "Interlocking parts",
          "Does {x} consist of several distinct parts that interlock, overlap, or are stacked on one another?"),
    Trait("letter_like", "Letter-like",
          "Does the shape of {x} resemble a letter or character of an alphabet?"),
    Trait("multiple_windows", "Many openings",
          "Does {x} contain several separate enclosed openings or windows, that is, multiple holes inside the shape?"),
    Trait("diagonal_lines", "Diagonals",
          "Are diagonal lines or slanted edges a dominant feature of {x}?"),
    Trait("radial_or_flower", "Radial / petals",
          "Is {x} arranged radially around a center, like the petals of a flower or the spokes of a wheel?"),
    Trait("circular_ring", "Ring / donut",
          "Is {x} essentially a circular ring or donut: a round outline with one hole in the middle?"),
    Trait("wider_than_tall", "Wider than tall",
          "Is the overall silhouette of {x} noticeably wider than it is tall?"),
    Trait("organic_nature", "Organic",
          "Does {x} look organic or natural, like a leaf, blob, animal, or plant, rather than geometric?"),
    Trait("simple_minimal", "Minimal",
          "Is {x} a very simple, minimal shape with few details?"),
    Trait("mirror_symmetric", "Mirror symmetry",
          "Is {x} mirror-symmetric from left to right?"),
    Trait("rotational_180", "180° symmetry",
          "Does {x} look the same after being rotated by 180 degrees?"),
)

TRAIT_KEYS = tuple(t.key for t in TRAITS)
N_TRAITS = len(TRAITS)

STYLE_NOTE = (
    "Each icon is a single symbol. Judge only its shape and structure: ignore colours, "
    "the background, image size, and whether it is drawn light-on-dark or dark-on-light."
)


def trait_questions(ref: str, prefix: str = "") -> dict[str, dict]:
    """Noul questions for every trait about the icon referenced by `ref` (a state path)."""
    x = f"the icon `{ref}`"
    return {f"{prefix}{t.key}": {"type": "noul", "instructions": t.question.format(x=x)} for t in TRAITS}
