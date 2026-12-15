// The committed live recordings, imported straight from data/ so the app can never drift from them.
import index from "../../../data/dna_index.json";
import atlas from "../../../data/atlas.json";
import traces from "../../../data/demo_traces.json";
import spritesUrl from "../../../data/sprites.png?url";
import logoUrl from "../../../assets/typesafe_logo.png?url";

export { atlas, logoUrl, spritesUrl, traces };

export type Usage = typeof traces.logo.usage;
export interface Search {
  dna: readonly number[];
  usage: Usage | null;
}
export interface Verification {
  candidates: number[];
  choice_probabilities: Record<string, number>;
  same_design_nouls: number[];
  accepted_glyph: number | null;
  abstained: boolean;
}

export const GLYPHS = index.glyphs;
export const TRAITS = index.meta.traits;
export const INDEXING = index.meta.indexing;
export const N = GLYPHS.length;
export const NT = TRAITS.length;
export const [IMG_W] = index.meta.image_size;
export const { cell: CELL, cols: COLS } = index.meta.sprites;
export const ROWS = Math.ceil(N / COLS);

/** Ground truth for scoring the logo search and the explicit #948 witness only; never a ranking input. */
export const LOGO_GLYPH = 948;

/** The six traits closest to the logo's geometry, neutralised by the ablation test. */
export const ABLATED = ["is_3d_isometric", "taller_than_wide", "wireframe_hollow", "interlocking_stacked", "letter_like", "multiple_windows"]
  .map((key) => TRAITS.findIndex((t) => t.key === key));

export const TEXT_EXAMPLES = (
  [["typesafe", "TypeSafe logo"], ["cube", "Isometric cube"], ["flower", "Four-petal flower"], ["donut", "Donut ring"], ["star", "Star"]] as const
).map(([key, label]) => ({ key, label, ...traces.text[key] }));

export const DOODLE_EXAMPLES = (
  [["iso_s", "Isometric S"], ["clover", "Flower"], ["ring", "Donut"]] as const
).map(([key, label]) => ({ key, ...traces.doodles[key], label }));

export const VERIFICATIONS: readonly [string, Verification][] = [
  ["Logo present", traces.verification.with_target],
  ["Logo removed", traces.verification.target_removed],
];
