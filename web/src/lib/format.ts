// Text shared by the build-time render and the client, so the first paint matches what the app shows.
import { COLS, INDEXING, LOGO_GLYPH, N, type Usage, type Verification } from "./data";
import type { Ranking } from "./math";

const WORDS = ["First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth", "Tenth"];

export const fixed = (x: number, digits = 3) => x.toFixed(digits);
export const count = (n: number) => n.toLocaleString("en-US");

export function ordinal(n: number): string {
  if (n <= WORDS.length) return WORDS[n - 1];
  const suffix = n % 100 >= 11 && n % 100 <= 13 ? "th" : ["th", "st", "nd", "rd"][n % 10] ?? "th";
  return `${count(n)}${suffix}`;
}

export function pct(p: number): string {
  if (p >= 0.995) return "100%";
  if (p < 0.001) return "<0.1%";
  return `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`;
}

/** Background-position cell of a glyph in the sprite sheet, for `.thumb[data-glyph]`. */
export const spriteCell = (id: number) => `--col:${id % COLS};--row:${Math.floor(id / COLS)}`;

/** The three result lines beside a search panel's top-match tile. */
export function searchSummary(r: Ranking, tab: string, edited: boolean): [id: string, rank: string, caption: string] {
  const top = r.order[0];
  const logoRank = r.rank[LOGO_GLYPH] + 1;
  const ratio = Math.exp(r.scores[top] - r.scores[r.order[1]]);
  return [
    `#${top}`,
    tab === "logo" && logoRank !== 1 ? `#${LOGO_GLYPH} is ${ordinal(logoRank).toLowerCase()} of ${count(N)}` : `First of ${count(N)}`,
    `${pct(r.post[top])} model weight · ${ratio.toFixed(2)}× the runner-up${edited ? " · Edited traits" : ""}`,
  ];
}

export function usageNote(usage: Usage | null | undefined): string {
  const index = `The wall was indexed once with ${INDEXING.requests} Jev calls, 16 traits per glyph.`;
  if (!usage) return index;
  return `${index} This search used 1 call (${count(usage.input_tokens)} input tokens, ${fixed(usage.latency_s, 2)} s, $${usage.cost_usd.toFixed(6)}).`;
}

export function describeVerification(title: string, v: Verification): { heading: string; detail: string } {
  const nouls = v.same_design_nouls;
  if (v.accepted_glyph === null) {
    return {
      heading: `${title} — No match`,
      detail: `none ${fixed(v.choice_probabilities.none ?? 0, 2)} · max companion ${fixed(Math.max(...nouls), 2)}`,
    };
  }
  const k = v.candidates.indexOf(v.accepted_glyph);
  return {
    heading: `${title} — #${v.accepted_glyph} selected`,
    detail: `${fixed(v.choice_probabilities[`c${k}`] ?? 0, 2)} · companion ${fixed(nouls[k], 2)}`,
  };
}
