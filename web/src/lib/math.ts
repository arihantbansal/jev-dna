// Ranking and information-gain math. Mirrors src/jev_dna/search.py; tests there pin the recorded results.
import { ABLATED, GLYPHS, N, NT } from "./data";

const EPS = 0.02; // probability floor: a single overconfident trait can't veto a glyph
const clip = (p: number) => Math.min(1 - EPS, Math.max(EPS, p));
export const H0 = Math.log2(N);

/** Row-major N x NT matrix of clipped trait probabilities. */
const P = Float64Array.from(GLYPHS.flatMap((g) => g.dna.map(clip)));

export interface Ranking {
  scores: Float64Array; // log-likelihood per glyph id
  order: number[]; // glyph ids, best first
  rank: Int32Array; // 0-based rank per glyph id
  post: Float64Array; // model posterior per glyph id
}

export function loglik(query: ArrayLike<number>): Float64Array {
  const q = Array.from(query, clip);
  const s = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    let acc = 0;
    for (let j = 0; j < NT; j++) {
      const p = P[i * NT + j];
      acc += Math.log(q[j] * p + (1 - q[j]) * (1 - p));
    }
    s[i] = acc;
  }
  return s;
}

/** Glyph ids by descending value, ties broken by id (matches numpy's stable argsort). */
export function argsortDesc(values: ArrayLike<number>): number[] {
  return Array.from({ length: values.length }, (_, i) => i).sort((a, b) => values[b] - values[a] || a - b);
}

function softmax(s: Float64Array): Float64Array {
  let max = -Infinity;
  for (const v of s) if (v > max) max = v;
  const out = s.map((v) => Math.exp(v - max));
  const z = out.reduce((a, b) => a + b, 0);
  return out.map((v) => v / z);
}

export function rankAll(query: ArrayLike<number>): Ranking {
  const scores = loglik(query);
  const order = argsortDesc(scores);
  const rank = new Int32Array(N);
  order.forEach((id, r) => (rank[id] = r));
  return { scores, order, rank, post: softmax(scores) };
}

/** 1-based rank, counting only strictly better glyphs. */
export function rankOf(values: ArrayLike<number>, id: number): number {
  let r = 1;
  for (let i = 0; i < values.length; i++) if (values[i] > values[id]) r++;
  return r;
}

export function entropy(p: Iterable<number>): number {
  let h = 0;
  for (const v of p) if (v > 0) h -= v * Math.log2(v);
  return h;
}

/** Binary-answer expected information gain of asking trait j, in bits (see search.expected_info_gain). */
function infoGain(prior: Float64Array, h0: number, j: number): number {
  const yes = new Float64Array(N);
  const no = new Float64Array(N);
  let pYes = 0;
  for (let i = 0; i < N; i++) {
    yes[i] = prior[i] * P[i * NT + j];
    no[i] = prior[i] - yes[i];
    pYes += yes[i];
  }
  for (let i = 0; i < N; i++) {
    yes[i] /= pYes;
    no[i] /= 1 - pYes;
  }
  return h0 - (pYes * entropy(yes) + (1 - pYes) * entropy(no));
}

/** The unasked trait with the largest expected gain, or null once every trait is asked. */
export function bestQuestion(prior: Float64Array, asked: readonly number[]): { j: number; ig: number } | null {
  const h0 = entropy(prior);
  let best: { j: number; ig: number } | null = null;
  for (let j = 0; j < NT; j++) {
    if (asked.includes(j)) continue;
    const ig = infoGain(prior, h0, j);
    if (!best || ig > best.ig) best = { j, ig };
  }
  return best;
}

/** Bayes update on a soft answer in [0, 1] (1 = yes, 0 = no, 0.5 = don't know). */
export function bayes(prior: Float64Array, j: number, answer: number): Float64Array {
  const a = clip(answer);
  const out = prior.map((v, i) => v * (a * P[i * NT + j] + (1 - a) * (1 - P[i * NT + j])));
  const z = out.reduce((x, y) => x + y, 0);
  return out.map((v) => v / z);
}

export function ablate(dna: ArrayLike<number>): Float64Array {
  const q = Float64Array.from(dna);
  for (const j of ABLATED) q[j] = 0.5;
  return q;
}
