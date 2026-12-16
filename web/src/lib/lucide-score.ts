import index from "../../../data/lucide/dna_index.json";

const EPS = 0.02;
export const LUCIDE_GLYPHS = index.glyphs;
export const LUCIDE_TRAITS = index.meta.traits;
export const LUCIDE_N = LUCIDE_GLYPHS.length;
export const LUCIDE_NT = LUCIDE_TRAITS.length;

export type Metric = "agreement" | "manhattan";

export function scoreLucide(q: readonly number[], metric: Metric): { order: number[]; scores: Float64Array } {
  const scores = new Float64Array(LUCIDE_N);
  for (let i = 0; i < LUCIDE_N; i++) {
    const p = LUCIDE_GLYPHS[i].dna;
    let s = 0;
    if (metric === "manhattan") {
      for (let j = 0; j < LUCIDE_NT; j++) s -= Math.abs(q[j] - p[j]);
    } else {
      for (let j = 0; j < LUCIDE_NT; j++) {
        const qj = Math.min(1 - EPS, Math.max(EPS, q[j]));
        const pj = Math.min(1 - EPS, Math.max(EPS, p[j]));
        s += Math.log(qj * pj + (1 - qj) * (1 - pj));
      }
    }
    scores[i] = s;
  }
  const order = Array.from({ length: LUCIDE_N }, (_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);
  return { order, scores };
}

export function rankOf(order: readonly number[], id: number): number {
  return order.indexOf(id) + 1;
}
