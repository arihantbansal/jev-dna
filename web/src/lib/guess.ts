// Information-gain twenty questions over the index (see search.Akinator).
import { GLYPHS, LOGO_GLYPH, N, NT, traces } from "./data";
import { H0, argsortDesc, bayes, bestQuestion, entropy } from "./math";

export type Target = "logo" | "948" | "selected" | "random" | "human";

export interface Game {
  target: Target;
  hidden: number | null; // the glyph being guessed; null when a person answers
  known: boolean; // whether the player sees where the hidden glyph ranks
  witness: Float64Array | null; // automatic answers, editable through the trait sliders
  initialWitness: Float64Array | null;
  post: Float64Array;
  asked: number[];
  answers: number[];
  h: number;
  ranked: number[]; // top 12 by posterior, empty until the first answer
  next: { j: number; ig: number } | null; // null once every trait is asked
}

export function newGame(target: Target, selected: number | null): Game {
  const randomGlyph = () => Math.floor(Math.random() * N);
  const hidden = target === "logo" || target === "948" ? LOGO_GLYPH
    : target === "selected" ? (selected ?? randomGlyph())
    : target === "random" ? randomGlyph()
    : null;
  const witness = target === "logo" ? Float64Array.from(traces.logo.dna)
    : hidden !== null ? Float64Array.from(GLYPHS[hidden].dna)
    : null;
  const post = new Float64Array(N).fill(1 / N);
  return {
    target, hidden, witness,
    known: target === "logo" || target === "948" || target === "selected",
    initialWitness: witness && Float64Array.from(witness),
    post, asked: [], answers: [], h: H0, ranked: [], next: bestQuestion(post, []),
  };
}

export function answer(game: Game, value: number): void {
  if (!game.next) return;
  const { j } = game.next;
  game.post = bayes(game.post, j, value);
  game.asked.push(j);
  game.answers.push(value);
  game.h = entropy(game.post);
  game.ranked = argsortDesc(game.post).slice(0, 12);
  game.next = bestQuestion(game.post, game.asked);
}

/** 1-based rank of the hidden glyph and how many others share its exact posterior. */
export function hiddenStanding(game: Game): { rank: number; ties: number } | null {
  if (game.hidden === null) return null;
  const tp = game.post[game.hidden];
  let rank = 1;
  let ties = 0;
  for (let i = 0; i < N; i++) {
    if (game.post[i] > tp + 1e-12) rank++;
    else if (i !== game.hidden && Math.abs(game.post[i] - tp) <= 1e-12) ties++;
  }
  return { rank, ties };
}

/**
 * The recorded 6-way verification only describes the unedited logo witness: every answer must equal the
 * recorded logo DNA and the final top 5 must be exactly the five crops Jev was shown.
 */
export function recordedVerificationApplies(game: Game): boolean {
  const v = traces.verification.with_target;
  return game.target === "logo"
    && game.answers.length === NT
    && game.asked.every((j, k) => Math.abs(game.answers[k] - traces.logo.dna[j]) <= 1e-6)
    && v.candidates.every((id, k) => game.ranked[k] === id);
}
