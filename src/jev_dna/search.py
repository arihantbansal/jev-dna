"""Independent-trait agreement matching, information-gain Akinator, and optional Choice/Noul verifier.

Model: each glyph i has Jev trait probabilities p_ij. A query (image, text or sketch)
gives soft answers q_j. Under an independent-trait agreement model with a uniform prior,
the probability that two independent judgments agree on trait j is
q_j p_ij + (1 - q_j)(1 - p_ij), giving the log-score

    log L_i = sum_j log(q_j p_ij + (1 - q_j)(1 - p_ij)).

Because visual traits are correlated in practice, normalized softmax weights are
model-implied posteriors rather than calibrated real-world match probabilities.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .client import Request, image_asset
from .traits import N_TRAITS, STYLE_NOTE

EPS = 0.02  # floor on every probability: a single overconfident trait can't veto a glyph


@dataclass(frozen=True)
class Index:
    dna: np.ndarray  # N x 16
    bboxes: np.ndarray  # N x 4 (x, y, w, h)
    meta: dict

    @classmethod
    def load(cls, path: Path) -> "Index":
        raw = json.loads(Path(path).read_text())
        dna = np.array([g["dna"] for g in raw["glyphs"]], dtype=float)
        bboxes = np.array([g["bbox"] for g in raw["glyphs"]], dtype=int)
        assert dna.shape[1] == N_TRAITS
        return cls(dna, bboxes, raw["meta"])

    def __len__(self) -> int:
        return len(self.dna)


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(p, EPS, 1 - EPS)


def log_likelihood(query: np.ndarray, dna: np.ndarray) -> np.ndarray:
    q = _clip(np.asarray(query, float))
    p = _clip(dna)
    return np.log(q * p + (1 - q) * (1 - p)).sum(axis=1)


@dataclass
class Ranking:
    order: np.ndarray  # glyph ids, best first
    scores: np.ndarray  # log-likelihood per glyph id

    def rank_of(self, gid: int) -> int:
        """1-based rank of a glyph."""
        return int(np.flatnonzero(self.order == gid)[0]) + 1

    def margin(self) -> float:
        """Log-likelihood gap between #1 and #2 (log of the likelihood ratio)."""
        return float(self.scores[self.order[0]] - self.scores[self.order[1]])

    def posterior(self) -> np.ndarray:
        s = self.scores - self.scores.max()
        w = np.exp(s)
        return w / w.sum()

    def top(self, k: int = 10) -> list[dict]:
        post = self.posterior()
        return [{"id": int(i), "loglik": round(float(self.scores[i]), 3), "posterior": round(float(post[i]), 4)}
                for i in self.order[:k]]


def rank(query, dna: np.ndarray, exclude: set[int] | None = None) -> Ranking:
    scores = log_likelihood(query, dna)
    if exclude:
        scores = scores.copy()
        scores[list(exclude)] = -np.inf
    order = np.argsort(-scores, kind="stable")
    if exclude:
        order = order[: len(order) - len(exclude)]
    return Ranking(order, scores)


# ---------------------------------------------------------------- Akinator (information gain)

def entropy_bits(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def expected_info_gain(prior: np.ndarray, dna: np.ndarray) -> np.ndarray:
    """Binary-answer question-selection approximation: IG(j) = H(C) - E_a[H(C | a_j)] in bits.

    Note: assumes a hard yes/no observation model for fast greedy question selection;
    actual updates clip soft answers to [EPS, 1 - EPS], so realized entropy reduction
    is slightly smaller than the binary IG estimate.
    """
    p = _clip(dna)
    h0 = entropy_bits(prior)
    gains = np.empty(dna.shape[1])
    for j in range(dna.shape[1]):
        joint_yes = prior * p[:, j]
        p_yes = joint_yes.sum()
        joint_no = prior - joint_yes
        gains[j] = h0 - (p_yes * entropy_bits(joint_yes / p_yes) + (1 - p_yes) * entropy_bits(joint_no / (1 - p_yes)))
    return gains


def update(prior: np.ndarray, dna: np.ndarray, trait: int, answer: float) -> np.ndarray:
    """Bayes update on a soft answer in [0, 1] (1 = yes, 0 = no, 0.5 = don't know)."""
    a = float(np.clip(answer, EPS, 1 - EPS))
    p = _clip(dna[:, trait])
    post = prior * (a * p + (1 - a) * (1 - p))
    return post / post.sum()


@dataclass
class Akinator:
    dna: np.ndarray
    posterior: np.ndarray
    asked: list[int]

    @classmethod
    def start(cls, dna: np.ndarray) -> "Akinator":
        n = len(dna)
        return cls(dna, np.full(n, 1.0 / n), [])

    @property
    def entropy(self) -> float:
        return entropy_bits(self.posterior)

    def next_question(self) -> tuple[int, float] | None:
        remaining = [j for j in range(self.dna.shape[1]) if j not in self.asked]
        if not remaining:
            return None
        gains = expected_info_gain(self.posterior, self.dna)
        j = max(remaining, key=lambda t: gains[t])
        return j, float(gains[j])

    def answer(self, trait: int, value: float) -> None:
        self.posterior = update(self.posterior, self.dna, trait, value)
        self.asked.append(trait)

    def leader(self) -> tuple[int, float]:
        i = int(np.argmax(self.posterior))
        return i, float(self.posterior[i])


def play(dna: np.ndarray, witness: np.ndarray, target: int | None = None) -> list[dict]:
    """Auto-witness game: the witness answers each chosen trait with its own DNA value."""
    game = Akinator.start(dna)
    steps = [{"step": 0, "entropy_bits": round(game.entropy, 3), "leader": game.leader()[0],
              "leader_p": round(game.leader()[1], 4),
              "target_rank": None if target is None else _rank_in(game.posterior, target)}]
    while (nq := game.next_question()) is not None:
        j, ig = nq
        game.answer(j, float(witness[j]))
        leader, lp = game.leader()
        steps.append({"step": len(game.asked), "trait": j, "expected_ig_bits": round(ig, 3),
                      "answer": round(float(witness[j]), 3), "entropy_bits": round(game.entropy, 3),
                      "leader": leader, "leader_p": round(lp, 4),
                      "target_rank": None if target is None else _rank_in(game.posterior, target)})
    return steps


def _rank_in(post: np.ndarray, gid: int) -> int:
    return int((post > post[gid]).sum()) + 1


# ---------------------------------------------------------------- Verification / abstention

NONE = "none"
MATCH_THRESHOLD = 0.5
CHOICE_MIN_PROB = 0.5
NOUL_CONTENDER_TOL = 0.10


def verify_request(reference_png: bytes, candidate_pngs: list[bytes]) -> Request:
    """One request: a Choice over the top-k candidates (+ explicit 'none'), plus a companion
    'same design?' Noul per candidate. This is the only step where Jev sees the reference
    next to wall glyphs, and it sees isolated crops, never the wall."""
    ref_key, ref_asset = image_asset(reference_png)
    state = {"note": STYLE_NOTE, "reference": ref_key, "candidates": {}}
    assets = {ref_key: ref_asset}
    for k, png in enumerate(candidate_pngs):
        key, asset = image_asset(png)
        state["candidates"][f"c{k}"] = key
        assets[key] = asset
    same = ("the same symbol design as `reference` (the same shape and structure, even if colours are "
            "inverted, the scale differs or the strokes are thinner)")
    criteria = {f"c{k}": f"`candidates.c{k}` is {same}." for k in range(len(candidate_pngs))}
    criteria[NONE] = "None of the candidate icons is the same symbol design as `reference`."
    questions = {"pick": {"type": "choice", "instructions": "Which candidate icon is the same symbol design as `reference`?",
                          "criteria": criteria}}
    for k in range(len(candidate_pngs)):
        questions[f"same.c{k}"] = {"type": "noul", "instructions": f"Is `candidates.c{k}` {same}?"}
    return Request(state, questions, assets)


def _valid_prob(v: object) -> float:
    x = float(v)
    if not math.isfinite(x) or not (0.0 <= x <= 1.0):
        raise ValueError(f"probability out of [0, 1]: {v!r}")
    return x


def verdict(answers: dict, candidate_ids: list[int]) -> dict:
    if not candidate_ids:
        raise ValueError("candidate_ids must be non-empty")
    if len(set(candidate_ids)) != len(candidate_ids) or any(i < 0 for i in candidate_ids):
        raise ValueError("candidate_ids must be unique non-negative integers")

    pick = answers["pick"]
    valid_labels = {f"c{k}" for k in range(len(candidate_ids))}
    raw_probs = pick.get("probabilities")
    if not isinstance(raw_probs, dict):
        raise ValueError("choice probabilities missing")
    probs = {k: _valid_prob(v) for k, v in raw_probs.items() if k in valid_labels or k == NONE}
    nouls = [_valid_prob(answers[f"same.c{k}"]["noul"]) for k in range(len(candidate_ids))]
    best = int(np.argmax(nouls))
    max_noul = max(nouls)
    chosen = pick.get("choice")

    chosen_idx: int | None = None
    if isinstance(chosen, str) and chosen in valid_labels:
        chosen_idx = int(chosen[1:])
    elif chosen != NONE:
        # Fail closed on malformed/unexpected Choice label
        chosen = NONE

    chosen_prob = probs.get(chosen, 0.0) if chosen_idx is not None else 0.0
    accept = (
        chosen_idx is not None
        and chosen_prob >= CHOICE_MIN_PROB
        and nouls[chosen_idx] >= MATCH_THRESHOLD
        and nouls[chosen_idx] >= max_noul - NOUL_CONTENDER_TOL
    )
    return {
        "choice": chosen,
        "choice_probabilities": probs,
        "choice_confidence": pick.get("confidence"),
        "same_design_nouls": [round(v, 3) for v in nouls],
        "accepted_glyph": candidate_ids[chosen_idx] if accept and chosen_idx is not None else None,
        "abstained": not accept,
        "best_noul_glyph": candidate_ids[best],
    }


def likelihood_ratio(margin: float) -> float:
    return math.exp(margin)
