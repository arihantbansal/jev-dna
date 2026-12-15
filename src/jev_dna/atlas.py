"""2D Semantic Atlas: a projection computed only from the 16-dim JevDNA vectors (no pixels).

PCA gives a deterministic initialisation; exact t-SNE (numpy, O(N^2), fine for ~1.5k points)
then pulls glyphs with similar DNA into clusters.
"""

from __future__ import annotations

import numpy as np


def pca(x: np.ndarray, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    xc = x - x.mean(0)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    explained = (s**2) / (s**2).sum()
    return xc @ vt[:k].T, explained[:k]


def _cond_probs(d2: np.ndarray, perplexity: float) -> np.ndarray:
    n = len(d2)
    target = np.log(perplexity)
    p = np.zeros((n, n))
    for i in range(n):
        lo, hi, beta = 0.0, np.inf, 1.0
        di = np.delete(d2[i], i)
        for _ in range(60):
            w = np.exp(-(di - di.min()) * beta)
            sw = w.sum()
            h = np.log(sw) + beta * ((di - di.min()) * w).sum() / sw
            if abs(h - target) < 1e-5:
                break
            if h > target:
                lo = beta
                beta = beta * 2 if hi == np.inf else (beta + hi) / 2
            else:
                hi = beta
                beta = (beta + lo) / 2
        p[i, np.arange(n) != i] = w / sw
    return p


def tsne(x: np.ndarray, perplexity: float = 30.0, iters: int = 750, seed: int = 0) -> np.ndarray:
    n = len(x)
    sq = (x**2).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0)
    p = _cond_probs(d2, perplexity)
    p = (p + p.T) / (2 * n)
    p = np.maximum(p, 1e-12)
    init, _ = pca(x)
    y = init / init[:, 0].std() * 1e-4 + np.random.default_rng(seed).normal(0, 1e-6, init.shape)
    vel = np.zeros_like(y)
    gains = np.ones_like(y)
    lr = max(n / 12, 50)
    for it in range(iters):
        exag = 12.0 if it < 250 else 1.0
        mom = 0.5 if it < 250 else 0.8
        sy = (y**2).sum(1)
        num = 1 / (1 + sy[:, None] + sy[None, :] - 2 * y @ y.T)
        np.fill_diagonal(num, 0)
        q = np.maximum(num / num.sum(), 1e-12)
        pq = (exag * p - q) * num
        grad = 4 * ((np.diag(pq.sum(1)) - pq) @ y)
        gains = np.where(np.sign(grad) != np.sign(vel), gains + 0.2, gains * 0.8).clip(0.01)
        vel = mom * vel - lr * gains * grad
        y = y + vel
        y -= y.mean(0)
    return y


def normalise(y: np.ndarray, margin: float = 0.03) -> np.ndarray:
    lo, hi = y.min(0), y.max(0)
    return margin + (1 - 2 * margin) * (y - lo) / np.where(hi > lo, hi - lo, 1)


def atlas(dna: np.ndarray, labels: list[str]) -> dict:
    logit = np.log(np.clip(dna, 0.02, 0.98) / (1 - np.clip(dna, 0.02, 0.98)))
    pc, explained = pca(logit)
    ts = tsne(logit)
    return {
        "method": "t-SNE (perplexity 30, PCA init) on per-trait logits of JevDNA; PCA kept for reference",
        "pca_explained_variance": [round(float(v), 4) for v in explained],
        "tsne": np.round(normalise(ts), 4).tolist(),
        "clusters": cluster_labels(normalise(ts), dna, labels),
        "pca": np.round(normalise(pc), 4).tolist(),
    }


def cluster_labels(xy: np.ndarray, dna: np.ndarray, labels: list[str], k: int = 9, seed: int = 0) -> list[dict]:
    """k-means on atlas coordinates; name each cluster by its most over-represented trait."""
    rng = np.random.default_rng(seed)
    centers = xy[rng.choice(len(xy), k, replace=False)]
    for _ in range(50):
        assign = ((xy[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        centers = np.array([xy[assign == c].mean(0) if (assign == c).any() else centers[c] for c in range(k)])
    mu, sd = dna.mean(0), dna.std(0) + 1e-6
    out = []
    for c in range(k):
        members = assign == c
        z = (dna[members].mean(0) - mu) / sd
        out.append({"x": round(float(centers[c, 0]), 4), "y": round(float(centers[c, 1]), 4),
                    "size": int(members.sum()), "label": labels[int(z.argmax())]})
    return out
