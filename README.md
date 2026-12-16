# JevDNA

**Interpretable cross-modal visual embeddings and an interactive trait-space explorer, built from Jev `noul` judgments without a dedicated embedding API.**

Jev (`jev-latest` → `jev-1.14.0`) has no embedding endpoint and generates no free text. It answers typed questions with soft probabilities, and one request can carry many of them. JevDNA uses 16 generic yes/no visual questions as an explicit, human-readable coordinate system. Asking all 16 about every glyph on the puzzle wall (`assets/challenge.jpg`, 1,458 pink glyphs) turns each glyph into a 16-dimensional interpretable embedding ("Visual DNA"). Any query becomes the same 16 numbers in **one** Jev call, whether it is a reference image, a sentence, or a doodle. Matching then scores all 1,458 glyphs offline in under a millisecond under an independent-trait agreement model with a uniform prior.

No CLIP, no embedding endpoint, no pixel descriptors, no templates, no hole counting, and no logo-specific rules ([`traits.py`](src/jev_dna/traits.py)). The exact same frozen 16 traits also index and search an independent collection of **150 public Lucide icons** (white-on-black, zero color-mask segmentation) below.

## Results (measured live, `jev-1.14.0`)

The [offline replay tests](tests/test_offline_replay.py) locate the TypeSafe logo at pixel `(1186, 614)` in **glyph #948** and compare every bounding box with the recorded index. Segmentation, indexing, and ranking run without knowing the answer. We use #948 to score results, remove the target for the abstention check, and replay its Akinator self-witness game.

| Query (1 Jev call each, 16 nouls) | Rank of #948 / 1,458 | Margin #1 vs #2 | Model posterior of #1 | Input tokens | Latency |
|---|---|---|---|---|---|
| `typesafe_logo.png`, decoupled (never shown with the wall) | **1** | 0.543 nats (1.72×) | 31.1 % | 1,250 | 0.65 s |
| Text: *"a tall logo made of interlocking three-dimensional isometric boxes that together form a letter S, drawn as a thin wireframe outline…"* | **1** | 0.679 nats (1.97×) | 38.4 % | 800 | 0.64 s |
| Doodle: isometric S drawn from memory | **1** | 0.754 nats (2.12×) | 35.2 % | 1,083 | 0.30 s |
| Text: *"an isometric cube drawn inside a hexagon"* | 7 | top-12 are hex/iso cubes | | 777 | 0.63 s |
| Text: *"a four-petal flower"* / doodle: four-petal flower | 1458 / 1458 | top-8 are mostly clover/flower glyphs (clover doodle includes one ring-like glyph, #1124) | | 772 / 1,084 | |
| Text: *"a hollow circular donut ring"* / doodle: ring | 1458 / 1458 | top-8 are ring/donut glyphs (#230 has a small central mark) | | 773 / 1,084 | |
| Text: *"a solid five-pointed star"* | 1428 | the wall has no star; returns angular badges | | 774 | |

*(Separately observed during an interactive web smoke test, not committed as a trace: a second live logo query also ranked #948 #1 with a 0.509-nat margin; run-to-run noul variation was roughly ±0.03.)*

**Exhaustive 6-trait ablation & geometric baseline caveat.** Several traits (`is_3d_isometric`, `taller_than_wide`, `wireframe_hollow`, `interlocking_stacked`, `letter_like`, `multiple_windows`) overlap with the TypeSafe logo's visual structure. Neutralizing **all six** of them to `0.5` simultaneously still leaves **#948 ranked #1 / 1,458** on all three logo queries, and testing **every possible $\binom{16}{6} = 8,008$ six-trait subset** (verified in [`tests/test_offline_replay.py`](tests/test_offline_replay.py)) shows the retrieval is robust to dropping traits:

| Ablation (10 remaining traits, all 1,458 glyphs) | Named 6 dropped: rank / margin | All 8,008 six-trait drops: unique #1 | All 8,008 drops: top-5 (worst rank) |
|---|---|---|---|
| `typesafe_logo.png` (decoupled) | **#1** · 0.263 nats (1.30×) | **98.35%** (7,876 / 8,008) | **100.00%** (worst #5) |
| English text description | **#1** · 0.238 nats (1.27×) | **91.45%** (7,323 / 8,008) | **99.85%** (worst #8) |
| Doodle drawn from memory | **#1** · 0.213 nats (1.24×) | **100.00%** (8,008 / 8,008) | **100.00%** (worst #1) |

*Important baseline caveat:* On the challenge wall alone, glyph `#948` is already an extreme geometric outlier — it has the single highest bounding-box height/width ratio (`25×34 = 1.36` vs runner-up `1.308`, ranking #1 with zero Jev calls), and a query-free Euclidean outlier baseline (`‖p − mean(p)‖₂`) also ranks `#948` #1 on `7,726/8,008` six-trait ablations. The ablation therefore proves robustness to dropping traits, not that the challenge wall *requires* semantic retrieval. The stronger evidence for the 16-trait embedding is the unified cross-modal query interface (non-logo queries like flowers, donuts, cubes), the verification/abstention gate, and the independent 150-icon Lucide benchmark below.

**Honest caveat on margins & posteriors.** Because visual traits are correlated, normalized softmax weights are model-implied posteriors under an independence assumption rather than calibrated real-world probabilities. Against all 1,458 glyphs the runner-up is #823, another isometric hexagon icon, and the margin is 0.54–0.75 nats. The ranking is right, but the 16-trait vector alone is not decisive. That is why the optional verification step exists:

| Verification (1 call: 1 `choice` over top-5 crops + `none`, plus 5 companion "same design?" `noul`s) | Choice | Companion noul | Verdict |
|---|---|---|---|
| Top-5 from the full index | **#948 p = 0.97**, none 0.03 | #948 = 0.81, others ≤ 0.12 | **ACCEPT #948** |
| Same query with #948 removed from the index | **none p = 0.70** | max 0.27 | **ABSTAIN** |

The two verification calls used **2,553** (with target) and **2,552** (target removed) input tokens. In this optional step Jev sees the reference beside five isolated crops; it still never sees the wall.

**Akinator** (greedy question selection using a binary-answer expected information gain approximation; actual updates use soft witness answers clipped to `[0.02, 0.98]`, so individual realized steps can drop more than expected IG or occasionally increase entropy):

- Witness = live logo DNA: 1,458-glyph retrieval entropy drops **10.51 → 4.27 bits** after all 16 questions. #948 leads from question 3 onward (earlier steps have ties across identical trait buckets) and finishes at 31.1 % model posterior. Separately, the recorded 6-way verification `Choice` over the top-5 + `none` picks #948 at p = 0.97 (**0.19 bits** of 6-way Choice entropy — a separate distribution from the 1,458-glyph retrieval posterior).
- Witness = #948's own DNA: 10.51 → 2.85 bits.
- All 1,458 glyphs as self-witnesses: the target finishes top-1 in 14.7 % of games, top-5 in 34.9 %, top-20 in 58.5 % (median rank 14), with a mean final entropy of 9.50 bits. Most of the wall consists of near-identical donuts and flowers that 16 coarse traits cannot tell apart, **and** the agreement score `q·p + (1−q)(1−p)` is linear in `p` so a soft query value (e.g. `0.7`) scores higher against an extreme exemplar (`0.98`, score `0.692`) than against itself (`0.7`, score `0.58`). Because of that property, extreme glyph `#52` wins 203/1,458 self-witness games even though all 1,458 DNA vectors are distinct. Treat Guess as an interactive trait-space explorer rather than a unique-ID lookup; as shown on the Lucide benchmark below, Manhattan distance (`−Σ|q − p|`) avoids this extreme-exemplar pull.

## Independent generalization: 150 public Lucide icons (zero segmentation, same frozen 16 traits)

To test whether the 16 traits generalize outside the TypeSafe challenge wall (and without pink-mask segmentation), we sampled **150 single-word icons** deterministically (`random.Random(42)`) from [`lucide-static@1.93.0`](https://lucide.dev/) (ISC license; Feather-derived icons MIT — full upstream license in [`data/lucide/LICENSE`](data/lucide/LICENSE)), rendered them **white-on-black** via [`scripts/render_lucide.py`](scripts/render_lucide.py), and indexed all 150 with the **exact same frozen `traits.py`** (`25` Jev calls, `1.30 s` wall time, `$0.00491`). We then evaluated three splits (without editing traits):

1. **Cross-style reference queries (5 icons, `icons[5 + 30*i]`):** rendered inverted **dark-on-light** with **1.4× thicker stroke** (`data/lucide/refs/`), queried decoupled in 1 call each, then verified with Choice+Noul over Agreement top-5.
2. **Author-written text queries (15 icons, every 10th alphabetically):** written from icon names before indexing (author-written, not third-party tags — geometric phrases can overlap conceptually with `traits.py`), 1 call each.
3. **Absent holdouts (3 icons outside the 150-icon set, `random.Random(43)`: `atom`, `eye`, `spline`, `data/lucide/absent/`):** queried decoupled and passed through the Choice+Noul verifier over top-5 + `none`.

| Lucide split (150 icons, random chance Top-1 = 0.7%, Top-5 = 3.3%) | Metric | Top-1 | Top-5 | Top-10 | Median rank | MRR |
|---|---|---:|---:|---:|---:|---:|
| Cross-style inverted reference (5 icons) | Agreement | 3 / 5 | 4 / 5 | 5 / 5 | 1.0 | 0.68 |
| Cross-style inverted reference (5 icons) | Manhattan L1 | 4 / 5 | 5 / 5 | 5 / 5 | 1.0 | 0.90 |
| Author-written text (15 icons) | Agreement | 6 / 15 | 8 / 15 | 8 / 15 | 4.0 | 0.46 |
| Author-written text (15 icons) | Manhattan L1 | 6 / 15 | 9 / 15 | 10 / 15 | 2.0 | 0.51 |

- **Verification & abstention:** On the 5 cross-style references, the Choice+Noul verifier accepted **4 / 5** (`crosshair`, `helicopter`, `percent`, `terminal`) and cleanly abstained on `backpack` because Agreement ranked it #6 (just outside top-5; Manhattan L1 ranked `backpack` #1). On the 3 absent holdouts (`atom`, `eye`, `spline`), the verifier abstained on **3 / 3** (`choice = none`, `none p = 0.95–1.00`, `max noul ≤ 0.04`).
- **Metric comparison:** Manhattan L1 (`−Σ|q − p|`) improves aggregate retrieval (MRR and median rank) on these two small samples by avoiding the extreme-exemplar pull of agreement, though text Top-1 ties at 6/15 and individual queries go both ways (across all 20 queries, L1 improves 7, worsens 6, and ties 7).
- **Honest failures:** On the 15 text queries, geometric shapes hit #1 immediately (`blend`, `frame`, `grid`, `loader`, `octagon`, `soup`; `drill` #1 under L1), while semantic-category icons with generic silhouettes missed badly (`camera` ranked #30/#46 behind `joystick`, `computer`, `gamepad`; `turtle` ranked #33/#49 behind `wind`, `pointer`, `bean`). 16 coarse geometric traits capture visual structure, not fine-grained object identity.

## Cost

Committed artifacts in `data/` substantiate **310 live requests** and **1,305,195 input tokens** (**$0.05482** at $0.042 / 1M input tokens; `$0.05483` summing rounded phase subtotals; output tokens are free per [docs](https://docs.typesafe.ai/models)):

| Phase | Requests | Nouls / other | Input tokens | Cost (committed) |
|---|---|---|---|---|
| Index the wall (`data/dna_index.json`): 6 glyphs × 16 traits per request | 243 | 23,328 nouls | 1,136,692 | $0.04774 |
| Wall demo traces (`data/demo_traces.json`): logo, 5 texts, 3 doodles, 2 verifications | 11 | 154 nouls + 2 choices | 13,502 | $0.00057 |
| Index 150 Lucide icons (`data/lucide/dna_index.json`): 6 icons × 16 traits per request | 25 | 2,400 nouls | 116,931 | $0.00491 |
| Lucide benchmark (`data/lucide/benchmark.json`): 15 texts, 5 refs, 3 absent, 8 verifications | 31 | 408 nouls + 8 choices | 38,070 | $0.00161 |
| **Subtotal substantiated by committed traces** | **310** | | **1,305,195** | **$0.05482** |

Separately observed during development (not committed as traces): a 2-request dry run (5,926 input tokens, $0.00025) and a 3-request live web smoke test (≈4,600 input tokens, ≈$0.0002), bringing total development spend to ≈$0.0553 across ≈315 calls. Initial wall indexing took 29.8 s (observed live before moving CPU-bound PNG encoding to a worker thread in `indexer.py`, which has not been re-timed because batches were cached).

## Architecture

```
                        assets/challenge.jpg                         assets/typesafe_logo.png / English text / doodle
                                │                                                     │
  segment.py   pink mask → 2px dilation → connected components                      │
               → 1,458 glyph crops (neighbours masked out, 280px for Jev)            │
                                │                                                     │
  indexer.py   243 requests × (6 crops in state, 96 nouls)          client.py   1 request, 16 nouls   ← never contains
               cached per batch in data/cache/                                        │                the wall
                                │                                                     │
                   data/dna_index.json  (1,458 × 16 probs)                  query DNA q (16 probs)
                                └───────────────────────┬─────────────────────────────┘
  search.py         log L_i = Σ_j log(q_j p_ij + (1−q_j)(1−p_ij))   → ranking, posterior, margin
                    Akinator: argmax_j IG(j) = H(C) − E_a[H(C|a_j)]  → Bayes update, entropy collapse
                    verify:   1 choice (top-k + none) + k companion nouls → accept | abstain
  atlas.py          t-SNE on DNA logits (PCA init) + k-means cluster labels → data/atlas.json
  demo.py / cli.py  record traces → data/demo_traces.json
  serve.py          web/dist/ + POST /api/dna, /api/verify (live only when TYPESAFE_API_KEY is set)
  web/              Astro app importing data/*.json directly: wall ↔ atlas morph, trait sliders, 4 modes, math mirrored in TS
```

Probabilities are floored at 0.02 so a single overconfident trait can't veto a glyph. A `noul` near 0.5 contributes almost nothing to a match.

## Web app

```bash
cd web && pnpm install && pnpm build && cd ..   # type-checks, then builds web/dist/ from data/*.json
uv run jev-dna serve                            # http://127.0.0.1:8765, offline replay of the recorded traces
TYPESAFE_API_KEY=… uv run jev-dna serve         # same app, live Jev for logo, text, sketch and verification
cd web && pnpm dev                              # http://localhost:4321, offline replay with hot reload
```

The app imports `data/dna_index.json`, `data/demo_traces.json`, `data/atlas.json`, `data/sprites.png` and the logo straight from the repo, so there is no generated copy to keep in sync; rebuild after `jev-dna demo` or `jev-dna index`. The initial logo search is rendered at build time, so the first paint already shows the result.

- **Puzzle wall ↔ Semantic atlas:** all 1,458 real cropped glyphs fly from their wall coordinates into t-SNE clusters computed only from the 16 DNA probabilities. Clusters are labelled by their most over-represented trait. Hover to see a glyph's rank; click to compare its DNA.
- **Visual DNA editor:** 16 sliders hold the query vector, and a pink marker shows the selected glyph's DNA. Dragging a slider re-ranks the whole wall (0.3–0.4 ms in headless Chrome).
- **Logo match:** the decoupled query, the top match with its rank, posterior and likelihood ratio over the runner-up, the call's tokens, cost and latency, and the recorded accept and abstain verifications. Live mode adds a verify button for the current top-5.
- **Text:** five recorded queries, plus free text when live.
- **Sketch:** a pink-on-black pad, plus three recorded doodles that redraw stroke by stroke, then rank.
- **Akinator:** the target can be the TypeSafe logo, #948, a selected glyph, a random hidden glyph, or you as the witness. The panel shows live entropy, effective candidates (2^H), the expected-IG for the next question and the target's rank. Auto-play is available.
- **Lucide icons (`/lucide/`):** switches to the 150-icon Lucide generalization benchmark with Grid ↔ Semantic Atlas morph, Agreement vs Manhattan L1 toggle, all 5 cross-style reference queries, all 15 blind text queries, absent holdout abstention results, and the same 16 interactive trait sliders.

## Reproduce

```bash
uv sync
uv run pytest -q                                # 19 tests covering segmentation, Bayesian scoring, 8,008-subset ablation,
                                                # cache/request fingerprinting, Akinator, verifier, Lucide replay and dist confinement
uv run jev-dna segment --at 1186 614            # 1458 glyphs; glyph under (1186,614): 948  (scoring only)
uv run jev-dna akinator                         # offline Akinator with the recorded logo DNA as witness
uv run jev-dna akinator --interactive           # you answer: y / py / ? / pn / n

export TYPESAFE_API_KEY=…                       # live commands below
uv run jev-dna index --dry-run                  # 1 batch, prints usage (try this before changing --batch)
uv run jev-dna index                            # all 243 batches (reuses fingerprinted cache entries; re-indexing overwrites data/dna_index.json)
uv run jev-dna demo                             # logo/text/doodle/verify traces + atlas
uv run python scripts/render_lucide.py          # download lucide-static@1.93.0 and render 158 PNGs into data/cache/lucide_pngs
uv run jev-dna lucide                           # index & evaluate all 150 Lucide icons -> data/lucide/
uv run jev-dna text "a hollow circular donut ring"
uv run jev-dna image path/to/reference.png
```

The key is read only from the `TYPESAFE_API_KEY` environment variable. Nothing in the repo stores it, and `data/cache/` (raw responses) is gitignored.

## Files

| Path | What |
|---|---|
| `src/jev_dna/segment.py` | Wall segmentation, masked crops, Jev-sized PNGs, sprite sheet |
| `src/jev_dna/traits.py` | The 16 generic visual trait questions |
| `src/jev_dna/client.py` | Async Jev client (retry and backoff on 429/5xx/529) and request builders |
| `src/jev_dna/indexer.py` | Batched, cached, concurrent wall indexing → `data/dna_index.json`, `data/sprites.png` |
| `src/jev_dna/search.py` | Bayesian matching, information-gain Akinator, Choice+Noul verifier |
| `src/jev_dna/atlas.py` | PCA + exact t-SNE + cluster labels on DNA only |
| `src/jev_dna/demo.py` | Records the live demo traces |
| `src/jev_dna/cli.py`, `serve.py` | CLI and zero-dependency HTTP server |
| `data/` | Live index, traces, atlas, sprites |
| `web/` | Astro app: `src/pages/index.astro`, components in `src/components/`, client logic in `src/lib/` |
