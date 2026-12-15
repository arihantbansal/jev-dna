# JevDNA

**Zero-embedding cross-modal visual search and an information-theoretic Akinator, built entirely from Jev `noul` judgments.**

Jev (`jev-latest` → `jev-1.14.0`) has no embedding endpoint and generates no free text. It answers typed questions with soft probabilities, and one request can carry many of them. JevDNA treats 16 generic yes/no visual questions as a coordinate system. It asks all 16 about every glyph on the puzzle wall (`assets/challenge.jpg`, 1,458 pink glyphs), which turns each glyph into a 16-dimensional probability vector, its "Visual DNA". Any query becomes the same 16 numbers in **one** Jev call, whether it is a reference image, a sentence, or a doodle. Matching then scores all 1,458 glyphs offline in under a millisecond under an independent-trait agreement model with a uniform prior.

No CLIP, no embeddings, no pixel descriptors, no templates, no hole counting, and no logo-specific rules ([`traits.py`](src/jev_dna/traits.py)).

## Results (measured live, `jev-1.14.0`)

Ground truth: the TypeSafe logo glyph is **#948**, the glyph under pixel `(1186, 614)`. That coordinate and id never enter segmentation, indexing, or retrieval ranking, and [`tests/test_offline_replay.py`](tests/test_offline_replay.py) fails if any solver module mentions them. Outside the solver, `#948` is used in three explicitly labeled places: (1) scoring retrieval ranks, (2) removing `#948` to build the negative-control abstention check, and (3) the optional explicit `#948` self-witness preset in Akinator.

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

**6-trait ablation (defending against trait-selection bias).** Several traits (`is_3d_isometric`, `taller_than_wide`, `wireframe_hollow`, `interlocking_stacked`, `letter_like`, `multiple_windows`) overlap with the TypeSafe logo's visual structure. Neutralizing **all six** of them to `0.5` simultaneously (tested automatically in [`tests/test_offline_replay.py`](tests/test_offline_replay.py)) still leaves **#948 ranked #1 / 1,458** on all three logo queries:

| Ablated query (10 remaining generic traits only) | Rank of #948 / 1,458 | Margin #1 vs #2 |
|---|---|---|
| `typesafe_logo.png` (decoupled) | **1** | 0.263 nats (1.30×) |
| English text description | **1** | 0.238 nats (1.27×) |
| Doodle drawn from memory | **1** | 0.213 nats (1.24×) |

**Honest caveat on margins & posteriors.** Because visual traits are correlated, normalized softmax weights are model-implied posteriors under an independence assumption rather than calibrated real-world probabilities. Against all 1,458 glyphs the runner-up is #823, another isometric hexagon icon, and the margin is 0.54–0.75 nats. The ranking is right, but the 16-trait vector alone is not decisive. That is why the optional verification step exists:

| Verification (1 call: 1 `choice` over top-5 crops + `none`, plus 5 companion "same design?" `noul`s) | Choice | Companion noul | Verdict |
|---|---|---|---|
| Top-5 from the full index | **#948 p = 0.97**, none 0.03 | #948 = 0.81, others ≤ 0.12 | **ACCEPT #948** |
| Same query with #948 removed from the index | **none p = 0.70** | max 0.27 | **ABSTAIN** |

The two verification calls used **2,553** (with target) and **2,552** (target removed) input tokens. In this optional step Jev sees the reference beside five isolated crops; it still never sees the wall.

**Akinator** (greedy question selection using a binary-answer expected information gain approximation; actual updates use soft witness answers clipped to `[0.02, 0.98]`, so individual realized steps can drop more than expected IG or occasionally increase entropy):

- Witness = live logo DNA: 1,458-glyph retrieval entropy drops **10.51 → 4.27 bits** after all 16 questions. #948 leads from question 3 onward (earlier steps have ties across identical trait buckets) and finishes at 31.1 % model posterior. Separately, the recorded 6-way verification `Choice` over the top-5 + `none` picks #948 at p = 0.97 (**0.19 bits** of 6-way Choice entropy — a separate distribution from the 1,458-glyph retrieval posterior).
- Witness = #948's own DNA: 10.51 → 2.85 bits.
- All 1,458 glyphs as self-witnesses: the target finishes top-1 in 14.7 % of games, top-5 in 34.9 %, top-20 in 58.5 % (median rank 14), with a mean final entropy of 9.50 bits. Most of the wall consists of near-identical donuts and flowers that 16 coarse traits cannot tell apart. Distinctive glyphs like the logo separate well. We report this number rather than hide it.

## Cost

Committed artifacts in `data/` substantiate **254 live requests** and **1,150,194 input tokens** (**$0.04831** at $0.042 / 1M input tokens; output tokens are free per [docs](https://docs.typesafe.ai/models)):

| Phase | Requests | Nouls / other | Input tokens | Cost (committed) |
|---|---|---|---|---|
| Index the wall (`data/dna_index.json`): 6 glyphs × 16 traits per request | 243 | 23,328 nouls | 1,136,692 | $0.04774 |
| Demo traces (`data/demo_traces.json`): logo, 5 texts, 3 doodles, 2 verifications | 11 | 154 nouls + 2 choices | 13,502 | $0.00057 |
| **Subtotal substantiated by committed traces** | **254** | | **1,150,194** | **$0.04831** |

Separately observed during development (not committed as traces): a 2-request dry run (5,926 input tokens, $0.00025) and a 3-request live web smoke test (≈4,600 input tokens, ≈$0.0002), bringing total development spend to ≈$0.049 across 259 calls. Initial wall indexing took 29.8 s (observed live before moving CPU-bound PNG encoding to a worker thread in `indexer.py`, which has not been re-timed because batches were cached).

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

## Reproduce

```bash
uv sync
uv run pytest                                   # 38 tests: segmentation, Bayes scoring, info-gain math,
                                                # abstention logic, offline-replay integrity, no-ground-truth check
uv run python scripts/fetch_assets.py           # verifies asset checksums (restores with --from DIR / --url-base URL)
uv run jev-dna segment --at 1186 614            # 1458 glyphs; glyph under (1186,614): 948  (scoring only)
uv run jev-dna akinator                         # offline Akinator with the recorded logo DNA as witness
uv run jev-dna akinator --interactive           # you answer: y / py / ? / pn / n

export TYPESAFE_API_KEY=…                       # live commands below
uv run jev-dna index --dry-run                  # 1 batch, prints usage (try this before changing --batch)
uv run jev-dna index                            # all 243 batches (cached; re-runs are free)
uv run jev-dna demo                             # logo/text/doodle/verify traces + atlas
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
