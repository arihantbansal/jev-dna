# Jev DNA

An interpretable 16-trait visual embedding built from TypeSafe Jev `noul` probabilities.

![Jev DNA on the challenge wall](docs/wall.webp)

Jev has no embedding endpoint and outputs no free text — it answers typed questions with soft probabilities, and one request can ask many at once. Jev DNA asks 16 generic yes/no visual questions (`3D/isometric`, `curves`, `wireframe`, `radial petals`, `ring/donut`, etc.) about every glyph on the challenge wall, turning each glyph into a 16-number vector.

Any new query — a logo, a sentence, or a sketch — maps to those same 16 numbers in one Jev call without ever seeing the wall. Matching runs offline in under a millisecond, with an optional 1-call `choice + noul` check to accept or abstain.

## What works

- **Challenge wall:** decoupled reference logo, text description, and sketch all rank `#948` at `(1186, 614)` first out of 1,458 glyphs — even after neutralizing all 6 logo-shaped traits. The optional verifier accepts `#948` when present and abstains when `#948` is removed.
- **150 Lucide icons:** the exact same frozen 16 traits (no color-mask segmentation) index and search a random sample of public Lucide icons, verify inverted cross-style references, and abstain on held-out icons outside the set.

![Jev DNA running the same 16 frozen traits on 150 Lucide icons](docs/lucide.webp)

## Run it

```bash
uv sync
uv run pytest -q

cd web && pnpm install && pnpm build && cd ..
uv run jev-dna serve                        # offline replay on http://127.0.0.1:8765
TYPESAFE_API_KEY=... uv run jev-dna serve   # live Jev queries + verification
```

CLI:

```bash
uv run jev-dna akinator --interactive       # play 20 questions offline
uv run jev-dna text "a hollow donut ring"   # live search (requires TYPESAFE_API_KEY)
uv run jev-dna image path/to/icon.png       # live image search
uv run jev-dna index                        # re-index the wall (cached)
```

## Notes

- On the challenge wall alone, `#948` is already an outlier by aspect ratio — the real test of the embedding is cross-modal search, abstention, and the Lucide set.
- 16 coarse shape traits capture geometry, not fine object identity (geometric icons like `grid` and `octagon` rank first from text; semantic icons like `camera` and `turtle` miss).
- All recorded live calls (`jev-1.14.0`) and exact metrics live in `data/`. Total spend was ~$0.05.
- Lucide icons are redistributed under the Lucide ISC and Feather MIT licenses ([`data/lucide/LICENSE`](data/lucide/LICENSE)). Code is MIT ([`LICENSE`](LICENSE)).
