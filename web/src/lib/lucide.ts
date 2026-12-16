import index from "../../../data/lucide/dna_index.json";
import atlas from "../../../data/lucide/atlas.json";
import bench from "../../../data/lucide/benchmark.json";
import spritesUrl from "../../../data/lucide/sprites.png?url";
import { tween } from "./tween";

const EPS = 0.02;
const GLYPHS = index.glyphs;
const TRAITS = index.meta.traits;
const N = GLYPHS.length;
const NT = TRAITS.length;
const [IMG_W, IMG_H] = index.meta.image_size;
const { cell: CELL, cols: COLS } = index.meta.sprites;

type Metric = "agreement" | "manhattan";
type QueryItem =
  | { kind: "ref"; target: string; target_id: number; label: string; desc: string; dna: readonly number[]; verification: (typeof bench.reference)[number]["verification"] }
  | { kind: "text"; target: string; target_id: number; label: string; desc: string; dna: readonly number[] };

const QUERIES: QueryItem[] = [
  ...bench.reference.map((r) => ({
    kind: "ref" as const,
    target: r.target,
    target_id: r.target_id,
    label: r.target,
    desc: `Cross-style reference: ${r.style.replace("1.4x", "1.4×")}.`,
    dna: r.dna,
    verification: r.verification,
  })),
  ...bench.text.map((t) => ({
    kind: "text" as const,
    target: t.target,
    target_id: t.target_id,
    label: t.target,
    desc: `“${t.query}”`,
    dna: t.dna,
  })),
];

function scoreAll(q: readonly number[], metric: Metric) {
  const scores = new Float64Array(N);
  let max = -Infinity;
  for (let i = 0; i < N; i++) {
    const p = GLYPHS[i].dna;
    let s = 0;
    if (metric === "manhattan") {
      for (let j = 0; j < NT; j++) s -= Math.abs(q[j] - p[j]);
    } else {
      for (let j = 0; j < NT; j++) {
        const qj = Math.min(1 - EPS, Math.max(EPS, q[j]));
        const pj = Math.min(1 - EPS, Math.max(EPS, p[j]));
        s += Math.log(qj * pj + (1 - qj) * (1 - pj));
      }
    }
    scores[i] = s;
    if (s > max) max = s;
  }
  const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);
  return { order, scores };
}

function rankOf(order: number[], id: number) {
  return order.indexOf(id) + 1;
}

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const canvas = $<HTMLCanvasElement>("stage-canvas");
const ctx = canvas.getContext("2d")!;
const tooltip = $("tooltip");
const matchesEl = $("matches");
const dnaGrid = $("dna-grid");
const traitsCaption = $("traits-caption");
const resTitle = $("res-title");
const resSub = $("res-sub");
const resDesc = $("res-desc");
const resVerify = $("res-verify");
const chipBtns = [...document.querySelectorAll<HTMLButtonElement>(".qchip")];
const matchBtns = [...matchesEl.querySelectorAll<HTMLButtonElement>(".match")];
const sliderRows = [...dnaGrid.querySelectorAll<HTMLElement>(".trait")].map((row, j) => ({
  slider: row.querySelector<HTMLElement>(".slider")!,
  input: row.querySelector<HTMLInputElement>("input")!,
  val: row.querySelector<HTMLElement>(".val")!,
  j,
}));

const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const sprite = new Image();
sprite.src = spritesUrl;

let metric: Metric = "agreement";
let activeQueryIdx = 0;
let dna: number[] = [...QUERIES[0].dna];
let edited = false;
let selected: number | null = null;
let hovered: number | null = null;
let morph = 0;
let morphCtrl: AbortController | null = null;
let lastRanking = scoreAll(dna, metric);

// Normalized positions for grid and atlas views
const gridPos = GLYPHS.map((g) => [(g.bbox[0] + g.bbox[2] / 2) / IMG_W, (g.bbox[1] + g.bbox[3] / 2) / IMG_H]);
const atlasPos = atlas.tsne;

function resize() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}

function posOf(i: number, w: number, h: number): [number, number] {
  const padX = 28, padY = 24;
  const gx = gridPos[i][0] * w;
  const gy = gridPos[i][1] * h;
  const ax = padX + atlasPos[i][0] * (w - 2 * padX);
  const ay = padY + atlasPos[i][1] * (h - 2 * padY);
  return [gx + (ax - gx) * morph, gy + (ay - gy) * morph];
}

function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, w, h);
  if (!sprite.complete || !sprite.naturalWidth) return;

  const topSet = new Set(lastRanking.order.slice(0, 8));
  const lead = lastRanking.order[0];
  const targetId = edited ? null : QUERIES[activeQueryIdx].target_id;
  const sz = Math.max(22, Math.min(44, (w / COLS) * 0.62));

  // Cluster labels in atlas view
  if (morph > 0.35) {
    ctx.save();
    ctx.globalAlpha = Math.min(1, (morph - 0.35) / 0.65) * 0.5;
    ctx.fillStyle = "#a1a1aa";
    ctx.font = '500 11px Inter, -apple-system, sans-serif';
    ctx.textAlign = "center";
    const padX = 28, padY = 24;
    for (const c of atlas.clusters) {
      ctx.fillText(c.label, padX + c.x * (w - 2 * padX), padY + c.y * (h - 2 * padY) - 18);
    }
    ctx.restore();
  }

  for (let i = 0; i < N; i++) {
    const [cx, cy] = posOf(i, w, h);
    const sx = (i % COLS) * CELL;
    const sy = Math.floor(i / COLS) * CELL;
    const hi = topSet.has(i) || i === selected || i === hovered || i === targetId;
    ctx.globalAlpha = hi ? 1 : 0.34;
    ctx.drawImage(sprite, sx, sy, CELL, CELL, cx - sz / 2, cy - sz / 2, sz, sz);
  }
  ctx.globalAlpha = 1;

  const ring = (id: number, color: string, width: number, radiusDelta = 4) => {
    const [cx, cy] = posOf(id, w, h);
    ctx.beginPath();
    ctx.arc(cx, cy, sz / 2 + radiusDelta, 0, Math.PI * 2);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  };

  if (hovered != null && hovered !== lead && hovered !== selected) ring(hovered, "rgba(245,245,246,0.45)", 1.5, 4);
  ring(lead, "#f5f5f6", 2, 4);
  if (selected != null) ring(selected, "#f43f8e", 2, 7);
}

function setSpriteCell(el: HTMLElement, id: number) {
  el.style.setProperty("--col", String(id % COLS));
  el.style.setProperty("--row", String(Math.floor(id / COLS)));
}

function render() {
  lastRanking = scoreAll(dna, metric);
  const q = QUERIES[activeQueryIdx];
  const lead = lastRanking.order[0];
  const targetRank = rankOf(lastRanking.order, q.target_id);

  if (edited) {
    resTitle.textContent = GLYPHS[lead].name;
    resSub.textContent = `Top match (${metric === "agreement" ? "Agreement" : "Manhattan L1"}) · custom traits`;
    resDesc.textContent = "Traits edited manually.";
    resVerify.hidden = true;
  } else {
    resTitle.textContent = q.target;
    resSub.textContent = `Ranked #${targetRank} of ${N} (${metric === "agreement" ? "Agreement" : "Manhattan L1"})`;
    resDesc.textContent = q.desc;
    if (q.kind === "ref") {
      const v = q.verification;
      const probs = v.choice_probabilities as Record<string, number>;
      resVerify.hidden = false;
      resVerify.textContent = v.accepted_glyph === q.target_id
        ? `Verifier accepted ${q.target} (Choice p = ${Math.round((probs[v.choice] ?? 0) * 100)}%, Noul ${Math.max(...v.same_design_nouls).toFixed(2)}).`
        : `Verifier abstained on Agreement top-5 (target ranked #${rankOf(scoreAll(q.dna, "agreement").order, q.target_id)}; none p = ${Math.round((probs.none ?? 0) * 100)}%).`;
    } else {
      resVerify.hidden = true;
    }
  }

  matchBtns.forEach((btn, idx) => {
    const id = lastRanking.order[idx];
    btn.dataset.id = String(id);
    btn.classList.toggle("lead", idx === 0);
    btn.classList.toggle("sel", id === selected);
    btn.classList.toggle("target", !edited && id === q.target_id);
    const thumb = btn.querySelector<HTMLElement>(".thumb")!;
    setSpriteCell(thumb, id);
    btn.querySelector<HTMLElement>(".id")!.textContent = GLYPHS[id].name;
    btn.querySelector<HTMLElement>(".pct")!.textContent = `#${idx + 1}`;
  });

  dnaGrid.classList.toggle("comparing", selected != null);
  traitsCaption.textContent = selected == null
    ? "Adjust any of the 16 frozen traits to rerank all 150 Lucide icons."
    : `Comparing query traits against ${GLYPHS[selected].name} (pink markers).`;

  sliderRows.forEach(({ slider, input, val, j }) => {
    slider.style.setProperty("--v", String(dna[j]));
    if (selected != null) slider.style.setProperty("--mark", String(GLYPHS[selected].dna[j]));
    input.value = String(Math.round(dna[j] * 100));
    val.textContent = dna[j].toFixed(2);
  });

  draw();
}

function selectQuery(idx: number) {
  activeQueryIdx = idx;
  dna = [...QUERIES[idx].dna];
  edited = false;
  chipBtns.forEach((b, i) => b.setAttribute("aria-pressed", String(i === idx)));
  render();
}

chipBtns.forEach((btn, i) => btn.addEventListener("click", () => selectQuery(i)));

document.querySelectorAll<HTMLInputElement>('input[name="view"]').forEach((r) => {
  r.addEventListener("change", () => {
    const target = r.value === "atlas" ? 1 : 0;
    morphCtrl?.abort();
    if (reduced.matches) { morph = target; draw(); return; }
    morphCtrl = new AbortController();
    const start = morph;
    tween(520, (t) => { morph = start + (target - start) * t; draw(); }, morphCtrl.signal);
  });
});

document.querySelectorAll<HTMLInputElement>('input[name="metric"]').forEach((r) => {
  r.addEventListener("change", () => {
    metric = r.value as Metric;
    render();
  });
});

sliderRows.forEach(({ input, j }) => {
  input.addEventListener("input", () => {
    dna[j] = Number(input.value) / 100;
    edited = true;
    render();
  });
});

$("dna-reset").addEventListener("click", () => selectQuery(activeQueryIdx));

matchesEl.addEventListener("click", (ev) => {
  const btn = (ev.target as Element).closest<HTMLButtonElement>(".match");
  if (!btn) return;
  const id = Number(btn.dataset.id);
  selected = selected === id ? null : id;
  render();
});

function hitTest(ev: MouseEvent): number | null {
  const rect = canvas.getBoundingClientRect();
  const x = ev.clientX - rect.left, y = ev.clientY - rect.top;
  let best: number | null = null, bestD = 26 * 26;
  for (let i = 0; i < N; i++) {
    const [cx, cy] = posOf(i, rect.width, rect.height);
    const d = (cx - x) ** 2 + (cy - y) ** 2;
    if (d < bestD) { bestD = d; best = i; }
  }
  return best;
}

canvas.addEventListener("mousemove", (ev) => {
  const hit = hitTest(ev);
  if (hit !== hovered) { hovered = hit; draw(); }
  if (hit == null) { tooltip.hidden = true; return; }
  const rect = canvas.getBoundingClientRect();
  const r = rankOf(lastRanking.order, hit);
  tooltip.textContent = `${GLYPHS[hit].name} · #${r}`;
  tooltip.hidden = false;
  const x = Math.min(rect.width - 140, Math.max(8, ev.clientX - rect.left + 12));
  const y = Math.max(8, ev.clientY - rect.top - 28);
  tooltip.style.transform = `translate(${x}px, ${y}px)`;
});

canvas.addEventListener("mouseleave", () => {
  hovered = null;
  tooltip.hidden = true;
  draw();
});

canvas.addEventListener("click", (ev) => {
  const hit = hitTest(ev);
  selected = hit === selected ? null : hit;
  render();
});

sprite.addEventListener("load", draw);
new ResizeObserver(resize).observe(canvas);
resize();
render();
