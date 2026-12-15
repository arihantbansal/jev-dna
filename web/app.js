"use strict";
// JevDNA web app. All ranking / information-gain math mirrors src/jev_dna/search.py.

const D = window.JEVDNA;
const META = D.index.meta;
const GL = D.index.glyphs;
const N = GL.length;
const TRAITS = META.traits;
const NT = TRAITS.length;
const TR = D.traces;
const ATLAS = D.atlas;
const LOGO_GLYPH = 948; // ground truth for the proof panel only; never a solver input
const EPS = 0.02;
const [IMG_W, IMG_H] = META.image_size;
const CELL = META.sprites.cell;
const COLS = META.sprites.cols;
const H0 = Math.log2(N);
const $ = (id) => document.getElementById(id);
const fmt = (x, d = 3) => Number(x).toFixed(d);
const clip = (p) => Math.min(1 - EPS, Math.max(EPS, p));

// ------------------------------------------------------------------ math
const P = new Float64Array(N * NT);
GL.forEach((g, i) => g.dna.forEach((v, j) => (P[i * NT + j] = clip(v))));
const rawDNA = (i) => GL[i].dna;

function loglik(q) {
  const qc = Array.from(q, clip);
  const s = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    let acc = 0;
    for (let j = 0; j < NT; j++) {
      const p = P[i * NT + j];
      acc += Math.log(qc[j] * p + (1 - qc[j]) * (1 - p));
    }
    s[i] = acc;
  }
  return s;
}
function argsortDesc(s) {
  const idx = Array.from({ length: N }, (_, i) => i);
  return idx.sort((a, b) => s[b] - s[a] || a - b);
}
function softmax(s) {
  let m = -Infinity;
  for (const v of s) if (v > m) m = v;
  const out = new Float64Array(s.length);
  let z = 0;
  for (let i = 0; i < s.length; i++) z += out[i] = Math.exp(s[i] - m);
  for (let i = 0; i < s.length; i++) out[i] /= z;
  return out;
}
function entropy(p) {
  let h = 0;
  for (const v of p) if (v > 0) h -= v * Math.log2(v);
  return h;
}
function infoGain(prior, j) {
  const yes = new Float64Array(N), no = new Float64Array(N);
  let py = 0;
  for (let i = 0; i < N; i++) {
    yes[i] = prior[i] * P[i * NT + j];
    no[i] = prior[i] - yes[i];
    py += yes[i];
  }
  for (let i = 0; i < N; i++) { yes[i] /= py; no[i] /= 1 - py; }
  return entropy(prior) - (py * entropy(yes) + (1 - py) * entropy(no));
}
function bayes(prior, j, a) {
  a = clip(a);
  const out = new Float64Array(N);
  let z = 0;
  for (let i = 0; i < N; i++) {
    const p = P[i * NT + j];
    z += out[i] = prior[i] * (a * p + (1 - a) * (1 - p));
  }
  for (let i = 0; i < N; i++) out[i] /= z;
  return out;
}

// ------------------------------------------------------------------ app state
const S = {
  live: false,
  tab: "logo",
  query: new Float64Array(NT),
  base: new Float64Array(NT),
  usage: null,
  queryLabel: "",
  perTab: {},
  scores: null,
  order: null,
  rank: new Int32Array(N),
  post: null,
  selected: null,
  view: 0,
  morph: 0,
  aki: null,
  reqSeq: 0,
  queryRaf: null,
  doodleRaf: null,
};

function cancelPendingAnimations() {
  S.reqSeq += 1;
  if (S.queryRaf !== null) { cancelAnimationFrame(S.queryRaf); S.queryRaf = null; }
  if (S.doodleRaf !== null) { cancelAnimationFrame(S.doodleRaf); S.doodleRaf = null; }
}

// ------------------------------------------------------------------ live API
async function api(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
  return j;
}
async function detectLive() {
  const badge = $("mode-badge");
  if (location.protocol.startsWith("http")) {
    try {
      const r = await fetch("/api/status");
      if (r.ok) S.live = (await r.json()).live;
    } catch (_) { /* static hosting: stay offline */ }
  }
  badge.textContent = S.live ? "● LIVE · jev-latest" : "● OFFLINE REPLAY · recorded live traces";
  badge.className = "badge " + (S.live ? "live" : "offline");
  document.querySelectorAll(".live-only").forEach((el) => (el.hidden = !S.live));
}

// ------------------------------------------------------------------ ranking
function setQuery(dna, { usage = null, label = "", animate = false, tab = S.tab, seq = null } = {}) {
  if (seq !== null && (seq !== S.reqSeq || tab !== S.tab)) return Promise.resolve();
  if (S.queryRaf !== null) { cancelAnimationFrame(S.queryRaf); S.queryRaf = null; }
  const mySeq = seq ?? ++S.reqSeq;
  S.base = Float64Array.from(dna);
  S.usage = usage;
  S.queryLabel = label;
  S.perTab[tab] = { dna: Float64Array.from(dna), usage, label };
  if (!animate) {
    S.query = Float64Array.from(dna);
    rerank();
    return Promise.resolve();
  }
  const from = Float64Array.from(S.query);
  const t0 = performance.now();
  return new Promise((resolve) => {
    const step = (now) => {
      if (mySeq !== S.reqSeq || S.tab !== tab) { S.queryRaf = null; resolve(); return; }
      const t = Math.min(1, (now - t0) / 650);
      const e = 1 - Math.pow(1 - t, 3);
      for (let j = 0; j < NT; j++) S.query[j] = from[j] + (dna[j] - from[j]) * e;
      rerank();
      if (t < 1) S.queryRaf = requestAnimationFrame(step);
      else { S.queryRaf = null; resolve(); }
    };
    S.queryRaf = requestAnimationFrame(step);
  });
}
function rerank() {
  const t0 = performance.now();
  S.scores = loglik(S.query);
  S.order = argsortDesc(S.scores);
  for (let r = 0; r < N; r++) S.rank[S.order[r]] = r;
  S.post = softmax(S.scores);
  const dt = performance.now() - t0;
  $("rank-timing").textContent = `re-ranked ${N.toLocaleString()} glyphs in ${dt.toFixed(2)} ms`;
  renderDNA();
  renderTabOutputs();
  requestDraw();
}

// ------------------------------------------------------------------ stage (wall <-> atlas)
const cv = $("stage-canvas");
const ctx = cv.getContext("2d");
const sprites = new Image();
sprites.src = "../" + META.sprites.path;
sprites.onload = () => requestDraw();
const posX = new Float32Array(N), posY = new Float32Array(N), posS = new Float32Array(N);
const delay = Float32Array.from({ length: N }, (_, i) => {
  const [x, y, w, h] = GL[i].bbox;
  return 0.32 * (((x + w / 2) / IMG_W) * 0.7 + ((y + h / 2) / IMG_H) * 0.3);
});
let W = 0, H = 0, DPR = 1, drawPending = false, morphAnim = null;

function resize() {
  const r = cv.getBoundingClientRect();
  DPR = Math.min(2, window.devicePixelRatio || 1);
  W = Math.round(r.width * DPR);
  H = Math.round(r.height * DPR);
  cv.width = W;
  cv.height = H;
  requestDraw();
}
function requestDraw() {
  if (drawPending) return;
  drawPending = true;
  requestAnimationFrame(() => { drawPending = false; draw(); });
}
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

function intensity(i) {
  if (S.tab === "aki" && S.aki) {
    const p = S.aki.post[i] / S.aki.maxPost;
    return 0.16 + 0.84 * Math.sqrt(p);
  }
  if (!S.order) return 0.6;
  const r = S.rank[i];
  return r < 12 ? 1 : 0.18 + 0.55 * Math.exp(-r / 110);
}
function highlightSet() {
  if (S.tab === "aki" && S.aki) return S.aki.top;
  return S.order ? S.order.slice(0, 12) : [];
}

function draw() {
  if (!W) return;
  ctx.clearRect(0, 0, W, H);
  const sx = W / IMG_W;
  const pad = 0.035;
  const m = S.morph;
  for (let i = 0; i < N; i++) {
    const [x, y, w, h] = GL[i].bbox;
    const wx = (x + w / 2) * sx, wy = (y + h / 2) * sx;
    const [ax0, ay0] = ATLAS.tsne[i];
    const ax = (pad + (1 - 2 * pad) * ax0) * W, ay = (pad + (1 - 2 * pad) * ay0) * H;
    const t = ease(Math.min(1, Math.max(0, m * 1.32 - delay[i])));
    const arc = Math.sin(Math.PI * t) * 0.06 * H;
    posX[i] = wx + (ax - wx) * t;
    posY[i] = wy + (ay - wy) * t - arc;
    posS[i] = CELL * sx * (1 - 0.28 * t);
  }
  if (m > 0.6) drawClusterLabels((m - 0.6) / 0.4, pad);
  if (!sprites.complete || !sprites.naturalWidth) return;
  const hi = highlightSet();
  const hiSet = new Set(hi);
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 0; i < N; i++) {
      const isHi = hiSet.has(i) || i === S.selected;
      if ((pass === 0) === isHi) continue;
      const s = posS[i];
      ctx.globalAlpha = isHi ? 1 : intensity(i);
      ctx.drawImage(sprites, (i % COLS) * CELL, Math.floor(i / COLS) * CELL, CELL, CELL, posX[i] - s / 2, posY[i] - s / 2, s, s);
    }
  }
  ctx.globalAlpha = 1;
  hi.forEach((i, r) => ring(i, r === 0 ? "#ffd166" : "#5ee6ff", r === 0 ? 2.6 : 1.4, r === 0));
  if (S.selected !== null) ring(S.selected, "#ffffff", 1.6, false);
}
function ring(i, color, lw, label) {
  const s = posS[i] * 0.62;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lw * DPR;
  ctx.shadowColor = color;
  ctx.shadowBlur = 12 * DPR;
  ctx.beginPath();
  ctx.arc(posX[i], posY[i], s, 0, Math.PI * 2);
  ctx.stroke();
  if (label) {
    ctx.shadowBlur = 0;
    ctx.fillStyle = color;
    ctx.font = `600 ${11 * DPR}px ui-monospace, Menlo, monospace`;
    ctx.fillText(`#1 · glyph ${i}`, posX[i] + s + 4 * DPR, posY[i] - s);
  }
  ctx.restore();
}
function drawClusterLabels(alpha, pad) {
  ctx.save();
  ctx.globalAlpha = alpha * 0.75;
  ctx.fillStyle = "#c8bfd8";
  ctx.font = `600 ${12 * DPR}px ui-sans-serif, -apple-system, sans-serif`;
  ctx.textAlign = "center";
  for (const c of ATLAS.clusters) {
    const x = (pad + (1 - 2 * pad) * c.x) * W, y = (pad + (1 - 2 * pad) * c.y) * H;
    ctx.fillText(`${c.label} (${c.size})`, x, y - 22 * DPR);
  }
  ctx.restore();
}
function setView(v) {
  S.view = v;
  $("view-wall").classList.toggle("on", v === 0);
  $("view-atlas").classList.toggle("on", v === 1);
  $("stage-hint").textContent = v === 0
    ? "1,458 real glyphs. Click one to inspect its DNA."
    : "Laid out by t-SNE on the 16 Jev probabilities only, with no pixel features.";
  const from = S.morph, t0 = performance.now(), dur = 1700;
  cancelAnimationFrame(morphAnim);
  const step = (now) => {
    const t = Math.min(1, (now - t0) / dur);
    S.morph = from + (v - from) * t;
    draw();
    if (t < 1) morphAnim = requestAnimationFrame(step);
  };
  morphAnim = requestAnimationFrame(step);
}
function glyphAt(evt) {
  const r = cv.getBoundingClientRect();
  const x = (evt.clientX - r.left) * DPR, y = (evt.clientY - r.top) * DPR;
  let best = null, bd = Infinity;
  for (let i = 0; i < N; i++) {
    const d = (posX[i] - x) ** 2 + (posY[i] - y) ** 2;
    if (d < bd) { bd = d; best = i; }
  }
  return best !== null && Math.sqrt(bd) < posS[best] * 0.6 ? best : null;
}
cv.addEventListener("mousemove", (e) => {
  const i = glyphAt(e);
  const tip = $("tooltip");
  if (i === null) { tip.hidden = true; return; }
  const r = cv.getBoundingClientRect();
  tip.hidden = false;
  tip.style.left = `${e.clientX - r.left}px`;
  tip.style.top = `${e.clientY - r.top}px`;
  const extra = S.tab === "aki" && S.aki
    ? `posterior ${(S.aki.post[i] * 100).toFixed(2)}%`
    : S.order ? `rank ${S.rank[i] + 1} · log L ${fmt(S.scores[i], 2)}` : "";
  tip.textContent = `glyph #${i} · ${extra}`;
});
cv.addEventListener("mouseleave", () => ($("tooltip").hidden = true));
cv.addEventListener("click", (e) => selectGlyph(glyphAt(e)));
function selectGlyph(i) {
  S.selected = i;
  renderDNA();
  renderTabOutputs();
  requestDraw();
}

// ------------------------------------------------------------------ DNA viewer / editor
const dnaRows = [];
function buildDNA() {
  const grid = $("dna-grid");
  TRAITS.forEach((t, j) => {
    const row = document.createElement("div");
    row.className = "trait";
    row.title = t.question.replace("{x}", "the icon");
    row.innerHTML = `<span class="name"></span><div class="slider"><div class="track"><div class="fill"></div></div><div class="mark"></div><input type="range" min="0" max="100" step="1" aria-label=""></div><span class="val"></span>`;
    row.querySelector(".name").textContent = t.label;
    const input = row.querySelector("input");
    input.setAttribute("aria-label", t.label);
    input.addEventListener("input", () => {
      S.query[j] = input.value / 100;
      if (S.tab === "aki" && S.aki && S.aki.witness) S.aki.witness[j] = S.query[j];
      rerank();
    });
    grid.appendChild(row);
    dnaRows.push({ row, fill: row.querySelector(".fill"), mark: row.querySelector(".mark"), input, val: row.querySelector(".val") });
  });
  $("dna-reset").addEventListener("click", () => {
    if (S.tab === "aki" && S.aki && S.aki.witness) S.aki.witness = Float64Array.from(S.aki.witness0);
    S.query = Float64Array.from(S.tab === "aki" && S.aki && S.aki.witness ? S.aki.witness : S.base);
    rerank();
  });
}
function renderDNA() {
  const cmp = S.selected !== null ? rawDNA(S.selected) : null;
  const asked = S.tab === "aki" && S.aki ? new Set(S.aki.asked) : new Set();
  dnaRows.forEach((r, j) => {
    const v = S.query[j];
    r.fill.style.width = `${v * 100}%`;
    r.input.value = Math.round(v * 100);
    r.val.textContent = fmt(v, 2);
    r.mark.style.display = cmp ? "block" : "none";
    if (cmp) r.mark.style.left = `${cmp[j] * 100}%`;
    r.row.classList.toggle("asked", asked.has(j));
  });
  const who = S.tab === "aki" ? "Witness DNA (sliders)" : `Query DNA${S.queryLabel ? ` for “${S.queryLabel}”` : ""} (sliders)`;
  $("dna-sub").textContent = `${who}${S.selected !== null ? ` vs. glyph #${S.selected} (cyan marker)` : ". Click a glyph to compare"}. Drag a slider and the wall re-ranks instantly.`;
  const mini = $("logo-mini");
  if (mini.children.length === 0) for (let j = 0; j < NT; j++) mini.appendChild(document.createElement("i"));
  const logoDNA = (S.perTab.logo && S.perTab.logo.dna) || new Float64Array(NT);
  Array.from(mini.children).forEach((el, j) => (el.style.height = `${4 + 60 * logoDNA[j]}px`));
}

// ------------------------------------------------------------------ shared result widgets
function thumb(i, size = 56, small = false) {
  const el = document.createElement("div");
  el.className = "thumb" + (small ? " s" : "");
  const sc = size / CELL;
  el.style.width = el.style.height = `${size}px`;
  el.style.backgroundSize = `${COLS * CELL * sc}px auto`;
  el.style.backgroundPosition = `${-(i % COLS) * size}px ${-Math.floor(i / COLS) * size}px`;
  el.title = `glyph #${i}`;
  return el;
}
function renderResults(el) {
  el.replaceChildren();
  if (!S.order) return;
  S.order.slice(0, 12).forEach((i, r) => {
    const card = document.createElement("div");
    card.className = "res" + (i === S.selected ? " sel" : "") + (i === LOGO_GLYPH ? " truth" : "");
    card.appendChild(thumb(i));
    const k = document.createElement("span");
    k.className = "k";
    k.textContent = `${r + 1}. #${i}`;
    const p = document.createElement("span");
    p.className = "p";
    p.textContent = `${(S.post[i] * 100).toFixed(1)}%`;
    card.append(k, p);
    card.addEventListener("click", () => selectGlyph(i));
    el.appendChild(card);
  });
}
function kv(k, v, hot = false, wide = false) {
  const d = document.createElement("div");
  d.className = "kv" + (wide ? " wide" : "");
  const a = document.createElement("span");
  a.className = "k";
  a.textContent = k;
  const b = document.createElement("span");
  b.className = "v" + (hot ? " hot" : "");
  b.textContent = v;
  d.append(a, b);
  return d;
}
function renderProof(el) {
  el.replaceChildren();
  if (!S.order) return;
  const top = S.order[0], second = S.order[1];
  const margin = S.scores[top] - S.scores[second];
  const r948 = S.rank[LOGO_GLYPH] + 1;
  el.append(
    kv("rank of logo glyph #948", `${r948} / ${N.toLocaleString()}`, r948 === 1),
    kv("#1 match", `#${top}`),
    kv("posterior #1", `${(S.post[top] * 100).toFixed(1)}%`),
    kv("margin #1 vs #2", `${fmt(margin, 3)} nats`),
    kv("likelihood ratio", `${Math.exp(margin).toFixed(2)}×`),
    kv("entropy", `${fmt(entropy(S.post), 2)} bits`),
  );
  if (S.usage) {
    el.append(
      kv("Jev calls", "1"),
      kv("input tokens", S.usage.input_tokens.toLocaleString()),
      kv("cost", `$${S.usage.cost_usd.toFixed(6)}`),
      kv("latency (recorded)", `${fmt(S.usage.latency_s, 2)} s`),
      kv("nouls", `${S.usage.questions}`),
      kv("model", S.usage.model),
    );
  }
  if (!arraysClose(S.query, S.base)) el.append(kv("note", "DNA edited by hand: ranking reflects your sliders", false, true));
}
function arraysClose(a, b) { for (let j = 0; j < NT; j++) if (Math.abs(a[j] - b[j]) > 1e-6) return false; return true; }

function renderTabOutputs() {
  if (S.tab === "logo") { renderProof($("logo-proof")); renderResults($("logo-results")); }
  if (S.tab === "text") { renderProof($("text-proof")); renderResults($("text-results")); }
  if (S.tab === "sketch") { renderProof($("sketch-proof")); renderResults($("sketch-results")); }
  if (S.tab === "aki") renderAki();
}

// ------------------------------------------------------------------ tabs
function switchTab(tab) {
  cancelPendingAnimations();
  if (S.aki && S.aki.timer) { clearInterval(S.aki.timer); S.aki.timer = null; }
  S.tab = tab;
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab));
  ["logo", "text", "sketch", "aki"].forEach((t) => ($(`tab-${t}`).hidden = t !== tab));
  if (tab === "aki") {
    if (!S.aki) newGame();
    S.query = Float64Array.from(S.aki.witness || new Float64Array(NT).fill(0.5));
    S.base = Float64Array.from(S.query);
    renderDNA();
    renderAki();
    requestDraw();
    return;
  }
  const q = S.perTab[tab];
  if (q) {
    S.base = Float64Array.from(q.dna);
    S.query = Float64Array.from(q.dna);
    S.usage = q.usage;
    S.queryLabel = q.label;
    rerank();
  } else {
    S.order = null;
    S.query = new Float64Array(NT).fill(0.5);
    S.usage = null;
    S.queryLabel = "";
    renderDNA();
    renderTabOutputs();
    requestDraw();
    if (tab === "text") replayText("typesafe");
    if (tab === "sketch") replayDoodle("iso_s");
  }
}

// ------------------------------------------------------------------ mode 1: decoupled logo
async function pngToB64(url) {
  const blob = await (await fetch(url)).blob();
  return await new Promise((res) => {
    const fr = new FileReader();
    fr.onload = () => res(String(fr.result).split(",")[1]);
    fr.readAsDataURL(blob);
  });
}
function replayLogo() {
  return setQuery(TR.logo.dna, { usage: TR.logo.usage, label: "TypeSafe logo (recorded)", animate: true });
}
async function liveLogo() {
  const originTab = S.tab;
  const seq = ++S.reqSeq;
  const btn = $("logo-live");
  btn.disabled = true;
  btn.textContent = "Asking Jev…";
  try {
    const r = await api("/api/dna", { image_png_b64: await pngToB64("../assets/typesafe_logo.png") });
    await setQuery(r.dna, { usage: r.usage, label: "TypeSafe logo (live)", animate: true, tab: originTab, seq });
  } catch (e) { if (seq === S.reqSeq && S.tab === originTab) alert(`Live query failed: ${e.message}`); }
  btn.disabled = false;
  btn.textContent = "Run live";
}
function verifyBlock(title, v) {
  const box = document.createElement("div");
  const h = document.createElement("h4");
  h.textContent = title;
  const th = document.createElement("div");
  th.className = "vthumbs";
  v.candidates.forEach((i) => th.appendChild(thumb(i, 30, true)));
  box.append(h, th);
  const keys = [...v.candidates.map((_, k) => `c${k}`), "none"];
  keys.forEach((k, idx) => {
    const p = v.choice_probabilities[k] ?? 0;
    const row = document.createElement("div");
    row.className = "vrow";
    row.innerHTML = `<span></span><div class="vbar"><i></i></div><span></span>`;
    row.children[0].textContent = k === "none" ? "none" : `#${v.candidates[idx]}`;
    row.querySelector("i").style.width = `${p * 100}%`;
    row.children[2].textContent = fmt(p, 2);
    box.appendChild(row);
  });
  const nl = document.createElement("div");
  nl.className = "note";
  nl.textContent = `same-design nouls: ${v.same_design_nouls.map((x, k) => `#${v.candidates[k]}=${fmt(x, 2)}`).join(" ")}`;
  const verdict = document.createElement("span");
  verdict.className = "verdict " + (v.abstained ? "no" : "ok");
  verdict.textContent = v.abstained ? "ABSTAIN (no match)" : `ACCEPT #${v.accepted_glyph}`;
  box.append(nl, verdict);
  return box;
}
function renderVerify(live = null) {
  const el = $("verify-box");
  el.replaceChildren();
  const g = document.createElement("div");
  g.className = "vgrid";
  g.append(
    verifyBlock("Recorded · top-5 of full index", TR.verification.with_target),
    verifyBlock("Recorded · #948 removed from index", TR.verification.target_removed),
  );
  el.appendChild(g);
  if (live) el.appendChild(verifyBlock("Live · current top-5", live));
}
async function liveVerify() {
  if (!S.order) return;
  const btn = $("verify-live");
  btn.disabled = true;
  try { renderVerify(await api("/api/verify", { candidates: S.order.slice(0, 5) })); }
  catch (e) { alert(`Live verification failed: ${e.message}`); }
  btn.disabled = false;
}

// ------------------------------------------------------------------ mode 2: text
function buildTextChips() {
  const box = $("text-chips");
  Object.entries(TR.text).forEach(([k, t]) => {
    const c = document.createElement("button");
    c.className = "chip";
    c.dataset.key = k;
    c.innerHTML = `<span></span> <small></small>`;
    c.children[0].textContent = t.query.length > 42 ? `${t.query.slice(0, 40)}…` : t.query;
    c.children[1].textContent = "recorded";
    c.title = t.query;
    c.addEventListener("click", () => replayText(k));
    box.appendChild(c);
  });
}
function replayText(k) {
  const t = TR.text[k];
  $("text-input").value = t.query;
  document.querySelectorAll("#text-chips .chip").forEach((c) => c.classList.toggle("on", c.dataset.key === k));
  return setQuery(t.dna, { usage: t.usage, label: t.query, animate: true });
}
$("text-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("text-input").value.trim();
  if (!text) return;
  const rec = Object.entries(TR.text).find(([, t]) => t.query.toLowerCase() === text.toLowerCase());
  if (!S.live) {
    if (rec) return replayText(rec[0]);
    alert("Offline replay: pick a recorded query, or run `uv run jev-dna serve` with TYPESAFE_API_KEY set for live text search.");
    return;
  }
  const originTab = S.tab;
  const seq = ++S.reqSeq;
  try {
    const r = await api("/api/dna", { text });
    if (seq !== S.reqSeq || S.tab !== originTab) return;
    document.querySelectorAll("#text-chips .chip").forEach((c) => c.classList.remove("on"));
    await setQuery(r.dna, { usage: r.usage, label: `${text} (live)`, animate: true, tab: originTab, seq });
  } catch (err) { if (seq === S.reqSeq && S.tab === originTab) alert(`Live query failed: ${err.message}`); }
});

// ------------------------------------------------------------------ mode 3: sketch
const sk = $("sketch");
const sctx = sk.getContext("2d");
const SK_COLOR = "rgb(255,32,140)";
function clearSketch() {
  sctx.fillStyle = "#000";
  sctx.fillRect(0, 0, sk.width, sk.height);
}
function strokeStyle(width) {
  sctx.strokeStyle = SK_COLOR;
  sctx.lineWidth = width * sk.width;
  sctx.lineCap = "round";
  sctx.lineJoin = "round";
}
(function sketchInput() {
  let drawing = false;
  const pt = (e) => {
    const r = sk.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * sk.width, ((e.clientY - r.top) / r.height) * sk.height];
  };
  sk.addEventListener("pointerdown", (e) => {
    drawing = true;
    sk.setPointerCapture(e.pointerId);
    strokeStyle(0.06);
    const [x, y] = pt(e);
    sctx.beginPath();
    sctx.moveTo(x, y);
    sctx.lineTo(x + 0.01, y);
    sctx.stroke();
  });
  sk.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    const [x, y] = pt(e);
    sctx.lineTo(x, y);
    sctx.stroke();
  });
  const end = () => (drawing = false);
  sk.addEventListener("pointerup", end);
  sk.addEventListener("pointercancel", end);
})();
function buildDoodleChips() {
  const box = $("doodle-chips");
  Object.entries(TR.doodles).forEach(([k, d]) => {
    const c = document.createElement("button");
    c.className = "chip";
    c.dataset.key = k;
    c.innerHTML = `<span></span> <small>recorded</small>`;
    c.children[0].textContent = d.label;
    c.addEventListener("click", () => replayDoodle(k));
    box.appendChild(c);
  });
}
function replayDoodle(k) {
  cancelPendingAnimations();
  const originTab = S.tab;
  const seq = S.reqSeq;
  const d = TR.doodles[k];
  document.querySelectorAll("#doodle-chips .chip").forEach((c) => c.classList.toggle("on", c.dataset.key === k));
  clearSketch();
  strokeStyle(d.width);
  const segs = [];
  d.strokes.forEach((s) => s.forEach((p, i) => segs.push([s, i])));
  const t0 = performance.now(), dur = 1100;
  return new Promise((resolve) => {
    const step = (now) => {
      if (seq !== S.reqSeq || S.tab !== originTab) { S.doodleRaf = null; resolve(); return; }
      const n = Math.floor(Math.min(1, (now - t0) / dur) * segs.length);
      clearSketch();
      strokeStyle(d.width);
      let shown = 0;
      for (const s of d.strokes) {
        sctx.beginPath();
        s.forEach(([x, y], i) => {
          if (shown++ > n) return;
          i === 0 ? sctx.moveTo(x * sk.width, y * sk.height) : sctx.lineTo(x * sk.width, y * sk.height);
        });
        sctx.stroke();
      }
      if (n < segs.length) S.doodleRaf = requestAnimationFrame(step);
      else {
        S.doodleRaf = null;
        setQuery(d.dna, { usage: d.usage, label: `${d.label} doodle`, animate: true, tab: originTab, seq }).then(resolve);
      }
    };
    S.doodleRaf = requestAnimationFrame(step);
  });
}
async function searchSketch() {
  if (!S.live) {
    alert("Offline replay: tap a recorded doodle, or run `uv run jev-dna serve` with TYPESAFE_API_KEY set to search your own sketch live.");
    return;
  }
  const originTab = S.tab;
  const seq = ++S.reqSeq;
  const btn = $("sketch-go");
  btn.disabled = true;
  btn.textContent = "Asking Jev…";
  try {
    const r = await api("/api/dna", { image_png_b64: sk.toDataURL("image/png").split(",")[1] });
    if (seq === S.reqSeq && S.tab === originTab) {
      document.querySelectorAll("#doodle-chips .chip").forEach((c) => c.classList.remove("on"));
      await setQuery(r.dna, { usage: r.usage, label: "your sketch (live)", animate: true, tab: originTab, seq });
    }
  } catch (e) { if (seq === S.reqSeq && S.tab === originTab) alert(`Live sketch query failed: ${e.message}`); }
  btn.disabled = false;
  btn.textContent = "Search sketch";
}

// ------------------------------------------------------------------ mode 4: Akinator
function newGame() {
  if (S.aki && S.aki.timer) { clearInterval(S.aki.timer); S.aki.timer = null; }
  const mode = $("aki-target").value;
  let target = null, witness = null, known = false;
  if (mode === "logo") { witness = Float64Array.from(TR.logo.dna); target = LOGO_GLYPH; known = true; }
  else if (mode === "948") { target = LOGO_GLYPH; known = true; }
  else if (mode === "selected") { target = S.selected ?? Math.floor(Math.random() * N); known = true; }
  else if (mode === "random") { target = Math.floor(Math.random() * N); }
  if (witness === null && target !== null) witness = Float64Array.from(rawDNA(target));
  S.aki = {
    mode, target, known, witness, witness0: witness ? Float64Array.from(witness) : null,
    post: new Float64Array(N).fill(1 / N), asked: [], hist: [H0], log: [], timer: null,
  };
  akiStats();
  if (S.tab === "aki") {
    S.query = Float64Array.from(witness || new Float64Array(NT).fill(0.5));
    S.base = Float64Array.from(S.query);
    renderDNA();
  }
  renderAki();
  requestDraw();
}
function akiStats() {
  const a = S.aki;
  let m = 0;
  for (const v of a.post) if (v > m) m = v;
  a.maxPost = m;
  a.top = argsortDesc(a.post).slice(0, 5);
}
function akiNext() {
  const a = S.aki;
  let best = null, bg = -1;
  for (let j = 0; j < NT; j++) {
    if (a.asked.includes(j)) continue;
    const g = infoGain(a.post, j);
    if (g > bg) { bg = g; best = j; }
  }
  return best === null ? null : { j: best, ig: bg };
}
function akiAnswer(j, value, ig) {
  const a = S.aki;
  a.post = bayes(a.post, j, value);
  a.asked.push(j);
  a.hist.push(entropy(a.post));
  a.log.push({ j, value, ig, h: a.hist[a.hist.length - 1] });
  akiStats();
  renderDNA();
  renderAki();
  requestDraw();
}
function renderAki() {
  const a = S.aki;
  if (!a) return;
  const h = a.hist[a.hist.length - 1];
  $("aki-bits").textContent = fmt(h, 2);
  $("aki-fill").style.width = `${(h / H0) * 100}%`;
  const leader = a.top[0];
  let tRank = null, tTies = 0;
  if (a.known) {
    const tp = a.post[a.target];
    tRank = 1;
    for (let i = 0; i < N; i++) {
      if (a.post[i] > tp + 1e-12) tRank++;
      else if (i !== a.target && Math.abs(a.post[i] - tp) <= 1e-12) tTies++;
    }
  }
  const tieLabel = tTies > 0 ? ` (tied with ${tTies.toLocaleString()})` : "";
  const live = a.post.reduce((n, v) => n + (v > 1e-3 ? 1 : 0), 0);
  $("aki-meta").innerHTML = "";
  $("aki-meta").append(
    document.createTextNode(`≈ ${Math.pow(2, h).toFixed(1)} effective candidates · ${live} above 0.1%`),
    document.createElement("br"),
    document.createTextNode(`leader #${leader} (${(a.post[leader] * 100).toFixed(1)}%)${tRank ? ` · target rank ${tRank}${tieLabel}` : ""}`),
  );
  // sparkline
  const sv = $("aki-spark");
  const pts = a.hist.map((v, i) => `${(i / NT) * 320},${70 - (v / H0) * 64 - 3}`).join(" ");
  sv.innerHTML = `<line x1="0" y1="67" x2="320" y2="67" stroke="#2a2238"/><polyline points="${pts}" fill="none" stroke="#ffd166" stroke-width="2"/>` +
    a.hist.map((v, i) => `<circle cx="${(i / NT) * 320}" cy="${70 - (v / H0) * 64 - 3}" r="2.5" fill="#ff2d8c"/>`).join("");
  // question / controls
  const q = $("aki-q"), ctl = $("aki-controls");
  q.replaceChildren();
  ctl.replaceChildren();
  const nx = akiNext();
  if (!nx) {
    q.appendChild(akiSummary(h, leader));
  } else {
    const t = document.createElement("div");
    t.className = "qmeta";
    t.textContent = `Q${a.asked.length + 1} · ${TRAITS[nx.j].label} · expected gain ${fmt(nx.ig, 3)} bits`;
    const txt = document.createElement("div");
    txt.className = "qtext";
    txt.textContent = TRAITS[nx.j].question.replace("{x}", "the hidden icon");
    q.append(t, txt);
    if (a.witness) {
      const w = document.createElement("div");
      w.className = "note";
      w.textContent = `Witness answers with its Jev DNA: ${fmt(a.witness[nx.j], 2)}`;
      q.appendChild(w);
      ctl.append(
        button("Ask", "primary", () => akiAnswer(nx.j, a.witness[nx.j], nx.ig)),
        button(a.timer ? "Pause" : "Auto-play", "ghost", () => toggleAuto()),
      );
    } else {
      [["Yes", 1], ["Probably", 0.75], ["Don't know", 0.5], ["Probably not", 0.25], ["No", 0]].forEach(([label, v]) =>
        ctl.appendChild(button(label, v === 1 || v === 0 ? "primary small" : "ghost small", () => akiAnswer(nx.j, v, nx.ig))));
    }
  }
  const hist = $("aki-history");
  hist.replaceChildren();
  a.log.forEach((e) => {
    const li = document.createElement("li");
    li.innerHTML = `<b></b> → <span></span>`;
    li.children[0].textContent = TRAITS[e.j].label;
    li.children[1].textContent = `${fmt(e.value, 2)} · IG ${fmt(e.ig, 3)} · H ${fmt(e.h, 2)} bits`;
    hist.appendChild(li);
  });
}
function akiSummary(h, leader) {
  const a = S.aki;
  const box = document.createElement("div");
  const p1 = document.createElement("div");
  p1.className = "qtext";
  const ok = a.known ? (leader === a.target ? "found the target ✓" : `target is rank ${1 + Array.prototype.filter.call(a.post, (v) => v > a.post[a.target]).length}`) : `my guess: glyph #${leader}`;
  p1.textContent = `All ${NT} traits asked: ${fmt(H0, 2)} → ${fmt(h, 2)} bits; ${ok}.`;
  box.appendChild(p1);
  if (a.mode === "random" && !a.revealed) {
    a.revealed = true;
    setTimeout(() => selectGlyph(a.target), 0);
  }
  if (a.mode === "random") {
    const r = document.createElement("div");
    r.className = "note";
    const tr = 1 + Array.prototype.filter.call(a.post, (v) => v > a.post[a.target]).length;
    r.textContent = `The hidden glyph was #${a.target} (rank ${tr} of ${N.toLocaleString()} in my posterior).`;
    box.appendChild(r);
  }
  if (a.mode === "logo") {
    const v = TR.verification.with_target;
    const witnessMatches = a.witness0 && arraysClose(a.witness0, TR.logo.dna) &&
      a.log.length === NT && a.log.every((e) => Math.abs(e.value - TR.logo.dna[e.j]) <= 1e-6);
    const candsMatch = a.top.length === v.candidates.length &&
      a.top.every((id, idx) => id === v.candidates[idx]);
    const n = document.createElement("div");
    n.className = "note";
    if (witnessMatches && candsMatch) {
      const pr = Object.values(v.choice_probabilities);
      const hc = entropy(pr);
      n.textContent = `Separate step-2 verification (recorded live on this exact top-5): 1 Jev Choice over these 5 crops + none picks #${v.accepted_glyph} at p=${fmt(v.choice_probabilities.c0, 2)} (6-way Choice entropy: ${fmt(hc, 2)} bits).`;
    } else {
      n.textContent = "Recorded step-2 verification is only valid for the unmodified logo witness and its recorded top-5 candidates; it is not shown for this edited run.";
    }
    box.appendChild(n);
  }
  const th = document.createElement("div");
  th.className = "vthumbs";
  a.top.forEach((i) => th.appendChild(thumb(i, 30, true)));
  box.appendChild(th);
  return box;
}
function toggleAuto() {
  const a = S.aki;
  if (a.timer) { clearInterval(a.timer); a.timer = null; renderAki(); return; }
  a.timer = setInterval(() => {
    const nx = akiNext();
    if (!nx) { clearInterval(a.timer); a.timer = null; renderAki(); return; }
    akiAnswer(nx.j, a.witness[nx.j], nx.ig);
  }, 520);
  renderAki();
}
function button(label, cls, fn) {
  const b = document.createElement("button");
  b.className = cls;
  b.textContent = label;
  b.addEventListener("click", fn);
  return b;
}

// ------------------------------------------------------------------ boot
function renderStats() {
  const ix = META.indexing;
  const items = [
    [N.toLocaleString(), "glyphs segmented"],
    [String(NT), "noul traits"],
    [ix.questions.toLocaleString(), `live nouls in ${ix.requests} calls`],
    [`${(ix.input_tokens / 1e6).toFixed(2)}M`, "input tokens"],
    [`$${ix.cost_usd.toFixed(4)}`, "to index the wall"],
    [`${TR.query_usage.requests}`, `demo queries ($${TR.query_usage.cost_usd.toFixed(4)})`],
    ["0", "embeddings · CLIP · pixel features"],
  ];
  const el = $("stats");
  items.forEach(([b, s]) => {
    const d = document.createElement("div");
    d.className = "stat";
    d.innerHTML = "<b></b><span></span>";
    d.children[0].textContent = b;
    d.children[1].textContent = s;
    el.appendChild(d);
  });
}
function boot() {
  renderStats();
  buildDNA();
  buildTextChips();
  buildDoodleChips();
  clearSketch();
  renderVerify();
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $("view-wall").addEventListener("click", () => setView(0));
  $("view-atlas").addEventListener("click", () => setView(1));
  $("logo-replay").addEventListener("click", replayLogo);
  $("logo-live").addEventListener("click", liveLogo);
  $("verify-live").addEventListener("click", liveVerify);
  $("sketch-clear").addEventListener("click", clearSketch);
  $("sketch-go").addEventListener("click", searchSketch);
  $("aki-new").addEventListener("click", newGame);
  $("aki-target").addEventListener("change", newGame);
  new ResizeObserver(resize).observe(cv);
  resize();
  detectLive();
  setTimeout(replayLogo, 350);
}
boot();
