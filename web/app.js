"use strict";
// Jev DNA web app. All ranking / information-gain math mirrors src/jev_dna/search.py.

const D = window.JEVDNA;
const META = D.index.meta;
const GL = D.index.glyphs;
const N = GL.length;
const TRAITS = META.traits;
const NT = TRAITS.length;
const TR = D.traces;
const ATLAS = D.atlas;
const LOGO_GLYPH = 948; // ground truth for scoring the logo search only; never a solver input
const EPS = 0.02;
const [IMG_W, IMG_H] = META.image_size;
const CELL = META.sprites.cell;
const COLS = META.sprites.cols;
const ROWS = Math.ceil(N / COLS);
const SPRITE_URL = "../" + META.sprites.path;
const H0 = Math.log2(N);
const NF = N.toLocaleString("en-US");
const REST_ALPHA = 0.45;
const ABLATED = ["is_3d_isometric", "taller_than_wide", "wireframe_hollow", "interlocking_stacked", "letter_like", "multiple_windows"]
  .map((k) => TRAITS.findIndex((t) => t.key === k));
const TEXT_LABELS = { typesafe: "TypeSafe logo", cube: "Isometric cube", flower: "Four-petal flower", donut: "Donut ring", star: "Star" };
const DOODLE_LABELS = { iso_s: "Isometric S", clover: "Flower", ring: "Donut" };
const $ = (id) => document.getElementById(id);
const fmt = (x, d = 3) => Number(x).toFixed(d);
const clip = (p) => Math.min(1 - EPS, Math.max(EPS, p));
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const reduced = () => reducedMotion.matches;

// cubic-bezier(0.32, 0.72, 0, 1), the same curve as --ease
const EASE = (() => {
  const [x1, y1, x2, y2] = [0.32, 0.72, 0, 1];
  const bx = (u) => 3 * x1 * u * (1 - u) ** 2 + 3 * x2 * u * u * (1 - u) + u ** 3;
  const by = (u) => 3 * y1 * u * (1 - u) ** 2 + 3 * y2 * u * u * (1 - u) + u ** 3;
  return (t) => {
    if (t <= 0) return 0;
    if (t >= 1) return 1;
    let lo = 0, hi = 1, u = t;
    for (let k = 0; k < 24; k++) {
      u = (lo + hi) / 2;
      if (bx(u) < t) lo = u; else hi = u;
    }
    return by(u);
  };
})();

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
function ablate(dna) {
  const q = Float64Array.from(dna);
  ABLATED.forEach((j) => (q[j] = 0.5));
  return q;
}
function rankOf(scores, i) {
  let r = 1;
  for (let k = 0; k < N; k++) if (scores[k] > scores[i]) r++;
  return r;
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
  hover: null,
  showAll: false,
  view: 0,
  morph: 0,
  aki: null,
  akiMode: "logo",
  reqSeq: 0,
  queryRaf: null,
  doodleRaf: null,
};

function cancelPendingAnimations() {
  S.reqSeq += 1;
  if (S.queryRaf !== null) { cancelAnimationFrame(S.queryRaf); S.queryRaf = null; }
  if (S.doodleRaf !== null) { cancelAnimationFrame(S.doodleRaf); S.doodleRaf = null; }
}
function notice(mode, text) {
  const el = $(`${mode}-msg`);
  if (el) el.textContent = text;
}

// ------------------------------------------------------------------ formatting
const WORDS = ["First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth", "Tenth"];
function ordinal(n) {
  if (n <= WORDS.length) return WORDS[n - 1];
  const s = n % 100 >= 11 && n % 100 <= 13 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th";
  return `${n.toLocaleString("en-US")}${s}`;
}
function pct(p) {
  if (p >= 0.995) return "100%";
  if (p < 0.001) return "<0.1%";
  return `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`;
}

// ------------------------------------------------------------------ segmented control
function segmented(el, onChange) {
  const ind = el.querySelector(".seg-ind");
  const btns = [...el.querySelectorAll("button")];
  let value = null;
  const place = () => {
    const b = btns.find((x) => x.dataset.value === value);
    if (!b || !b.offsetWidth) return;
    ind.style.width = `${b.offsetWidth}px`;
    ind.style.transform = `translateX(${b.offsetLeft}px)`;
  };
  const set = (v, silent = false) => {
    value = v;
    btns.forEach((b) => {
      const on = b.dataset.value === v;
      b.classList.toggle("on", on);
      b.setAttribute("aria-selected", String(on));
      b.tabIndex = on ? 0 : -1;
    });
    place();
    if (!silent) onChange(v);
  };
  btns.forEach((b, k) => {
    b.addEventListener("click", () => { if (b.dataset.value !== value) set(b.dataset.value); });
    b.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!d) return;
      e.preventDefault();
      const next = btns[(k + d + btns.length) % btns.length];
      next.focus();
      set(next.dataset.value);
    });
  });
  new ResizeObserver(place).observe(el);
  requestAnimationFrame(() => requestAnimationFrame(() => el.classList.add("ready")));
  return { set, place };
}

// ------------------------------------------------------------------ live API
async function api(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
  return j;
}
async function detectLive() {
  if (location.protocol.startsWith("http")) {
    try {
      const r = await fetch("/api/status");
      if (r.ok) S.live = (await r.json()).live;
    } catch (_) { /* static hosting: stay offline */ }
  }
  $("status-title").textContent = S.live ? "Live connection" : "Recorded examples";
  $("status-caption").textContent = S.live ? "Searches run on Jev as you make them." : "Custom searches require a live connection.";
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
  if (!animate || reduced()) {
    S.query = Float64Array.from(dna);
    rerank();
    return Promise.resolve();
  }
  const from = Float64Array.from(S.query);
  const t0 = performance.now();
  return new Promise((resolve) => {
    const step = (now) => {
      if (mySeq !== S.reqSeq || S.tab !== tab) { S.queryRaf = null; resolve(); return; }
      const t = Math.min(1, (now - t0) / 420);
      const e = EASE(t);
      for (let j = 0; j < NT; j++) S.query[j] = from[j] + (dna[j] - from[j]) * e;
      rerank();
      if (t < 1) S.queryRaf = requestAnimationFrame(step);
      else { S.queryRaf = null; resolve(); }
    };
    S.queryRaf = requestAnimationFrame(step);
  });
}
function rerank() {
  S.scores = loglik(S.query);
  S.order = argsortDesc(S.scores);
  for (let r = 0; r < N; r++) S.rank[S.order[r]] = r;
  S.post = softmax(S.scores);
  renderDNA();
  renderTabOutputs();
  requestDraw();
}

// ------------------------------------------------------------------ stage (wall <-> atlas)
const cv = $("stage-canvas");
const ctx = cv.getContext("2d");
const sprites = new Image();
sprites.src = SPRITE_URL;
sprites.onload = () => requestDraw();
const posX = new Float32Array(N), posY = new Float32Array(N), posS = new Float32Array(N);
let W = 0, H = 0, DPR = 1, drawPending = false, morphAnim = null;
const PAD = 0.035;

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
const shownCount = () => (S.showAll ? 12 : 8);
function akiRanked() {
  return S.aki && S.aki.asked.length ? S.aki.ranked : [];
}
function leader() {
  if (S.tab === "aki") return akiRanked()[0] ?? null;
  return S.order ? S.order[0] : null;
}
function intensity(i) {
  if (S.tab === "aki" && S.aki) {
    if (!S.aki.asked.length) return REST_ALPHA;
    return 0.2 + 0.8 * Math.sqrt(S.aki.post[i] / S.aki.maxPost);
  }
  if (!S.order) return REST_ALPHA;
  return S.rank[i] < shownCount() ? 1 : REST_ALPHA;
}

function draw() {
  if (!W) return;
  ctx.clearRect(0, 0, W, H);
  const sx = W / IMG_W;
  const t = S.morph;
  for (let i = 0; i < N; i++) {
    const [x, y, w, h] = GL[i].bbox;
    const wx = (x + w / 2) * sx, wy = (y + h / 2) * sx;
    const [ax0, ay0] = ATLAS.tsne[i];
    const ax = (PAD + (1 - 2 * PAD) * ax0) * W, ay = (PAD + (1 - 2 * PAD) * ay0) * H;
    posX[i] = wx + (ax - wx) * t;
    posY[i] = wy + (ay - wy) * t;
    posS[i] = CELL * sx * (1 - 0.28 * t);
  }
  if (t > 0.5) drawClusterLabels((t - 0.5) / 0.5);
  if (!sprites.complete || !sprites.naturalWidth) return;
  ctx.imageSmoothingQuality = "high";
  const alpha = Float32Array.from({ length: N }, (_, i) => intensity(i));
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 0; i < N; i++) {
      if ((pass === 1) !== (alpha[i] > REST_ALPHA)) continue;
      const s = posS[i];
      ctx.globalAlpha = alpha[i];
      ctx.drawImage(sprites, (i % COLS) * CELL, Math.floor(i / COLS) * CELL, CELL, CELL, posX[i] - s / 2, posY[i] - s / 2, s, s);
    }
  }
  ctx.globalAlpha = 1;
  const lead = leader();
  if (S.hover !== null && S.hover !== lead && S.hover !== S.selected) ring(S.hover, "rgba(245, 245, 246, 0.6)", 1, 0, false);
  if (lead !== null) ring(lead, "#f5f5f6", 1.5, 0, true);
  if (S.selected !== null) ring(S.selected, "#f43f8e", 1.5, S.selected === lead ? 4 : 0, true);
}
function ring(i, color, lw, grow, separate) {
  const r = posS[i] * 0.62 + grow * DPR;
  ctx.beginPath();
  ctx.arc(posX[i], posY[i], r, 0, Math.PI * 2);
  if (separate) {
    ctx.strokeStyle = "#000000";
    ctx.lineWidth = (lw + 3) * DPR;
    ctx.stroke();
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = lw * DPR;
  ctx.stroke();
}
function drawClusterLabels(alpha) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.fillStyle = "#85858f";
  ctx.font = `500 ${12 * DPR}px Inter, -apple-system, BlinkMacSystemFont, sans-serif`;
  ctx.textAlign = "center";
  for (const c of ATLAS.clusters) {
    const x = (PAD + (1 - 2 * PAD) * c.x) * W, y = (PAD + (1 - 2 * PAD) * c.y) * H;
    ctx.fillText(c.label, x, y - 22 * DPR);
  }
  ctx.restore();
}
function setView(v) {
  S.view = v;
  $("stage-hint").textContent = v === 0 ? "Click a glyph to compare its traits." : "Arranged by trait similarity, not pixels.";
  cancelAnimationFrame(morphAnim);
  if (reduced()) { S.morph = v; requestDraw(); return; }
  const from = S.morph, t0 = performance.now(), dur = 520;
  const step = (now) => {
    const t = Math.min(1, (now - t0) / dur);
    S.morph = from + (v - from) * EASE(t);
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
function setHover(i) {
  if (S.hover === i) return;
  S.hover = i;
  document.querySelectorAll("#matches .match").forEach((m) => m.classList.toggle("hover", Number(m.dataset.id) === i));
  requestDraw();
}
cv.addEventListener("mousemove", (e) => {
  const i = glyphAt(e);
  const tip = $("tooltip");
  setHover(i);
  if (i === null) { tip.hidden = true; return; }
  const r = cv.getBoundingClientRect();
  tip.hidden = false;
  tip.style.left = `${e.clientX - r.left}px`;
  tip.style.top = `${e.clientY - r.top}px`;
  const extra = S.tab === "aki" && S.aki
    ? pct(S.aki.post[i])
    : S.order ? `${ordinal(S.rank[i] + 1)} of ${NF}` : "";
  tip.textContent = extra ? `#${i} · ${extra}` : `#${i}`;
});
cv.addEventListener("mouseleave", () => { $("tooltip").hidden = true; setHover(null); });
cv.addEventListener("click", (e) => selectGlyph(glyphAt(e)));
function selectGlyph(i) {
  S.selected = i;
  renderDNA();
  renderTabOutputs();
  requestDraw();
}

// ------------------------------------------------------------------ trait editor
const dnaRows = [];
function buildDNA() {
  const grid = $("dna-grid");
  TRAITS.forEach((t, j) => {
    const row = document.createElement("div");
    row.className = "trait";
    row.title = t.question.replace("{x}", "the glyph");
    row.innerHTML = `<span class="name"></span><div class="slider"><div class="rail-in"><div class="track"><div class="fill"></div></div><div class="mark"></div></div><input type="range" min="0" max="100" step="1"></div><span class="val"></span>`;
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
    notice(S.tab, "");
    rerank();
  });
}
function renderDNA() {
  const cmp = S.selected !== null ? rawDNA(S.selected) : null;
  const guessing = S.tab === "aki" && S.aki;
  const asked = guessing ? new Set(S.aki.asked) : new Set();
  $("traits").classList.toggle("guessing", Boolean(guessing));
  dnaRows.forEach((r, j) => {
    const v = S.query[j];
    r.fill.style.width = `${v * 100}%`;
    r.input.value = Math.round(v * 100);
    r.val.textContent = fmt(v, 2);
    r.mark.hidden = !cmp;
    if (cmp) r.mark.style.left = `${cmp[j] * 100}%`;
    r.row.classList.toggle("asked", asked.has(j));
  });
  const lead = guessing ? "Adjust a trait to change the witness's answers." : "Adjust a trait to reorder the matches.";
  $("traits-caption").textContent = cmp ? `${lead} Pink marks #${S.selected}.` : lead;
}

// ------------------------------------------------------------------ shared result widgets
function thumb(i, cls = "thumb") {
  const el = document.createElement("div");
  el.className = cls;
  paintThumb(el, i);
  return el;
}
function paintThumb(el, i) {
  if (i === null || i === undefined) { el.style.backgroundImage = "none"; el.removeAttribute("title"); return; }
  el.style.backgroundImage = `url("${SPRITE_URL}")`;
  el.style.backgroundSize = `${COLS * 100}% ${ROWS * 100}%`;
  el.style.backgroundPosition = `${((i % COLS) / (COLS - 1)) * 100}% ${(Math.floor(i / COLS) / (ROWS - 1)) * 100}%`;
  el.title = `#${i}`;
}
function renderMatches() {
  const aki = S.tab === "aki" && S.aki;
  const ids = (aki ? akiRanked() : S.order || []).slice(0, shownCount());
  const prob = aki ? S.aki.post : S.post;
  const el = $("matches");
  $("matches-title").textContent = aki ? "Top candidates" : "Top matches";
  $("matches-more").textContent = S.showAll ? "Show top 8" : "Show all 12";
  $("matches-more").hidden = ids.length === 0;
  const empty = $("matches-empty");
  empty.hidden = ids.length > 0;
  empty.textContent = aki ? "Answer a question to rank candidates." : "Choose an example to see matches.";
  el.replaceChildren();
  ids.forEach((i, r) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "match" + (r === 0 ? " lead" : "") + (i === S.selected ? " sel" : "") + (i === S.hover ? " hover" : "");
    b.dataset.id = i;
    b.setAttribute("aria-label", `Glyph ${i}, ${ordinal(r + 1).toLowerCase()}, ${pct(prob[i])}`);
    const cap = document.createElement("span");
    cap.className = "match-cap";
    cap.innerHTML = `<span></span><span class="pct"></span>`;
    cap.children[0].textContent = `#${i}`;
    cap.children[1].textContent = pct(prob[i]);
    b.append(thumb(i), cap);
    b.addEventListener("mouseenter", () => setHover(i));
    b.addEventListener("mouseleave", () => setHover(null));
    b.addEventListener("focus", () => setHover(i));
    b.addEventListener("blur", () => setHover(null));
    b.addEventListener("click", () => selectGlyph(i === S.selected ? null : i));
    el.appendChild(b);
  });
}
function arraysClose(a, b) { for (let j = 0; j < NT; j++) if (Math.abs(a[j] - b[j]) > 1e-6) return false; return true; }

function renderResult(mode) {
  const el = $(`${mode}-result`);
  const top = S.order ? S.order[0] : null;
  paintThumb($(`${mode}-win`), top);
  el.replaceChildren();
  if (top === null) return;
  const id = document.createElement("span");
  id.className = "result-id";
  id.textContent = `#${top}`;
  const rank = document.createElement("span");
  rank.className = "result-rank";
  const r948 = S.rank[LOGO_GLYPH] + 1;
  rank.textContent = mode === "logo" && r948 !== 1 ? `#${LOGO_GLYPH} is ${ordinal(r948).toLowerCase()} of ${NF}` : `First of ${NF}`;
  const cap = document.createElement("span");
  cap.className = "caption";
  const lr = Math.exp(S.scores[top] - S.scores[S.order[1]]);
  const edited = !arraysClose(S.query, S.base) ? " · Edited traits" : "";
  cap.textContent = `${pct(S.post[top])} probability · ${lr.toFixed(2)}× the runner-up${edited}`;
  el.append(id, rank, cap);
}

function renderTabOutputs() {
  if (S.tab === "aki") renderAki();
  else renderResult(S.tab);
  renderMatches();
  renderUsage();
}
function renderUsage() {
  const u = S.tab === "aki" ? null : S.usage;
  const ix = META.indexing;
  const index = `The wall was indexed once with ${ix.requests} Jev calls, 16 traits per glyph.`;
  $("method-note").textContent = u
    ? `${index} This search used 1 call (${u.input_tokens.toLocaleString("en-US")} input tokens, ${fmt(u.latency_s, 2)} s, $${u.cost_usd.toFixed(6)}).`
    : index;
}

// ------------------------------------------------------------------ modes
const MODES = ["logo", "text", "sketch", "aki"];
function switchTab(tab) {
  cancelPendingAnimations();
  if (S.aki && S.aki.timer) { clearInterval(S.aki.timer); S.aki.timer = null; }
  S.tab = tab;
  MODES.forEach((t) => ($(`mode-${t}`).hidden = t !== tab));
  if (tab === "aki") {
    if (!S.aki) newGame();
    S.query = Float64Array.from(S.aki.witness || new Float64Array(NT).fill(0.5));
    S.base = Float64Array.from(S.query);
    renderDNA();
    renderTabOutputs();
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

// ------------------------------------------------------------------ logo
async function pngToB64(url) {
  const blob = await (await fetch(url)).blob();
  return await new Promise((res) => {
    const fr = new FileReader();
    fr.onload = () => res(String(fr.result).split(",")[1]);
    fr.readAsDataURL(blob);
  });
}
function replayLogo() {
  notice("logo", "");
  return setQuery(TR.logo.dna, { usage: TR.logo.usage, label: "TypeSafe logo (recorded)", animate: true });
}
async function liveLogo() {
  const originTab = S.tab;
  const seq = ++S.reqSeq;
  const btn = $("logo-live");
  btn.disabled = true;
  btn.textContent = "Searching…";
  notice("logo", "");
  try {
    const r = await api("/api/dna", { image_png_b64: await pngToB64("../assets/typesafe_logo.png") });
    await setQuery(r.dna, { usage: r.usage, label: "TypeSafe logo (live)", animate: true, tab: originTab, seq });
  } catch (e) { if (seq === S.reqSeq && S.tab === originTab) notice("logo", `Live search failed: ${e.message}`); }
  btn.disabled = false;
  btn.textContent = "Search live";
}
function testAblation() {
  if (S.tab !== "logo") modeSeg.set("logo");
  cancelPendingAnimations();
  S.perTab.logo = { dna: Float64Array.from(TR.logo.dna), usage: TR.logo.usage, label: "TypeSafe logo (recorded)" };
  S.base = Float64Array.from(TR.logo.dna);
  S.usage = TR.logo.usage;
  S.queryLabel = "TypeSafe logo (recorded)";
  S.query = ablate(TR.logo.dna);
  rerank();
  notice("logo", "Six logo-shaped traits set to 0.50. Reset traits to restore them.");
}
function verifyBlock(title, v) {
  const box = document.createElement("div");
  box.className = "verify";
  const nouls = v.same_design_nouls;
  const h = document.createElement("p");
  h.className = "v-title";
  h.textContent = `${title} — ${v.abstained ? "No match" : `#${v.accepted_glyph} selected`}`;
  const d = document.createElement("p");
  d.className = "v-detail";
  if (v.abstained) {
    d.textContent = `none ${fmt(v.choice_probabilities.none ?? 0, 2)} · max companion ${fmt(Math.max(...nouls), 2)}`;
  } else {
    const k = v.candidates.indexOf(v.accepted_glyph);
    d.textContent = `${fmt(v.choice_probabilities[`c${k}`] ?? 0, 2)} · companion ${fmt(nouls[k], 2)}`;
  }
  const th = document.createElement("div");
  th.className = "vthumbs";
  v.candidates.forEach((i) => th.appendChild(thumb(i, "thumb" + (i === v.accepted_glyph ? " chosen" : ""))));
  box.append(h, d, th);
  return box;
}
function renderVerify(live = null) {
  const el = $("verify-box");
  el.replaceChildren(
    verifyBlock("Logo present", TR.verification.with_target),
    verifyBlock("Logo removed", TR.verification.target_removed),
  );
  if (live) el.appendChild(verifyBlock("Live top 5", live));
}
async function liveVerify() {
  if (!S.order) return;
  const btn = $("verify-live");
  btn.disabled = true;
  try { renderVerify(await api("/api/verify", { candidates: S.order.slice(0, 5) })); }
  catch (e) {
    const p = document.createElement("p");
    p.className = "caption";
    p.textContent = `Live verification failed: ${e.message}`;
    renderVerify();
    $("verify-box").appendChild(p);
  }
  btn.disabled = false;
}
function renderAblationNote() {
  const r = rankOf(loglik(ablate(TR.logo.dna)), LOGO_GLYPH);
  $("ablation-note").textContent = `With the six logo-shaped traits set to 0.50, #${LOGO_GLYPH} still ranks ${ordinal(r).toLowerCase()} of ${NF}.`;
}

// ------------------------------------------------------------------ text
const TEXT_ORDER = ["typesafe", "cube", "flower", "donut", "star"].filter((k) => TR.text[k]);
function buildTextChips() {
  const box = $("text-chips");
  TEXT_ORDER.forEach((k) => {
    const c = document.createElement("button");
    c.type = "button";
    c.className = "chip";
    c.dataset.key = k;
    c.textContent = TEXT_LABELS[k] || TR.text[k].query;
    c.title = TR.text[k].query;
    c.addEventListener("click", () => replayText(k));
    box.appendChild(c);
  });
}
function replayText(k) {
  const t = TR.text[k];
  $("text-input").value = t.query;
  notice("text", "");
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
    notice("text", "Custom searches require a live connection. Choose a recorded example.");
    return;
  }
  const originTab = S.tab;
  const seq = ++S.reqSeq;
  notice("text", "");
  try {
    const r = await api("/api/dna", { text });
    if (seq !== S.reqSeq || S.tab !== originTab) return;
    document.querySelectorAll("#text-chips .chip").forEach((c) => c.classList.remove("on"));
    await setQuery(r.dna, { usage: r.usage, label: `${text} (live)`, animate: true, tab: originTab, seq });
  } catch (err) { if (seq === S.reqSeq && S.tab === originTab) notice("text", `Live search failed: ${err.message}`); }
});

// ------------------------------------------------------------------ sketch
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
    document.querySelectorAll("#doodle-chips .chip").forEach((c) => c.classList.remove("on"));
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
const DOODLE_ORDER = ["iso_s", "clover", "ring"].filter((k) => TR.doodles[k]);
function buildDoodleChips() {
  const box = $("doodle-chips");
  DOODLE_ORDER.forEach((k) => {
    const c = document.createElement("button");
    c.type = "button";
    c.className = "chip";
    c.dataset.key = k;
    c.textContent = DOODLE_LABELS[k] || TR.doodles[k].label;
    c.addEventListener("click", () => replayDoodle(k));
    box.appendChild(c);
  });
}
function paintDoodle(d, n) {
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
}
function replayDoodle(k) {
  cancelPendingAnimations();
  const originTab = S.tab;
  const seq = S.reqSeq;
  const d = TR.doodles[k];
  notice("sketch", "");
  document.querySelectorAll("#doodle-chips .chip").forEach((c) => c.classList.toggle("on", c.dataset.key === k));
  const total = d.strokes.reduce((n, s) => n + s.length, 0);
  const finish = () => setQuery(d.dna, { usage: d.usage, label: `${d.label} doodle`, animate: true, tab: originTab, seq });
  if (reduced()) { paintDoodle(d, total); return finish(); }
  const t0 = performance.now(), dur = 900;
  return new Promise((resolve) => {
    const step = (now) => {
      if (seq !== S.reqSeq || S.tab !== originTab) { S.doodleRaf = null; resolve(); return; }
      const n = Math.floor(Math.min(1, (now - t0) / dur) * total);
      paintDoodle(d, n);
      if (n < total) S.doodleRaf = requestAnimationFrame(step);
      else { S.doodleRaf = null; finish().then(resolve); }
    };
    S.doodleRaf = requestAnimationFrame(step);
  });
}
async function searchSketch() {
  if (!S.live) {
    notice("sketch", "Custom searches require a live connection. Choose a recorded doodle.");
    return;
  }
  const originTab = S.tab;
  const seq = ++S.reqSeq;
  const btn = $("sketch-go");
  btn.disabled = true;
  btn.textContent = "Searching…";
  notice("sketch", "");
  try {
    const r = await api("/api/dna", { image_png_b64: sk.toDataURL("image/png").split(",")[1] });
    if (seq === S.reqSeq && S.tab === originTab) {
      document.querySelectorAll("#doodle-chips .chip").forEach((c) => c.classList.remove("on"));
      await setQuery(r.dna, { usage: r.usage, label: "your sketch (live)", animate: true, tab: originTab, seq });
    }
  } catch (e) { if (seq === S.reqSeq && S.tab === originTab) notice("sketch", `Live search failed: ${e.message}`); }
  btn.disabled = false;
  btn.textContent = "Search";
}

// ------------------------------------------------------------------ guess (information-gain Akinator)
function newGame() {
  if (S.aki && S.aki.timer) { clearInterval(S.aki.timer); S.aki.timer = null; }
  const mode = S.akiMode;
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
    renderTabOutputs();
  }
  requestDraw();
}
function akiStats() {
  const a = S.aki;
  let m = 0;
  for (const v of a.post) if (v > m) m = v;
  a.maxPost = m;
  const ord = argsortDesc(a.post);
  a.top = ord.slice(0, 5);
  a.ranked = ord.slice(0, 12);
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
  renderTabOutputs();
  requestDraw();
}
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function renderAki() {
  const a = S.aki;
  if (!a) return;
  const h = a.hist[a.hist.length - 1];
  $("aki-bits").textContent = `${fmt(H0, 2)} → ${fmt(h, 2)} bits`;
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
  const tieLabel = tTies > 0 ? `, tied with ${tTies.toLocaleString("en-US")}` : "";
  const eff = Math.pow(2, h);
  const parts = [`About ${eff >= 100 ? Math.round(eff).toLocaleString("en-US") : eff.toFixed(1)} glyphs remain`];
  if (a.asked.length) parts.push(`leader #${leader} at ${pct(a.post[leader])}`);
  if (tRank) parts.push(`target ranks ${ordinal(tRank).toLowerCase()}${tieLabel}`);
  $("aki-meta").textContent = parts.join(" · ");

  const q = $("aki-q"), ctl = $("aki-controls");
  q.replaceChildren();
  ctl.replaceChildren();
  const nx = akiNext();
  if (!nx) {
    q.append(...akiSummary(h, leader));
    ctl.append(button("Restart", "btn", newGame));
    return;
  }
  q.append(
    el("span", "caption", `Question ${a.asked.length + 1} of ${NT} · ${TRAITS[nx.j].label} · ${fmt(nx.ig, 2)} bits expected`),
    el("p", "", TRAITS[nx.j].question.replace("{x}", "the hidden glyph")),
  );
  if (a.witness) {
    q.append(el("span", "caption", `The witness answers ${fmt(a.witness[nx.j], 2)}.`));
    ctl.append(
      button("Ask", "btn primary", () => akiAnswer(nx.j, a.witness[nx.j], nx.ig)),
      button(a.timer ? "Pause" : "Auto-play", "btn", () => toggleAuto()),
      button("Restart", "btn", newGame),
    );
  } else {
    [["Yes", 1], ["Probably", 0.75], ["Unsure", 0.5], ["Probably not", 0.25], ["No", 0]].forEach(([label, v]) =>
      ctl.appendChild(button(label, "btn", () => akiAnswer(nx.j, v, nx.ig))));
    ctl.append(button("Restart", "btn", newGame));
  }
}
function akiSummary(h, leader) {
  const a = S.aki;
  const out = [];
  const tr = a.known || a.mode === "random" ? 1 + Array.prototype.filter.call(a.post, (v) => v > a.post[a.target]).length : null;
  const verdict = a.known
    ? (leader === a.target ? "Found the target." : `The target ranks ${ordinal(tr).toLowerCase()}.`)
    : `Best guess: #${leader}.`;
  out.push(el("p", "", `All ${NT} traits asked. ${verdict}`));
  if (a.mode === "random" && !a.revealed) {
    a.revealed = true;
    setTimeout(() => selectGlyph(a.target), 0);
  }
  if (a.mode === "random") out.push(el("span", "caption", `The hidden glyph was #${a.target}, ${ordinal(tr).toLowerCase()} of ${NF}.`));
  if (a.mode === "logo") {
    const v = TR.verification.with_target;
    const witnessMatches = a.witness0 && arraysClose(a.witness0, TR.logo.dna) &&
      a.log.length === NT && a.log.every((e) => Math.abs(e.value - TR.logo.dna[e.j]) <= 1e-6);
    const candsMatch = a.top.length === v.candidates.length &&
      a.top.every((id, idx) => id === v.candidates[idx]);
    if (witnessMatches && candsMatch) {
      const hc = entropy(Object.values(v.choice_probabilities));
      out.push(el("span", "caption",
        `Recorded verification on this exact top 5: one Jev choice over the 5 crops and none picked #${v.accepted_glyph} at ${fmt(v.choice_probabilities.c0, 2)}. ` +
        `Its 6-way choice entropy is ${fmt(hc, 2)} bits, separate from the ${fmt(h, 2)}-bit retrieval entropy over ${NF} glyphs.`));
    } else {
      out.push(el("span", "caption", "Recorded verification applies only to the unedited logo witness and its recorded top 5, so it is not shown for this run."));
    }
  }
  return out;
}
function toggleAuto() {
  const a = S.aki;
  if (a.timer) { clearInterval(a.timer); a.timer = null; renderAki(); return; }
  a.timer = setInterval(() => {
    if (S.aki !== a || S.tab !== "aki") { clearInterval(a.timer); a.timer = null; return; }
    const nx = akiNext();
    if (!nx) { clearInterval(a.timer); a.timer = null; renderAki(); return; }
    akiAnswer(nx.j, a.witness[nx.j], nx.ig);
  }, 520);
  renderAki();
}
function button(label, cls, fn) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = cls;
  b.textContent = label;
  b.addEventListener("click", fn);
  return b;
}

// ------------------------------------------------------------------ boot
const viewSeg = segmented($("view-seg"), (v) => setView(v === "atlas" ? 1 : 0));
const modeSeg = segmented($("mode-seg"), (v) => switchTab(v));
const akiSeg = segmented($("aki-seg"), (v) => { S.akiMode = v; newGame(); });
function boot() {
  viewSeg.set("wall", true);
  modeSeg.set("logo", true);
  akiSeg.set("logo", true);
  buildDNA();
  buildTextChips();
  buildDoodleChips();
  clearSketch();
  renderVerify();
  renderAblationNote();
  renderTabOutputs();
  $("logo-replay").addEventListener("click", replayLogo);
  $("logo-live").addEventListener("click", liveLogo);
  $("verify-live").addEventListener("click", liveVerify);
  $("sketch-clear").addEventListener("click", () => {
    clearSketch();
    document.querySelectorAll("#doodle-chips .chip").forEach((c) => c.classList.remove("on"));
  });
  $("sketch-go").addEventListener("click", searchSketch);
  $("ablate").addEventListener("click", testAblation);
  $("matches-more").addEventListener("click", () => { S.showAll = !S.showAll; renderMatches(); requestDraw(); });
  new ResizeObserver(resize).observe(cv);
  resize();
  detectLive();
  replayLogo();
}
boot();
