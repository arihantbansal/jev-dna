// Client wiring. The page is server-rendered in its initial state (recorded logo search); this module
// keeps it in sync as the user searches, edits traits and plays Guess.
import { COLS, DOODLE_EXAMPLES, GLYPHS, N, NT, TEXT_EXAMPLES, TRAITS, logoUrl, traces, type Search, type Verification } from "./data";
import { count, describeVerification, fixed, ordinal, pct, searchSummary, usageNote } from "./format";
import { H0, ablate, entropy, rankAll, type Ranking } from "./math";
import { REST_ALPHA, createStage } from "./stage";
import { tween } from "./tween";
import * as guess from "./guess";

type Tab = "logo" | "text" | "sketch" | "aki";
type SearchTab = Exclude<Tab, "aki">;
type Doodle = (typeof DOODLE_EXAMPLES)[number];

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const neutral = () => new Float64Array(NT).fill(0.5);

const state = {
  live: false,
  tab: "logo" as Tab,
  query: Float64Array.from(traces.logo.dna) as Float64Array,
  searches: { logo: { dna: traces.logo.dna, usage: traces.logo.usage } } as Partial<Record<SearchTab, Search>>,
  ranking: rankAll(traces.logo.dna) as Ranking | null,
  selected: null as number | null,
  hover: null as number | null,
  showAll: false,
  target: "logo" as guess.Target,
  game: null as guess.Game | null,
  autoPlay: false,
};

// Each user action owns the animations, replays, live requests and auto-play it starts. Starting another
// action (or switching tab) aborts them, so a late result can never land in the wrong place.
let work = new AbortController();
let verifyCtrl = new AbortController();
function resetLiveVerify() {
  verifyCtrl.abort();
  verifyCtrl = new AbortController();
  const block = document.getElementById("verify-live-result");
  if (block) block.hidden = true;
  const err = document.getElementById("verify-error");
  if (err) err.textContent = "";
}
function startWork(): AbortSignal {
  work.abort();
  work = new AbortController();
  resetLiveVerify();
  return work.signal;
}

const activeGame = () => (state.tab === "aki" ? state.game : null);
const shownCount = () => (state.showAll ? 12 : 8);

function notice(tab: Tab, text: string) {
  if (tab !== "aki") $(`${tab}-msg`).textContent = text;
}

// ------------------------------------------------------------------ stage
const canvas = $<HTMLCanvasElement>("stage-canvas");
const tooltip = $("tooltip");
const stage = createStage(canvas, () => {
  const game = activeGame();
  const r = state.ranking;
  const shown = shownCount();
  let alpha: (i: number) => number = () => REST_ALPHA;
  let lead: number | null = null;
  if (game) {
    lead = game.ranked[0] ?? null;
    if (lead !== null) {
      const max = game.post[lead];
      alpha = (i) => 0.2 + 0.8 * Math.sqrt(game.post[i] / max);
    }
  } else if (r) {
    lead = r.order[0];
    alpha = (i) => (r.rank[i] < shown ? 1 : REST_ALPHA);
  }
  return { alpha, lead, selected: state.selected, hover: state.hover };
});

canvas.addEventListener("pointermove", (e) => {
  const i = stage.glyphAt(e.offsetX, e.offsetY);
  setHover(i);
  tooltip.hidden = i === null;
  if (i === null) return;
  tooltip.style.translate = `${e.offsetX + 12}px ${e.offsetY + 12}px`;
  const game = activeGame();
  const extra = game ? pct(game.post[i]) : state.ranking ? `${ordinal(state.ranking.rank[i] + 1)} of ${count(N)}` : "";
  tooltip.textContent = extra ? `#${i} · ${extra}` : `#${i}`;
});
canvas.addEventListener("pointerleave", () => {
  tooltip.hidden = true;
  setHover(null);
});
canvas.addEventListener("click", (e) => selectGlyph(stage.glyphAt(e.offsetX, e.offsetY)));

function selectGlyph(i: number | null) {
  state.selected = i;
  render();
}

// ------------------------------------------------------------------ rendering
function render() {
  renderTraits();
  const tab = state.tab;
  if (tab === "aki") renderGuess();
  else renderResult(tab);
  renderMatches();
  stage.requestDraw();
}

function rerank() {
  state.ranking = rankAll(state.query);
  render();
}

function paintThumb(el: HTMLElement, id: number | null) {
  if (id === null) {
    delete el.dataset.glyph;
    el.removeAttribute("title");
    return;
  }
  el.dataset.glyph = String(id);
  el.style.setProperty("--col", String(id % COLS));
  el.style.setProperty("--row", String(Math.floor(id / COLS)));
  el.title = `#${id}`;
}

const traitGrid = $("dna-grid");
const traitRows = [...traitGrid.querySelectorAll<HTMLElement>(".trait")].map((row) => ({
  row,
  slider: row.querySelector<HTMLElement>(".slider")!,
  input: row.querySelector("input")!,
  val: row.querySelector<HTMLElement>(".val")!,
}));

function renderTraits() {
  const cmp = state.selected !== null ? GLYPHS[state.selected].dna : null;
  const game = activeGame();
  traitGrid.classList.toggle("comparing", cmp !== null);
  traitRows.forEach(({ row, slider, input, val }, j) => {
    const v = state.query[j];
    slider.style.setProperty("--v", String(v));
    if (cmp) slider.style.setProperty("--mark", String(cmp[j]));
    input.valueAsNumber = Math.round(v * 100);
    val.textContent = fixed(v, 2);
    row.classList.toggle("asked", game !== null && game.asked.includes(j));
  });
  const lead = game ? "Adjust a trait to change the witness's answers." : "Adjust a trait to reorder the matches.";
  $("traits-caption").textContent = cmp ? `${lead} Pink marks #${state.selected}.` : lead;
}

function renderResult(tab: SearchTab) {
  const r = state.ranking;
  paintThumb($(`${tab}-win`), r ? r.order[0] : null);
  const lines = $(`${tab}-result`).children;
  const search = state.searches[tab];
  const edited = search !== undefined && state.query.some((v, j) => Math.abs(v - search.dna[j]) > 1e-6);
  const text = r ? searchSummary(r, tab, edited) : ["", "", ""];
  text.forEach((t, k) => (lines[k].textContent = t));
}

const matchesGrid = $("matches");
const matchButtons = [...matchesGrid.querySelectorAll<HTMLButtonElement>(".match")];

function renderMatches() {
  const game = activeGame();
  const ids = game ? game.ranked : state.ranking?.order.slice(0, 12) ?? [];
  const prob = game ? game.post : state.ranking?.post;
  $("matches-title").textContent = game ? "Top candidates" : "Top matches";
  $("matches-more").hidden = ids.length === 0;
  matchesGrid.hidden = ids.length === 0;
  const empty = $("matches-empty");
  empty.hidden = ids.length > 0;
  empty.textContent = game ? "Answer a question to rank candidates." : "Choose an example to see matches.";
  if (!prob) return;
  ids.forEach((id, r) => {
    const b = matchButtons[r];
    b.dataset.id = String(id);
    b.classList.toggle("sel", id === state.selected);
    b.classList.toggle("hover", id === state.hover);
    b.setAttribute("aria-label", `Glyph ${id}, ${ordinal(r + 1).toLowerCase()}, ${pct(prob[id])}`);
    paintThumb(b.querySelector<HTMLElement>(".thumb")!, id);
    b.querySelector(".id")!.textContent = `#${id}`;
    b.querySelector(".pct")!.textContent = pct(prob[id]);
  });
}

function setHover(i: number | null) {
  if (state.hover === i) return;
  state.hover = i;
  for (const b of matchButtons) b.classList.toggle("hover", Number(b.dataset.id) === i);
  stage.requestDraw();
}

function matchId(e: Event): number | null {
  const id = (e.target as Element).closest<HTMLElement>(".match")?.dataset.id;
  return id === undefined ? null : Number(id);
}
matchesGrid.addEventListener("pointerover", (e) => setHover(matchId(e)));
matchesGrid.addEventListener("pointerleave", () => setHover(null));
matchesGrid.addEventListener("focusin", (e) => setHover(matchId(e)));
matchesGrid.addEventListener("focusout", () => setHover(null));
matchesGrid.addEventListener("click", (e) => {
  const id = matchId(e);
  if (id !== null) selectGlyph(id === state.selected ? null : id);
});
$("matches-more").addEventListener("click", (e) => {
  state.showAll = !state.showAll;
  matchesGrid.classList.toggle("all", state.showAll);
  const btn = e.currentTarget as HTMLButtonElement;
  btn.textContent = state.showAll ? "Show top 8" : "Show all 12";
  btn.setAttribute("aria-pressed", String(state.showAll));
  stage.requestDraw();
});

// ------------------------------------------------------------------ searches
/** Show a search result in its tab: the sliders glide to its DNA and the wall re-ranks every frame. */
async function showSearch(tab: SearchTab, search: Search, signal: AbortSignal) {
  if (signal.aborted) return;
  state.searches[tab] = search;
  $("method-note").textContent = usageNote(search.usage);
  const from = Float64Array.from(state.query);
  await tween(420, (t) => {
    state.query = from.map((v, j) => v + (search.dna[j] - v) * t);
    rerank();
  }, signal);
}

function switchTab(tab: Tab) {
  startWork();
  notice("logo", "");
  state.tab = tab;
  if (tab === "aki") {
    if (!state.game) startGame();
    else {
      state.query = Float64Array.from(state.game.witness ?? neutral());
      render();
    }
    return;
  }
  const search = state.searches[tab];
  $("method-note").textContent = usageNote(search?.usage);
  if (search) {
    if (tab === "sketch") {
      const doodle = DOODLE_EXAMPLES.find((x) => x === search);
      if (doodle) {
        const total = doodle.strokes.reduce((n, s) => n + s.length, 0);
        paintDoodle(doodle, total);
        setPressed(doodleChips, doodle.key);
      }
    }
    state.query = Float64Array.from(search.dna);
    rerank();
    return;
  }
  state.ranking = null;
  state.query = neutral();
  render();
  if (tab === "text") replayText(TEXT_EXAMPLES[0]);
  if (tab === "sketch") replayDoodle(DOODLE_EXAMPLES[0]);
}

interface LiveDNA {
  dna: number[];
  usage: Search["usage"];
}

async function api<T>(path: string, body: object, signal?: AbortSignal): Promise<T> {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  const json = await r.json();
  if (!r.ok) throw new Error(json.error ?? `HTTP ${r.status}`);
  return json;
}

/** Runs a live request with its button disabled and relabelled; failures become the tab's notice. */
async function liveSearch(tab: SearchTab, button: HTMLButtonElement, busyLabel: string, run: (signal: AbortSignal) => Promise<void>) {
  const signal = startWork();
  const label = button.textContent;
  button.disabled = true;
  button.textContent = busyLabel;
  notice(tab, "");
  try {
    await run(signal);
  } catch (e) {
    if (!signal.aborted) notice(tab, `Live search failed: ${e instanceof Error ? e.message : e}`);
  } finally {
    button.disabled = false;
    button.textContent = label;
  }
}

function setPressed(chips: HTMLElement, key: string | null) {
  for (const c of chips.querySelectorAll<HTMLElement>(".chip")) c.setAttribute("aria-pressed", String(c.dataset.key === key));
}

// logo
async function fileDataUrl(url: string): Promise<string> {
  const blob = await (await fetch(url)).blob();
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.readAsDataURL(blob);
  });
}

$("logo-replay").addEventListener("click", () => {
  notice("logo", "");
  showSearch("logo", traces.logo, startWork());
});
$("logo-live").addEventListener("click", (e) =>
  liveSearch("logo", e.currentTarget as HTMLButtonElement, "Searching…", async (signal) => {
    await showSearch("logo", await api<LiveDNA>("/api/dna", { image_png_b64: await fileDataUrl(logoUrl) }, signal), signal);
  }),
);

$("ablate").addEventListener("click", () => {
  if (state.tab !== "logo") showTab("logo");
  startWork();
  state.searches.logo = traces.logo;
  $("method-note").textContent = usageNote(traces.logo.usage);
  state.query = ablate(traces.logo.dna);
  rerank();
  notice("logo", "Six logo-shaped traits set to 0.50. Reset traits to restore them.");
});

// text
const textChips = $("text-chips");
const textInput = $<HTMLInputElement>("text-input");

function replayText(t: (typeof TEXT_EXAMPLES)[number]) {
  textInput.value = t.query;
  notice("text", "Recorded example.");
  setPressed(textChips, t.key);
  showSearch("text", t, startWork());
}
textChips.addEventListener("click", (e) => {
  const key = (e.target as Element).closest<HTMLElement>(".chip")?.dataset.key;
  const t = TEXT_EXAMPLES.find((x) => x.key === key);
  if (t) replayText(t);
});
$("text-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = textInput.value.trim();
  if (!text) return;
  const recorded = TEXT_EXAMPLES.find((t) => t.query.toLowerCase() === text.toLowerCase());
  if (!state.live) {
    if (recorded) replayText(recorded);
    else notice("text", "Custom searches require a live connection. Choose a recorded example.");
    return;
  }
  const button = (e.currentTarget as HTMLFormElement).querySelector("button")!;
  liveSearch("text", button, "Searching…", async (signal) => {
    const r = await api<LiveDNA>("/api/dna", { text }, signal);
    if (signal.aborted) return;
    setPressed(textChips, null);
    notice("text", "Live Jev result.");
    await showSearch("text", r, signal);
  });
});

// sketch
const sketch = $<HTMLCanvasElement>("sketch");
const sketchCtx = sketch.getContext("2d")!;
const doodleChips = $("doodle-chips");

function clearSketch() {
  sketchCtx.fillStyle = "#000";
  sketchCtx.fillRect(0, 0, sketch.width, sketch.height);
}
function penStyle(width: number) {
  sketchCtx.strokeStyle = "rgb(255,32,140)";
  sketchCtx.lineWidth = width * sketch.width;
  sketchCtx.lineCap = "round";
  sketchCtx.lineJoin = "round";
}
const sketchPoint = (e: PointerEvent): [number, number] => [
  (e.offsetX / sketch.clientWidth) * sketch.width,
  (e.offsetY / sketch.clientHeight) * sketch.height,
];
sketch.addEventListener("pointerdown", (e) => {
  startWork();
  sketch.setPointerCapture(e.pointerId);
  setPressed(doodleChips, null);
  penStyle(0.06);
  const [x, y] = sketchPoint(e);
  sketchCtx.beginPath();
  sketchCtx.moveTo(x, y);
  sketchCtx.lineTo(x + 0.01, y);
  sketchCtx.stroke();
});
sketch.addEventListener("pointermove", (e) => {
  if (!sketch.hasPointerCapture(e.pointerId)) return;
  sketchCtx.lineTo(...sketchPoint(e));
  sketchCtx.stroke();
});

/** Draw the first n + 1 points of a recorded doodle. */
function paintDoodle(d: Doodle, n: number) {
  clearSketch();
  penStyle(d.width);
  let shown = 0;
  for (const stroke of d.strokes) {
    sketchCtx.beginPath();
    stroke.forEach(([x, y], k) => {
      if (shown++ > n) return;
      if (k === 0) sketchCtx.moveTo(x * sketch.width, y * sketch.height);
      else sketchCtx.lineTo(x * sketch.width, y * sketch.height);
    });
    sketchCtx.stroke();
  }
}

async function replayDoodle(d: Doodle) {
  const signal = startWork();
  notice("sketch", "Recorded predefined sketch.");
  setPressed(doodleChips, d.key);
  const total = d.strokes.reduce((n, s) => n + s.length, 0);
  await tween(900, (t) => paintDoodle(d, Math.floor(t * total)), signal, "linear");
  if (signal.aborted) return;
  await showSearch("sketch", d, signal);
}
doodleChips.addEventListener("click", (e) => {
  const key = (e.target as Element).closest<HTMLElement>(".chip")?.dataset.key;
  const d = DOODLE_EXAMPLES.find((x) => x.key === key);
  if (d) replayDoodle(d);
});
$("sketch-clear").addEventListener("click", () => {
  startWork();
  clearSketch();
  setPressed(doodleChips, null);
});
$("sketch-go").addEventListener("click", (e) => {
  if (!state.live) {
    notice("sketch", "Custom searches require a live connection. Choose a recorded doodle.");
    return;
  }
  liveSearch("sketch", e.currentTarget as HTMLButtonElement, "Searching…", async (signal) => {
    const r = await api<LiveDNA>("/api/dna", { image_png_b64: sketch.toDataURL("image/png") }, signal);
    if (signal.aborted) return;
    setPressed(doodleChips, null);
    notice("sketch", "Live Jev result.");
    await showSearch("sketch", r, signal);
  });
});

// ------------------------------------------------------------------ verification
const liveBlock = $("verify-live-result");
$("verify-live").addEventListener("click", async (e) => {
  const button = e.currentTarget as HTMLButtonElement;
  if (state.tab !== "logo" || !state.ranking) {
    $("verify-error").textContent = "Switch to the Logo search tab to verify its top 5 against the reference logo.";
    return;
  }
  resetLiveVerify();
  const signal = verifyCtrl.signal;
  const candidates = state.ranking.order.slice(0, 5);
  button.disabled = true;
  $("verify-error").textContent = "";
  try {
    const v = await api<Verification>("/api/verify", { candidates }, signal);
    if (signal.aborted || state.tab !== "logo") return;
    const { heading, detail } = describeVerification("Live top 5", v);
    const [title, body, thumbs] = liveBlock.children;
    title.textContent = heading;
    body.textContent = detail;
    [...thumbs.children].forEach((t, k) => {
      const id = v.candidates[k] ?? null;
      paintThumb(t as HTMLElement, id);
      t.classList.toggle("chosen", id !== null && id === v.accepted_glyph);
    });
    liveBlock.hidden = false;
  } catch (err) {
    if (signal.aborted || (err instanceof DOMException && err.name === "AbortError")) return;
    liveBlock.hidden = true;
    $("verify-error").textContent = `Live verification failed: ${err instanceof Error ? err.message : err}`;
  } finally {
    button.disabled = false;
  }
});

// ------------------------------------------------------------------ guess (information-gain Akinator)
const guessPanel = $("guess");

function startGame() {
  startWork();
  state.game = guess.newGame(state.target, state.selected);
  state.query = Float64Array.from(state.game.witness ?? neutral());
  render();
}

function answerQuestion(value: number) {
  const game = state.game!;
  guess.answer(game, value);
  if (!game.next) {
    if (state.autoPlay) startWork();
    if (game.target === "random") state.selected = game.hidden; // reveal the hidden glyph
  }
  render();
}

function toggleAutoPlay() {
  if (state.autoPlay) {
    startWork();
    return;
  }
  const signal = startWork();
  const game = state.game!;
  const timer = setInterval(() => answerQuestion(game.witness![game.next!.j]), 520);
  state.autoPlay = true;
  signal.addEventListener("abort", () => {
    clearInterval(timer);
    state.autoPlay = false;
    if (state.tab === "aki") renderGuess();
  }, { once: true });
  renderGuess();
}

function renderGuess() {
  const game = state.game!;
  $("aki-bits").textContent = `${fixed(H0, 2)} → ${fixed(game.h, 2)} bits`;
  const leader = game.ranked[0];
  const standing = game.known ? guess.hiddenStanding(game) : null;
  const eff = 2 ** game.h;
  const meta = [`About ${eff >= 100 ? count(Math.round(eff)) : eff.toFixed(1)} glyphs remain`];
  if (game.asked.length) meta.push(`leader #${leader} at ${pct(game.post[leader])}`);
  if (standing) meta.push(`target ranks ${ordinal(standing.rank).toLowerCase()}${standing.ties ? `, tied with ${count(standing.ties)}` : ""}`);
  $("aki-meta").textContent = meta.join(" · ");

  const next = game.next;
  const [step, text, note] = [$("aki-step"), $("aki-text"), $("aki-note")];
  if (next) {
    const trait = TRAITS[next.j];
    step.textContent = `Question ${game.asked.length + 1} of ${NT} · ${trait.label} · ${fixed(next.ig, 2)} bits expected`;
    text.textContent = trait.question.replace("{x}", "the hidden glyph");
    note.textContent = game.witness ? `The witness answers ${fixed(game.witness[next.j], 2)}.` : "";
  } else {
    const rank = guess.hiddenStanding(game)?.rank ?? 0;
    const verdict = game.known
      ? leader === game.hidden ? "Found the target." : `The target ranks ${ordinal(rank).toLowerCase()}.`
      : `Best guess: #${leader}.`;
    step.textContent = "";
    text.textContent = `All ${NT} traits asked. ${verdict}`;
    note.textContent = game.target === "random" ? `The hidden glyph was #${game.hidden}, ${ordinal(rank).toLowerCase()} of ${count(N)}.`
      : game.target === "logo" ? logoVerificationNote(game)
      : "";
  }
  $("aki-witness").hidden = !next || !game.witness;
  $("aki-human").hidden = !next || game.witness !== null;
  $("aki-done").hidden = next !== null;
  guessPanel.querySelector('[data-act="auto"]')!.textContent = state.autoPlay ? "Pause" : "Auto-play";
}

function logoVerificationNote(game: guess.Game): string {
  if (!guess.recordedVerificationApplies(game)) {
    return "Recorded verification applies only to the unedited logo witness and its recorded top 5, so it is not shown for this run.";
  }
  const v = traces.verification.with_target;
  const choiceBits = entropy(Object.values(v.choice_probabilities));
  return `Recorded verification on this exact top 5: Jev chose #${v.accepted_glyph} from five crops and a ‘none’ option at ${fixed(v.choice_probabilities.c0, 2)}. `
    + `Its 6-way choice entropy is ${fixed(choiceBits, 2)} bits, separate from the ${fixed(game.h, 2)}-bit retrieval entropy over ${count(N)} glyphs.`;
}

guessPanel.addEventListener("click", (e) => {
  const button = (e.target as Element).closest<HTMLElement>("button[data-act]");
  const game = state.game;
  if (!button || !game) return;
  const act = button.dataset.act;
  if (act === "restart") startGame();
  else if (act === "auto") toggleAutoPlay();
  else if (act === "ask" && game.next && game.witness) answerQuestion(game.witness[game.next.j]);
  else if (act === "answer") answerQuestion(Number(button.dataset.value));
});

// ------------------------------------------------------------------ traits
traitRows.forEach(({ input }, j) =>
  input.addEventListener("input", () => {
    const game = activeGame();
    state.query[j] = input.valueAsNumber / 100;
    if (game) {
      if (game.witness) game.witness[j] = state.query[j];
      render();
      return;
    }
    startWork(); // an edit supersedes any search still animating or in flight
    rerank();
  }),
);
$("dna-reset").addEventListener("click", () => {
  const game = activeGame();
  if (game) {
    if (game.witness && game.initialWitness) game.witness.set(game.initialWitness);
    state.query = Float64Array.from(game.witness ?? neutral());
    render();
    return;
  }
  startWork();
  const tab = state.tab as SearchTab;
  state.query = Float64Array.from(state.searches[tab]?.dna ?? neutral());
  notice(tab, "");
  rerank();
});

// ------------------------------------------------------------------ segmented controls
function onRadio(name: string, handler: (value: string) => void) {
  $(`${name}-seg`).addEventListener("change", (e) => handler((e.target as HTMLInputElement).value));
}
function showTab(tab: Tab) {
  document.querySelector<HTMLInputElement>(`input[name="mode"][value="${tab}"]`)!.checked = true;
  switchTab(tab);
}
onRadio("view", (v) => stage.setView(v === "atlas" ? 1 : 0));
onRadio("mode", (v) => switchTab(v as Tab));
onRadio("target", (v) => {
  state.target = v as guess.Target;
  startGame();
});

// ------------------------------------------------------------------ boot
clearSketch();
fetch("/api/status")
  .then((r) => (r.ok ? r.json() : { live: false }))
  .catch(() => ({ live: false }))
  .then(({ live }) => {
    state.live = live === true;
    document.documentElement.toggleAttribute("data-live", state.live);
  });
