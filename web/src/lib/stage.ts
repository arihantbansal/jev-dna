// The wall <-> atlas canvas: 1,458 sprites that fly between wall coordinates and t-SNE clusters.
import { atlas, CELL, COLS, GLYPHS, IMG_W, N, spritesUrl } from "./data";
import { tween } from "./tween";

export const REST_ALPHA = 0.45;
const PAD = 0.035;
const MORPH_MS = 520;

export interface Paint {
  alpha: (i: number) => number;
  lead: number | null;
  selected: number | null;
  hover: number | null;
}

export function createStage(canvas: HTMLCanvasElement, paint: () => Paint) {
  const ctx = canvas.getContext("2d")!;
  const sprites = new Image();
  sprites.src = spritesUrl;
  sprites.onload = () => requestDraw();

  const wallX = new Float32Array(N), wallY = new Float32Array(N);
  const atlasX = new Float32Array(N), atlasY = new Float32Array(N);
  const x = new Float32Array(N), y = new Float32Array(N);
  const alpha = new Float32Array(N);
  let W = 0, H = 0, dpr = 1, size = 0, morph = 0, pending = false;
  let morphWork = new AbortController();

  // Wall and atlas targets only depend on the canvas size, so compute them once per resize.
  function layout(cssWidth: number, cssHeight: number) {
    dpr = Math.min(2, devicePixelRatio || 1);
    W = canvas.width = Math.round(cssWidth * dpr);
    H = canvas.height = Math.round(cssHeight * dpr);
    const sx = W / IMG_W;
    GLYPHS.forEach(({ bbox: [bx, by, bw, bh] }, i) => {
      wallX[i] = (bx + bw / 2) * sx;
      wallY[i] = (by + bh / 2) * sx;
      const [ax, ay] = atlas.tsne[i];
      atlasX[i] = (PAD + (1 - 2 * PAD) * ax) * W;
      atlasY[i] = (PAD + (1 - 2 * PAD) * ay) * H;
    });
    draw(); // resizing clears the canvas; repaint before this frame is shown
  }
  new ResizeObserver(([entry]) => layout(entry.contentRect.width, entry.contentRect.height)).observe(canvas);

  function requestDraw() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      draw();
    });
  }

  function draw() {
    if (!W) return;
    ctx.clearRect(0, 0, W, H);
    const t = morph;
    size = CELL * (W / IMG_W) * (1 - 0.28 * t);
    for (let i = 0; i < N; i++) {
      x[i] = wallX[i] + (atlasX[i] - wallX[i]) * t;
      y[i] = wallY[i] + (atlasY[i] - wallY[i]) * t;
    }
    if (t > 0.5) drawClusterLabels((t - 0.5) / 0.5);
    if (!sprites.complete || !sprites.naturalWidth) return;
    const p = paint();
    for (let i = 0; i < N; i++) alpha[i] = p.alpha(i);
    // Resting glyphs first, highlighted ones on top.
    for (const highlighted of [false, true]) {
      for (let i = 0; i < N; i++) {
        if (alpha[i] > REST_ALPHA !== highlighted) continue;
        ctx.globalAlpha = alpha[i];
        ctx.drawImage(sprites, (i % COLS) * CELL, Math.floor(i / COLS) * CELL, CELL, CELL, x[i] - size / 2, y[i] - size / 2, size, size);
      }
    }
    ctx.globalAlpha = 1;
    if (p.hover !== null && p.hover !== p.lead && p.hover !== p.selected) ring(p.hover, "rgba(245, 245, 246, 0.6)", 1, 0, false);
    if (p.lead !== null) ring(p.lead, "#f5f5f6", 1.5, 0, true);
    if (p.selected !== null) ring(p.selected, "#f43f8e", 1.5, p.selected === p.lead ? 4 : 0, true);
  }

  function ring(i: number, color: string, width: number, grow: number, separated: boolean) {
    ctx.beginPath();
    ctx.arc(x[i], y[i], size * 0.62 + grow * dpr, 0, Math.PI * 2);
    if (separated) {
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = (width + 3) * dpr;
      ctx.stroke();
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = width * dpr;
    ctx.stroke();
  }

  function drawClusterLabels(opacity: number) {
    ctx.save();
    ctx.globalAlpha = opacity;
    ctx.fillStyle = "#85858f";
    ctx.font = `500 ${12 * dpr}px Inter, -apple-system, BlinkMacSystemFont, sans-serif`;
    ctx.textAlign = "center";
    for (const c of atlas.clusters) {
      ctx.fillText(c.label, (PAD + (1 - 2 * PAD) * c.x) * W, (PAD + (1 - 2 * PAD) * c.y) * H - 22 * dpr);
    }
    ctx.restore();
  }

  return {
    requestDraw,
    /** 0 = puzzle wall, 1 = semantic atlas. */
    setView(target: 0 | 1) {
      morphWork.abort();
      morphWork = new AbortController();
      const from = morph;
      tween(MORPH_MS, (t) => {
        morph = from + (target - from) * t;
        draw();
      }, morphWork.signal);
    },
    /** The glyph under a point in CSS pixels relative to the canvas, if any. */
    glyphAt(cssX: number, cssY: number): number | null {
      const px = cssX * dpr, py = cssY * dpr;
      let best: number | null = null, bestD = Infinity;
      for (let i = 0; i < N; i++) {
        const d = (x[i] - px) ** 2 + (y[i] - py) ** 2;
        if (d < bestD) { bestD = d; best = i; }
      }
      return best !== null && Math.sqrt(bestD) < size * 0.6 ? best : null;
    },
  };
}
