const EASE = "cubic-bezier(0.32, 0.72, 0, 1)"; // --ease in global.css
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

/**
 * Calls `onFrame` once per frame with eased progress from 0 to 1. The easing is evaluated by the browser
 * (a target-less Web Animation), so canvas motion follows exactly the same curve as CSS transitions.
 * Resolves when finished or when `signal` aborts; with reduced motion it jumps straight to 1.
 */
export function tween(ms: number, onFrame: (t: number) => void, signal?: AbortSignal, easing = EASE): Promise<void> {
  if (signal?.aborted) return Promise.resolve();
  if (reducedMotion.matches) {
    onFrame(1);
    return Promise.resolve();
  }
  const effect = new KeyframeEffect(null, null, { duration: ms, easing, fill: "both" });
  const animation = new Animation(effect, document.timeline);
  animation.play();
  return new Promise((resolve) => {
    let raf = 0;
    const stop = () => {
      cancelAnimationFrame(raf);
      animation.cancel();
      resolve();
    };
    signal?.addEventListener("abort", stop, { once: true });
    const frame = () => {
      onFrame(effect.getComputedTiming().progress ?? 1);
      if (animation.playState !== "finished") {
        raf = requestAnimationFrame(frame);
        return;
      }
      signal?.removeEventListener("abort", stop);
      resolve();
    };
    raf = requestAnimationFrame(frame);
  });
}
