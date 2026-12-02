/**
 * Renders the performing cat headless (never a window), one picture per video frame at the track's
 * exact times (frame i at i/30 s), through the page's own `window.__catAt` hook: no clock, no
 * dropped or repeated frames, and the idle sway taken from the time, so runs repeat.
 *   bun tools/cattrace/render.ts --bundle cat.html --out dir [--frames 0-665 | 12,240,565] [--size 540] [--scale 2]
 *     [--yaw -20 --pitch 6 --zoom 1.6 --at 0,-1.8 --color blue --hide throat] [--name cam-a] [--sway 0]
 *     [--video 1: the page with the video, the camera following its framing; needs a bundle made with --video]
 *     [--thick 2: every line and its glow twice as wide, for clips shown small]
 * Writes dir/<name>0000.png …, numbered by frame. The page is loaded once with still=1 and the
 * controls hidden (bar=0); the picture is --size CSS px at --scale device px each.
 */
import { chromium } from "playwright-core";
import { mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const arg = (k: string, d?: string) => {
  const i = args.indexOf(k);
  return i >= 0 && args[i + 1] !== undefined ? args[i + 1] : d;
};
const bundle = arg("--bundle"), out = arg("--out");
if (!bundle || !out) throw new Error("usage: bun tools/cattrace/render.ts --bundle cat.html --out dir [--frames 0-665]");
const FRAMES = 666, FPS = 30;
const size = Number(arg("--size", "540")), scale = Number(arg("--scale", "2")), name = arg("--name", "f") ?? "f";
/** --sway 0: no idle sway (for comparing poses with the video) */
const sway = arg("--sway", "1") !== "0";

function frames(spec: string): number[] {
  const list: number[] = [];
  for (const part of spec.split(",")) {
    const [a, b] = part.split("-").map(Number);
    for (let i = a; i <= (Number.isFinite(b) ? b : a); i++) list.push(i);
  }
  if (!list.every((i) => Number.isInteger(i) && i >= 0 && i < FRAMES)) throw new Error(`--frames: 0 to ${FRAMES - 1}`);
  return list;
}
const list = frames(arg("--frames", `0-${FRAMES - 1}`) ?? "");

const q = new URLSearchParams({ still: "1", bar: "0" });
for (const k of ["yaw", "pitch", "zoom", "at", "color", "hide", "only", "ortho", "ppu", "video", "thick"]) {
  const v = arg(`--${k}`);
  if (v !== undefined) q.set(k, v);
}
mkdirSync(out, { recursive: true });

const browser = await chromium.launch({ channel: "chrome", headless: true });
const errors: string[] = [];
try {
  // with the video beside it, the cat's square is the right half
  const page = await browser.newPage({ deviceScaleFactor: scale, viewport: { width: q.get("video") === "1" ? 2 * size : size, height: size } });
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("request", (r) => {
    if (!/^(file|data|blob):/.test(r.url())) errors.push(`the bundle requested ${r.url()}`);
  });
  // the bundle's box is 560 px tall with padding and rounded corners: a render fills the window with the canvas alone
  await page.goto(`${pathToFileURL(resolve(bundle)).href}?${q}`, { waitUntil: "load" });
  await page.addStyleTag({ content: "#cat { width: 100vw !important; height: 100vh !important; padding: 0 !important; border-radius: 0 !important; }" });
  await page.waitForFunction(() => window.__catReady === true && typeof window.__catAt === "function", null, { timeout: 30_000 });
  const canvas = page.locator("#cat canvas");
  const t0 = performance.now();
  for (const [n, i] of list.entries()) {
    // the resize settles first; then each frame is drawn in its own task and shown before the shot
    await page.evaluate(
      ({ t, s }) =>
        new Promise<void>((done) =>
          requestAnimationFrame(() => {
            window.__catAt?.(t, s);
            requestAnimationFrame(() => done());
          }),
        ),
      { t: i / FPS, s: sway },
    );
    await canvas.screenshot({ path: `${out}/${name}${String(i).padStart(4, "0")}.png` });
    if (n % 100 === 99) console.log(`  ${n + 1} of ${list.length} frames, ${((performance.now() - t0) / (n + 1)).toFixed(0)} ms each`);
  }
  console.log(`${list.length} frames at ${size * scale} px into ${resolve(out)} (${q})`);
} finally {
  await browser.close();
}
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
