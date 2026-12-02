/**
 * Screenshots of the page in headless Chrome (never a window). Each --out takes a shot with the
 * options given before it, and they carry over to the next:
 *   bun tools/cattrace/shot.ts --data placeholder --size 960 --out front.png --yaw 30 --out turn.png
 * Options: --yaw/--pitch degrees, --ortho [0|1], --zoom, --ppu px-per-unit (ortho), --at x,y,
 * --color brown|blue, --throat 0, --bar 0 (no controls), --only eyes,nose, --hide rings, --data placeholder,
 * --size 960 or 960x540, --t 5.77 the throat held at that time of the song, silent (--t "" back to
 * rest), --video 1 the page with the video beside the cat (/video, or video=1 in a bundle; shot once
 * the video shows its frame), --video 0 back to the cat alone.
 * --fps N (before an --out): after that shot, frame times of the moving page with the CPU slowed N times.
 * The single-file bundle instead: --bundle cat.html --width 728 --out bundle.png (--page goes
 * back to the page). --path cat.html shoots another page of the server.
 * Starts the vite dev server on 5327 when none is there, and stops it at the end; --base
 * https://smoove.tsx.md (anywhere in the arguments) shoots that server instead.
 */
import { chromium, type Page } from "playwright-core";
import { mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const PORT = 5327;
const DEV = `http://127.0.0.1:${PORT}`;
const baseAt = process.argv.indexOf("--base");
const BASE = baseAt >= 0 ? (process.argv[baseAt + 1] ?? "").replace(/\/$/, "") : DEV;
const ROOT = resolve(import.meta.dir, "../..");

interface Shot {
  out: string;
  query: string;
  width: number;
  height: number;
  bundle: string | null;
  /** the dev server's page */
  path: string;
  /** the page with the video */
  video: boolean;
  /** measure frame times with the CPU slowed this many times (0: don't) */
  fps: number;
}

function parse(argv: string[]): Shot[] {
  const q = new Map<string, string>();
  let width = 960, height = 960, bundle: string | null = null, fps = 0, path = "", video = false;
  const shots: Shot[] = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i], next = () => {
      const v = argv[++i];
      if (v === undefined) throw new Error(`${a} needs a value`);
      return v;
    };
    switch (a) {
      case "--yaw":
      case "--pitch":
      case "--zoom":
      case "--only":
      case "--hide":
      case "--data":
      case "--color":
      case "--throat":
      case "--bar":
      case "--at":
      case "--ppu":
      case "--view":
        q.set(a.slice(2), next());
        break;
      case "--video":
        video = next() === "1";
        break;
      case "--path":
        path = next();
        break;
      case "--base":
        next();
        break;
      case "--t": {
        const t = next();
        if (t === "") q.delete("song");
        else if (Number.isFinite(Number(t))) q.set("song", t);
        else throw new Error("--t takes a time in seconds");
        break;
      }
      case "--ortho":
        q.set("ortho", argv[i + 1] === "0" || argv[i + 1] === "1" ? next() : "1");
        break;
      case "--size": {
        const [sw, sh] = next().split("x").map(Number);
        width = sw;
        height = sh || sw;
        break;
      }
      case "--width":
        width = Number(next());
        break;
      case "--bundle":
        bundle = resolve(next());
        break;
      case "--page":
        bundle = null;
        path = "";
        break;
      case "--out": {
        const query = new URLSearchParams([...q, ["still", "1"], ...(video && bundle ? [["video", "1"]] : [])]).toString();
        shots.push({ out: resolve(next()), query, width, height, bundle, path: path || (video ? "video" : ""), video, fps });
        fps = 0;
        break;
      }
      case "--fps": {
        fps = Number(next());
        if (!(fps >= 1)) throw new Error("--fps takes a CPU slow-down factor, 1 or more");
        break;
      }
      default:
        throw new Error(`unknown option ${a}`);
    }
  }
  if (!shots.length) throw new Error("nothing to do: give at least one --out file.png");
  return shots;
}

const up = async () => {
  try {
    await fetch(`${BASE}/`);
    return true;
  } catch {
    return false;
  }
};

async function startVite(): Promise<(() => void) | null> {
  if (BASE !== DEV || (await up())) return null;
  const proc = Bun.spawn([`${ROOT}/node_modules/.bin/vite`, "--host", "127.0.0.1", "--port", String(PORT), "--strictPort"], { cwd: ROOT, stdout: "ignore", stderr: "pipe" });
  console.log(`vite started, pid ${proc.pid}`);
  const stop = () => {
    proc.kill();
    console.log(`vite stopped, pid ${proc.pid}`);
  };
  for (let t = 0; t < 150; t++) {
    if (await up()) return stop;
    if (proc.exitCode !== null) break;
    await Bun.sleep(200);
  }
  stop();
  throw new Error(`vite did not come up on ${PORT}: ${await new Response(proc.stderr).text()}`);
}

/** the page moving (no still): frame intervals over 3 s, after 1 s to settle, with the CPU slowed `slow` times */
async function frameTimes(page: Page, url: string, slow: number): Promise<void> {
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Emulation.setCPUThrottlingRate", { rate: slow });
  await page.goto(url, { waitUntil: "load" });
  await page.waitForFunction(() => window.__catReady === true, null, { timeout: 30_000 });
  const gaps = await page.evaluate(
    () =>
      new Promise<number[]>((done) => {
        const out: number[] = [];
        let prev = 0;
        const t0 = performance.now();
        const tick = (now: number) => {
          if (now - t0 > 1000 && prev) out.push(now - prev);
          prev = now;
          if (now - t0 < 4000) requestAnimationFrame(tick);
          else done(out);
        };
        requestAnimationFrame(tick);
      }),
  );
  await cdp.send("Emulation.setCPUThrottlingRate", { rate: 1 });
  await cdp.detach();
  gaps.sort((a, b) => a - b);
  const mean = gaps.reduce((s, g) => s + g, 0) / gaps.length;
  const p95 = gaps[Math.floor(0.95 * (gaps.length - 1))];
  console.log(`  frames at CPU ÷${slow}: ${gaps.length} in 3 s, mean ${mean.toFixed(1)} ms (${(1000 / mean).toFixed(0)} fps), 95th percentile ${p95.toFixed(1)} ms`);
}

async function take(page: Page, s: Shot, errors: string[]): Promise<void> {
  const url = s.bundle ? `${pathToFileURL(s.bundle).href}?${s.query}` : `${BASE}/${s.path}?${s.query}`;
  await page.setViewportSize({ width: s.width, height: s.bundle ? 640 : s.height });
  await page.goto(url, { waitUntil: "load" });
  await page.waitForFunction(() => window.__catReady === true, null, { timeout: 30_000 });
  if (s.video) {
    await page.waitForFunction(() => {
      const v = window.__catSing?.video;
      return !!v && v.readyState >= 2 && !v.seeking;
    }, null, { timeout: 30_000 });
  }
  // the glow is drawn in the same frame; one more frame lets the compositor show it
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  mkdirSync(dirname(s.out), { recursive: true });
  await page.screenshot({ path: s.out, fullPage: !!s.bundle });
  if (s.fps) await frameTimes(page, url.replace(/([?&])still=1&?/, "$1"), s.fps);
  console.log(`${s.out}  ${s.bundle ? `${s.width} px wide` : s.query}${errors.length ? "  (with errors)" : ""}`);
}

const shots = parse(process.argv.slice(2));
const stopVite = shots.some((s) => !s.bundle) ? await startVite() : null;
const browser = await chromium.launch({ channel: "chrome", headless: true });
const errors: string[] = [];
try {
  const page = await browser.newPage({ deviceScaleFactor: 1 });
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  // the bundle must stand alone
  let offline = false;
  page.on("request", (r) => {
    if (offline && !/^(file|data|blob):/.test(r.url())) errors.push(`the bundle requested ${r.url()}`);
  });
  for (const s of shots) {
    offline = !!s.bundle;
    await take(page, s, errors);
  }
} finally {
  await browser.close();
  stopVite?.();
}
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
