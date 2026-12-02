/**
 * Presses Play on the bundle in headless Chrome (never a window) and shoots the page live at a few
 * song times, beside the same times held still (`song=`), so the live performance can be read
 * against the rendered one:
 *   bun tools/cattrace/perform_live.ts --bundle cat.html --out dir
 * Writes dir/live-<t>.png and dir/held-<t>.png, prints the drawn song time of each live shot and
 * how many pixels differ from the rest picture.
 */
import { chromium } from "playwright-core";
import { mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const arg = (k: string) => {
  const i = args.indexOf(k);
  return i >= 0 ? args[i + 1] : undefined;
};
const bundle = arg("--bundle"), out = arg("--out");
if (!bundle || !out) throw new Error("usage: bun tools/cattrace/perform_live.ts --bundle cat.html --out dir");
mkdirSync(out, { recursive: true });
const url = pathToFileURL(resolve(bundle)).href;
const TIMES = [4.3, 7.87, 18.8];

const browser = await chromium.launch({ channel: "chrome", headless: true, args: ["--autoplay-policy=no-user-gesture-required"] });
const errors: string[] = [];
try {
  const page = await browser.newPage({ viewport: { width: 728, height: 640 }, deviceScaleFactor: 1 });
  page.on("pageerror", (e) => errors.push(e.message));
  // the controls hidden (bar=0), so the shots are the canvas alone
  await page.goto(`${url}?yaw=0&pitch=0&color=blue&bar=0`, { waitUntil: "load" });
  await page.waitForFunction(() => window.__catReady === true);
  await page.waitForTimeout(500);
  const rest = await page.locator("#cat canvas").screenshot();
  await page.getByRole("button", { name: "Play", includeHidden: true }).dispatchEvent("click");
  for (const t of TIMES) {
    await page.waitForFunction((at) => (window.__catSing?.t ?? 0) >= at, t, { timeout: 30_000 });
    const shot = await page.locator("#cat canvas").screenshot({ path: `${out}/live-${t}.png` });
    const drawn = await page.evaluate(() => window.__catSing?.t ?? null);
    const diff = await page.evaluate(
      async ([a, b]) => {
        const load = async (s: string) => {
          const im = new Image();
          im.src = `data:image/png;base64,${s}`;
          await im.decode();
          const c = new OffscreenCanvas(im.width, im.height), x = c.getContext("2d");
          if (!x) throw new Error("no 2D canvas");
          x.drawImage(im, 0, 0);
          return x.getImageData(0, 0, im.width, im.height).data;
        };
        const p = await load(a), q = await load(b);
        let n = 0;
        for (let i = 0; i < p.length; i += 4) if (p[i] !== q[i] || p[i + 1] !== q[i + 1] || p[i + 2] !== q[i + 2]) n++;
        return n;
      },
      [rest.toString("base64"), shot.toString("base64")],
    );
    console.log(`live at song time ${drawn?.toFixed(3)} s: ${diff} pixels differ from the rest picture`);
  }
  for (const t of TIMES) {
    await page.goto(`${url}?yaw=0&pitch=0&color=blue&bar=0&still=1&song=${t}`, { waitUntil: "load" });
    await page.waitForFunction(() => window.__catReady === true);
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    await page.locator("#cat canvas").screenshot({ path: `${out}/held-${t}.png` });
  }
} finally {
  await browser.close();
}
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
