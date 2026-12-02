/**
 * Drives the page's controls in headless Chrome (never a window) and checks the address after each
 * step: the defaults leave it bare, Blue writes `color=blue`, the switch off writes `throat=0`, the
 * tabs move between / and /video keeping the options, Back comes back, a direct load shows its
 * state, other parameters survive a click, and a song keeps playing across a page change.
 *   bun tools/cattrace/address_check.ts --url http://127.0.0.1:5341      (a server of dist/, or the site)
 *   bun tools/cattrace/address_check.ts --bundle cat.html                 (the single file: the page is `video=1`)
 * With --url it also loads /, /video and /video?color=blue directly and expects 404 for an unknown path.
 */
import { chromium, type Page } from "playwright-core";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { withParam } from "../../src/cat/address.ts";

const args = process.argv.slice(2);
const arg = (k: string) => {
  const i = args.indexOf(k);
  return i >= 0 ? args[i + 1] : undefined;
};
const site = arg("--url")?.replace(/\/$/, "");
const file = arg("--bundle");
if (!site === !file) throw new Error("usage: bun tools/cattrace/address_check.ts --url http://host | --bundle cat.html");
const fileUrl = file ? pathToFileURL(resolve(file)).href : "";

type Where = { page: "cat" | "video"; search: string };
/** the address of a page with these options */
const at = (w: Where) => (site ? `${site}${w.page === "video" ? "/video" : "/"}${w.search}` : `${fileUrl}${w.page === "video" ? withParam(w.search, "video", "1") : w.search}`);
/** where the page is now */
const where = async (page: Page): Promise<Where> => {
  const u = new URL(page.url());
  if (site) return { page: u.pathname === "/video" ? "video" : "cat", search: u.search };
  return { page: u.searchParams.get("video") === "1" ? "video" : "cat", search: withParam(u.search, "video", null) };
};

const results: { step: string; ok: boolean; got?: unknown }[] = [];
const expect = (step: string, ok: boolean, got?: unknown) => {
  results.push({ step, ok, got });
  console.log(`${ok ? "ok  " : "FAIL"} ${step}${ok ? "" : `  got ${JSON.stringify(got)}`}`);
};

/** what the controls show */
const shown = async (page: Page) => ({
  brown: await page.getByRole("radio", { name: "Brown" }).isChecked(),
  blue: await page.getByRole("radio", { name: "Blue" }).isChecked(),
  throat: await page.getByRole("switch", { name: "Throat" }).isChecked(),
  tab: await page.locator('.cat-tabs a[aria-current="page"]').textContent(),
  video: await page.evaluate(() => {
    const v = window.__catSing?.video;
    return !!v && v.isConnected && getComputedStyle(v).display !== "none";
  }),
});
const sameWhere = (a: Where, b: Where) => a.page === b.page && a.search === b.search;
const singing = (page: Page) => page.evaluate(() => ({ t: window.__catSing?.t ?? null, clock: window.__catSing?.clock ?? "none", paused: window.__catSing?.audio?.paused ?? null }));

const browser = await chromium.launch({ channel: "chrome", headless: true });
const errors: string[] = [];
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  const open = async (w: Where) => {
    await page.goto(at(w), { waitUntil: "load" });
    await page.waitForFunction(() => window.__catReady === true, null, { timeout: 30_000 });
  };
  const check = async (step: string, want: Where, controls?: Partial<Awaited<ReturnType<typeof shown>>>) => {
    const w = await where(page);
    expect(`${step}: address ${at(want).replace(site ?? fileUrl, "")}`, sameWhere(w, want), w);
    if (!controls) return;
    const s = await shown(page);
    expect(`${step}: controls ${JSON.stringify(controls)}`, JSON.stringify({ ...s, ...controls }) === JSON.stringify(s), s);
  };

  await open({ page: "cat", search: "" });
  const depth = await page.evaluate(() => history.length);
  await check("load /", { page: "cat", search: "" }, { brown: true, blue: false, throat: true, tab: "Cat", video: false });
  await page.getByText("Blue", { exact: true }).click();
  await check("click Blue", { page: "cat", search: "?color=blue" }, { blue: true });
  await page.getByText("Brown", { exact: true }).click();
  await check("click Brown", { page: "cat", search: "" }, { brown: true });
  await page.getByText("Throat", { exact: true }).click();
  await check("switch Throat off", { page: "cat", search: "?throat=0" }, { throat: false });
  expect("option changes add no history entries", (await page.evaluate(() => history.length)) === depth);
  await page.getByRole("link", { name: "With the video" }).click();
  await check("click With the video", { page: "video", search: "?throat=0" }, { throat: false, tab: "With the video", video: true });
  await page.goBack();
  await check("Back", { page: "cat", search: "?throat=0" }, { throat: false, tab: "Cat", video: false });
  await page.goForward();
  await check("Forward", { page: "video", search: "?throat=0" }, { tab: "With the video", video: true });

  await open({ page: "video", search: "?color=blue&throat=0" });
  await check("load /video?color=blue&throat=0", { page: "video", search: "?color=blue&throat=0" }, { blue: true, throat: false, tab: "With the video", video: true });
  await page.getByText("Brown", { exact: true }).click();
  await check("click Brown on /video", { page: "video", search: "?throat=0" }, { brown: true });
  const catHref = await page.getByRole("link", { name: "Cat", exact: true }).getAttribute("href");
  expect("the Cat link carries the options", catHref === at({ page: "cat", search: "?throat=0" }), catHref);

  await open({ page: "cat", search: "?yaw=30&at=0,-2&still=1" });
  await page.getByText("Blue", { exact: true }).click();
  await check("tool parameters survive a click", { page: "cat", search: "?yaw=30&at=0,-2&still=1&color=blue" }, { blue: true });
  await page.getByRole("link", { name: "With the video" }).click();
  await check("and a page change", { page: "video", search: "?yaw=30&at=0,-2&still=1&color=blue" });

  // a song across a page change: the sound's clock keeps running
  await open({ page: "cat", search: "" });
  await page.getByRole("button", { name: "Play" }).click();
  await page.waitForFunction(() => (window.__catSing?.t ?? 0) > 1, null, { timeout: 15_000 });
  const before = await singing(page);
  expect("Play starts the song on the sound's clock", before.clock === "audio" && before.paused === false, before);
  expect("Play shows Stop while singing", (await page.getByRole("button", { name: "Stop" }).count()) === 1);
  expect("playing is not written to the address", (await where(page)).search === "", await where(page));
  await page.getByRole("link", { name: "With the video" }).click();
  await page.waitForTimeout(1500);
  const across = await singing(page);
  expect("the song keeps playing on /video", across.clock === "audio" && across.paused === false && (across.t ?? 0) > (before.t ?? 0) + 1, across);
  await page.goBack();
  await page.waitForTimeout(1000);
  const back = await singing(page);
  expect("and after Back", back.clock === "audio" && back.paused === false && (back.t ?? 0) > (across.t ?? 0) + 0.5, back);
  await page.getByRole("button", { name: "Stop" }).click();
  await page.waitForTimeout(300);
  const stopped = await singing(page);
  expect("Stop ends it", stopped.clock === "off" && (await page.getByRole("button", { name: "Play" }).count()) === 1, stopped);

  if (site) {
    for (const path of ["/", "/video", "/video?color=blue"]) {
      const got = (await page.goto(`${site}${path}`, { waitUntil: "load" }))?.status() ?? 0;
      if (got === 200) await page.waitForFunction(() => window.__catReady === true, null, { timeout: 30_000 });
      expect(`direct load ${path}: 200, drawn`, got === 200, got);
    }
    await check("direct load", { page: "video", search: "?color=blue" }, { blue: true, throat: true, tab: "With the video", video: true });
    const missing = (await page.request.get(`${site}/no-such-page`)).status();
    expect("an unknown path: 404", missing === 404, missing);
  }
} finally {
  await browser.close();
}
for (const e of errors) console.error(`page error: ${e}`);
const failed = results.filter((r) => !r.ok).length;
console.log(`${results.length - failed} of ${results.length} passed`);
if (failed || errors.length) process.exit(1);
