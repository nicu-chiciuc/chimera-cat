/**
 * Presses Play on a single-file bundle, or on the site, in headless Chrome (never a window) and
 * checks the throat follows the sound's clock:
 *   bun tools/cattrace/sing_check.ts --bundle cat.html [--silent silent.html] [--video] [--out sync.json]
 *   bun tools/cattrace/sing_check.ts --url https://smoove.tsx.md [--video] [--out sync.json]
 * - samples, over the whole clip, the audio element's currentTime against the song time the page
 *   last drew (in an animation frame right after the page's, and at an arbitrary moment), and the
 *   sound's own progress against the wall clock;
 * - pressing Play, then Stop, stops it: the clock is off and the picture is the rest picture again;
 * - at the end it stops by itself and the picture is the rest picture again;
 * - with the throat switched off (`throat=0`), Play plays and leaves it off; the switch, flipped
 *   while the song plays, leaves the sound playing on;
 * - `--silent`: a bundle without sound sings on its timer.
 * - `--video` (a bundle made with --video, or the site): on the page with the video, the video's
 *   time and the frames it shows against the sound's clock over the whole song, every animation
 *   frame, and the video back on its first frame after Stop and at the end; the video page opened
 *   mid-song joins the sound.
 * Every request is logged; the bundle must make none beyond its own file and data URIs, the site
 * none beyond its own origin.
 */
import { chromium, type Page } from "playwright-core";
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const arg = (k: string) => {
  const i = args.indexOf(k);
  return i >= 0 ? args[i + 1] : undefined;
};
const site = arg("--url");
const bundle = arg("--bundle") ?? site;
if (!bundle) throw new Error("usage: bun tools/cattrace/sing_check.ts --bundle cat.html | --url https://… [--silent silent.html] [--out sync.json]");
const silent = arg("--silent"), out = arg("--out");
const address = (file: string) => (/^https?:/.test(file) ? new URL(file) : pathToFileURL(resolve(file))).href;
const origin = site ? new URL(site).origin : null;

interface Sample {
  wall: number;
  audio: number;
  drawn: number | null;
  clock: string;
}
const sample = (page: Page, inFrame: boolean) =>
  page.evaluate(
    (inFrame) =>
      new Promise<Sample>((done) => {
        const read = () => {
          const s = window.__catSing;
          done({ wall: performance.now() / 1000, audio: s?.audio?.currentTime ?? NaN, drawn: s?.t ?? null, clock: s?.clock ?? "none" });
        };
        // registered after the page's own frame callback, so it runs right after the page drew
        if (inFrame) requestAnimationFrame(read);
        else read();
      }),
    inFrame,
  );
const singButton = (page: Page) => page.getByRole("button", { name: /^(Play|Stop)$/ });
/** the button shows Stop while the song plays */
const stopShown = async (page: Page) => (await singButton(page).getAttribute("aria-label")) === "Stop";
const throatOn = (page: Page) => page.getByRole("switch", { name: "Throat" }).isChecked();
/** the page with the video: a path on the site, a parameter in the bundle */
const videoPage = site ? new URL("/video", site).href : bundle;
const videoQuery = site ? "still=1" : "still=1&video=1";
/** the canvas's own pixels, without the controls over it */
const canvasShot = (page: Page) => page.locator("#cat canvas").evaluate((c) => (c instanceof HTMLCanvasElement ? c.toDataURL() : ""));
const same = (a: string, b: string) => a !== "" && a === b;

const browser = await chromium.launch({ channel: "chrome", headless: true });
const report: Record<string, unknown> = {};
const requests: string[] = [];
const errors: string[] = [];
const media: string[] = [];
try {
  const page = await browser.newPage({ viewport: { width: 728, height: 640 }, deviceScaleFactor: 1 });
  page.on("request", (r) => requests.push(r.url().slice(0, 80)));
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
    else if (m.text().startsWith("media ")) media.push(m.text().slice(6));
  });
  const open = async (file: string, query: string) => {
    await page.goto(`${address(file)}?${query}`, { waitUntil: "load" });
    await page.waitForFunction(() => window.__catReady === true, null, { timeout: 30_000 });
    // the sound's play, pause and end, with its time
    await page.evaluate(() => {
      const a = window.__catSing?.audio;
      for (const ev of ["play", "pause", "ended"]) a?.addEventListener(ev, () => console.log(`media ${(performance.now() / 1000).toFixed(2)} s ${ev} at ${a.currentTime.toFixed(3)}`));
    });
    await page.waitForTimeout(300);
  };
  // still: no sway, so the rest picture can be compared pixel for pixel
  await open(bundle, "still=1");
  const rest = await canvasShot(page);

  // ---- pressed twice
  await singButton(page).click();
  await page.waitForTimeout(3000);
  const mid = await sample(page, true);
  const onWhile = await stopShown(page);
  await singButton(page).click();
  await page.waitForTimeout(800);
  const after = await sample(page, true);
  report.twice = { whileSinging: mid, stopShownWhileSinging: onWhile, afterSecondPress: after, stopShownAfter: await stopShown(page), restPictureAgain: same(rest, await canvasShot(page)) };

  // ---- the whole clip, until it ends by itself (outside pauses, from the system's media controls, make it longer)
  media.length = 0;
  await singButton(page).click();
  const samples: (Sample & { inFrame: boolean })[] = [];
  for (let i = 0; i < 60; i++) {
    await page.waitForTimeout(950);
    const s = await sample(page, true);
    if (s.clock === "off") break;
    samples.push({ ...s, inFrame: true });
    samples.push({ ...(await sample(page, false)), inFrame: false });
  }
  await page.waitForTimeout(800);
  const end = await sample(page, true);
  const events = [...media];
  const singing = samples.filter((s) => s.drawn !== null && s.clock === "audio");
  const gap = (s: Sample) => Math.abs(s.audio - (s.drawn ?? NaN));
  const inFrame = singing.filter((s) => s.inFrame), anytime = singing.filter((s) => !s.inFrame);
  // the sound's speed between samples (an outside pause shows as 0)
  const rates = inFrame.slice(1).map((s, i) => (s.audio - inFrame[i].audio) / (s.wall - inFrame[i].wall)).sort((a, b) => a - b);
  report.clip = {
    samples,
    mediaEvents: events,
    clocks: [...new Set(samples.map((s) => s.clock))],
    singingSamples: singing.length,
    largestGapInFrameMs: 1000 * Math.max(...inFrame.map(gap)),
    largestGapAnyMomentMs: 1000 * Math.max(...anytime.map(gap)),
    soundRateMedian: rates[Math.floor(rates.length / 2)] ?? null,
    soundRateRange: rates.length ? [rates[0], rates[rates.length - 1]] : null,
    atEnd: end,
    stopShownAtEnd: await stopShown(page),
    restPictureAtEnd: same(rest, await canvasShot(page)),
  };

  // ---- paused and resumed from outside the page (as the system's media controls do): the throat holds, then goes on;
  // started from outside while the song is off: the sound stops again
  await singButton(page).click();
  await page.waitForTimeout(1500);
  await page.evaluate(() => window.__catSing?.audio?.pause());
  await page.waitForTimeout(200);
  const held0 = await sample(page, true);
  await page.waitForTimeout(1000);
  const held1 = await sample(page, true);
  await page.evaluate(() => window.__catSing?.audio?.play());
  await page.waitForTimeout(1000);
  const resumed = await sample(page, true);
  await singButton(page).click();
  await page.evaluate(() => window.__catSing?.audio?.play());
  await page.waitForTimeout(500);
  report.outside = {
    pausedHolds: held0.drawn !== null && held0.drawn === held1.drawn && held1.clock === "audio",
    held: held1,
    resumedFollows: resumed.drawn !== null && held1.drawn !== null && resumed.drawn > held1.drawn + 0.8 && Math.abs(resumed.audio - resumed.drawn) < 0.02,
    resumed,
    playWhileOffIsPaused: await page.evaluate(() => window.__catSing?.audio?.paused === true && window.__catSing.clock === "off"),
  };

  // ---- moving (the sway on), turned, zoomed and sent home while it sings
  await open(bundle, "");
  await singButton(page).click();
  await page.waitForTimeout(800);
  const box = await page.locator("#cat canvas").boundingBox();
  if (box) {
    const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
    await page.mouse.move(cx, cy);
    await page.mouse.down();
    await page.mouse.move(cx + 120, cy + 30, { steps: 12 });
    await page.mouse.up();
    await page.mouse.wheel(0, -300);
    await page.waitForTimeout(500);
  }
  const turned = await sample(page, true);
  await page.locator("#cat canvas").dblclick();
  await page.waitForTimeout(1200);
  const home = await sample(page, true);
  report.handled = { afterDragAndZoom: turned, afterDoubleClick: home, stillFollowing: [turned, home].every((s) => s.clock === "audio" && s.drawn !== null && Math.abs(s.audio - s.drawn) < 0.02) };
  await singButton(page).click();

  // ---- the throat switched off: Play leaves it off, and the switch leaves the song playing
  await open(bundle, "still=1&throat=0");
  const throatBefore = await throatOn(page);
  await singButton(page).click();
  await page.waitForTimeout(1500);
  const hidden = await sample(page, true);
  const throatAfterPlay = await throatOn(page);
  await page.getByText("Throat", { exact: true }).click();
  await page.waitForTimeout(1000);
  const switchedOn = await sample(page, true);
  await page.getByText("Throat", { exact: true }).click();
  await page.waitForTimeout(1000);
  const switchedOff = await sample(page, true);
  report.hiddenThroat = {
    throatOnBefore: throatBefore,
    throatOnAfterPlay: throatAfterPlay,
    afterPlay: hidden,
    switchedOn,
    switchedOff,
    songPlayedOn: [hidden, switchedOn, switchedOff].every((s, i, all) => s.clock === "audio" && s.drawn !== null && (i === 0 || s.audio > all[i - 1].audio + 0.5)),
  };
  await singButton(page).click();

  // ---- the page with the video: every animation frame of the song, the video's time against the sound's, and each
  // frame the video shows against the sound's time then; Stop and the end both rest it
  if (args.includes("--video")) {
    const restVideo = () => page.evaluate(() => {
      const v = window.__catSing?.video;
      return { paused: v?.paused ?? null, time: v?.currentTime ?? null };
    });
    await open(videoPage, videoQuery);
    await singButton(page).click();
    await page.waitForTimeout(3000);
    await singButton(page).click();
    await page.waitForTimeout(300);
    const stopped = await restVideo();
    await singButton(page).click();
    const run = await page.evaluate(
      () =>
        new Promise<{ gaps: [number, number][]; shown: [number, number][]; seeks: number[] }>((done) => {
          const s = window.__catSing, a = s?.audio, v = s?.video;
          if (!s || !a || !v) return done({ gaps: [], shown: [], seeks: [] });
          // [the sound's time, the gap]
          const gaps: [number, number][] = [], shown: [number, number][] = [];
          const seeks: number[] = [];
          let over = false;
          v.addEventListener("seeking", () => seeks.push(a.currentTime));
          const onFrame = (_: number, m: VideoFrameCallbackMetadata) => {
            if (over) return;
            if (s.clock === "audio") shown.push([a.currentTime, m.mediaTime - a.currentTime]);
            v.requestVideoFrameCallback(onFrame);
          };
          v.requestVideoFrameCallback(onFrame);
          const tick = () => {
            over = s.clock === "off";
            if (over) return done({ gaps, shown, seeks });
            if (s.clock === "audio" && !v.seeking) gaps.push([a.currentTime, v.currentTime - a.currentTime]);
            requestAnimationFrame(tick);
          };
          requestAnimationFrame(tick);
        }),
    );
    await page.waitForTimeout(500);
    const atEnd = await restVideo(), stopShownAtEnd = await stopShown(page);
    // the video page opened mid-song: the clip joins the sound
    await open(bundle, "still=1");
    await singButton(page).click();
    await page.waitForTimeout(4000);
    await page.getByRole("link", { name: "With the video" }).click();
    await page.waitForTimeout(2000);
    const joined = await page.evaluate(() => {
      const s = window.__catSing;
      return { sound: s?.audio?.currentTime ?? NaN, video: s?.video?.currentTime ?? NaN, paused: s?.video?.paused ?? null };
    });
    await singButton(page).click();
    const ms = (x: [number, number][]) => {
      const q = x.map(([, g]) => g).sort((p, r) => p - r), at = (f: number) => Math.round(1000 * (q[Math.floor(f * (q.length - 1))] ?? NaN));
      const worst = x.reduce((w, p) => (Math.abs(p[1]) > Math.abs(w[1]) ? p : w), [NaN, 0]);
      return { n: q.length, minMs: at(0), medianMs: at(0.5), p99Ms: at(0.99), maxMs: at(1), largestAbsMs: Math.round(1000 * Math.abs(worst[1])), largestAtSoundTime: worst[0] };
    };
    report.video = {
      afterSecondPress: stopped,
      timeMinusSound: ms(run.gaps),
      shownFrameMinusSound: ms(run.shown),
      seeksAtSoundTimes: run.seeks,
      atEnd,
      stopShownAtEnd,
      joinedMidSong: { ...joined, gapMs: Math.round(1000 * (joined.video - joined.sound)) },
    };
  }

  // ---- no sound: the timer
  if (silent) {
    await open(silent, "still=1");
    await singButton(page).click();
    await page.waitForTimeout(200);
    const a = await sample(page, true);
    await page.waitForTimeout(2000);
    const b = await sample(page, true);
    report.silent = { first: a, second: b, rate: b.drawn !== null && a.drawn !== null ? (b.drawn - a.drawn) / (b.wall - a.wall) : null };
    await singButton(page).click();
  }
} finally {
  await browser.close();
}
const outside = requests.filter((u) => !/^(file|data|blob):/.test(u) && !(origin && u.startsWith(`${origin}/`)));
report.requests = { total: requests.length, kinds: [...new Set(requests.map((u) => u.split(":")[0]))], outside };
report.errors = errors;
const text = JSON.stringify(report, null, 1);
if (out) writeFileSync(out, text + "\n");
const { samples: _s, ...clip } = report.clip as Record<string, unknown>;
console.log(JSON.stringify({ ...report, clip }, null, 1));
if (errors.length || outside.length) process.exit(1);
