/**
 * CHIMERA's throat for the cat page: `src/cat/throat.generated.json`.
 *   bun tools/cattrace/throat.ts --chimera <checkout>   (chimera.ts)
 *
 * CHIMERA's head renderer (src/ui/render/anatomy3d.ts) draws one frame of the male voice at rest, as the
 * app opens (the store's articulation, no voice playing), while a recorder stands in for its line
 * kit (Beams). Lines drawn inside its tongue, airway, velum, epiglottis and larynx methods are the
 * throat, and so are the midline outlines update() draws for the same parts (picked by colour).
 * The frame is drawn twice, seen from the side and from the front, to learn which lines fade as
 * the head turns and how (`fade` in the file), so the page can fade them the same way.
 *
 * Then one uniform scale and a shift put it in the cat (cat units: x to the viewer's right, y up,
 * z towards the viewer): the airway's mouth end behind the traced mouth, the pharynx in the middle
 * of the neck, then the whole throat a little further back (`SEAT`). Every point is checked to lie
 * inside the cat's shell.
 *
 * With `--sing`, it also draws the throat from the side for every frame of
 * `src/cat/sing-track.generated.json` (the articulation and the vocal folds' telemetry stand-in of
 * src/cat/sing.ts), placed by the same fit, and checks each frame draws the same lines with the
 * same point counts as the rest pose. Out: `$CAT_DATA/work/sing/throat-frames.json` (the lines) and
 * `throat-frames.bin` (float32 points, frame after frame), or with `--frame N` that one frame as
 * `throat-frame-N.json` in this file's own format. The rest file is not rewritten then.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { parseCatLines, parseCatRings } from "../../src/cat/lines.ts";
import { articAt, parseSingTrack, teleAt } from "../../src/cat/sing.ts";
import type { HumanArtic, HumanFrame } from "../../vendor/chimera/wasm/types.ts";
import type { TelemetryMessage } from "../../vendor/chimera/worklet/protocol.ts";
import { load, type Analysis, type Anatomy, type Body, type Engine, type Harness } from "./chimera.ts";

const harness: Harness = await load("tests/harness.ts");
await harness.initEngine();
// these read the engine's tables as they load: after the engine. Beams and the colours are the
// checkout's own (the head draws with them), typed by the vendored copies of the same files.
const [{ Anatomy3D }, { Beams }, { VoiceModel }, { PRESETS }, { NEUTRAL, restTip }, { V }]: [
  Anatomy,
  typeof import("../../vendor/chimera/ui/render/beams3d.ts"),
  Analysis,
  Body,
  Engine,
  typeof import("../../vendor/chimera/ui/colors.ts"),
] = await Promise.all([
  load("src/ui/render/anatomy3d.ts"),
  load("src/ui/render/beams3d.ts"),
  load("src/ui/analysis.ts"),
  load("src/ui/body.ts"),
  load("src/wasm/engine.ts"),
  load("src/ui/colors.ts"),
]);

const CAT = resolve(import.meta.dir, "../../src/cat");
const OUT = `${CAT}/throat.generated.json`;

/** the parts, by the Anatomy3D method that draws them */
const PARTS = ["tongue", "airway", "velum", "epiglottis", "larynx"] as const;
type Part = (typeof PARTS)[number];

interface Rec {
  part: Part | null;
  color: string;
  width: number;
  alpha: number;
  hot: boolean;
  pts: number[];
}

// ---- the recorder
let part: Part | null = null;
let recs: Rec[] = [];
Beams.prototype.line = function (a, n, color, width, o = {}) {
  if (n < 2) return;
  const pts = Array.from(a).slice(0, 3 * n);
  if (o.close) pts.push(pts[0], pts[1], pts[2]);
  recs.push({ part, color, width, alpha: (o.alpha ?? 1) * this.gain, hot: !!o.hot, pts });
};
Beams.prototype.seg = function () {
  if (part) throw new Error(`throat: ${part} drew a lone segment (only the voice's air does, and none plays here)`);
};
const proto = Anatomy3D.prototype;
for (const name of PARTS) {
  const draw: unknown = Reflect.get(proto, name);
  if (typeof draw !== "function") throw new Error(`throat: Anatomy3D has no ${name} method any more`);
  Reflect.set(proto, name, function (this: unknown, ...args: unknown[]) {
    part = name;
    try {
      return draw.apply(this, args);
    } finally {
      part = null;
    }
  });
}

/** the midline outlines update() draws itself, by colour and width: the tongue's, the soft palate's */
function ownPart(r: Rec): Part | null {
  if (r.color === V.green && r.width === 1.6) return "tongue";
  if (r.color === V.white && r.width === 1.25) return "velum";
  return null;
}

// ---- one frame at rest, from the side (+z) and from the front (+x), each from far away (no perspective)
const model = new VoiceModel(PRESETS.male, 48000);
const tip = restTip(NEUTRAL.jaw, NEUTRAL.tbX, NEUTRAL.tbY);
const artic = { ...NEUTRAL, ttX: tip.x, ttY: tip.y };
const f = model.frame(artic);
const head = new Anatomy3D();
head.drawing = { ...head.drawing, mounted: true };
head.resize(800, 800);
const centre = head.poses(model).target;
const FAR = 1e5;
const draw = (dir: [number, number, number], a: HumanArtic = artic, fr: HumanFrame = f, tele: TelemetryMessage | null = null, dt = 0): Rec[] => {
  recs = [];
  head.camera.position.set(centre.x + dir[0] * FAR, centre.y + dir[1] * FAR, centre.z + dir[2] * FAR);
  head.camera.lookAt(centre);
  head.update(model, fr, a, tele, { pressure: false, particles: false, grid: false, calipers: false }, dt);
  return recs.map((r) => ({ ...r, part: r.part ?? ownPart(r) }));
};
const side = draw([0, 0, 1]), front = draw([1, 0, 0]);
if (side.length !== front.length) throw new Error("throat: the two views drew different lines");

// ---- how each line fades as the head turns (anatomy3d.ts update(): cut, artCut, the airway rings' facing)
type Fade = "cut" | "art" | "ring" | null;
const close = (a: number, b: number) => Math.abs(a - b) < 1e-6;
const lines = side.flatMap((r, i) => {
  if (!r.part) return [];
  const q = front[i].alpha / r.alpha;
  let fade: Fade = null, normal: [number, number] | null = null;
  if (close(q, 0.22)) fade = "cut";
  else if (close(q, 0.45)) fade = "art";
  else if (!close(q, 1)) {
    // an airway ring: the plane holds the grid line (ux, uy) and z; seen along its normal it fades to 0.35
    const p = r.pts, h = Math.floor(p.length / 6) * 3;
    const ux = p[0] - p[h], uy = p[1] - p[h + 1], l = Math.hypot(ux, uy);
    normal = [uy / l, -ux / l];
    if (r.part !== "airway" || Math.abs(q - (1 - 0.65 * normal[0] ** 2)) > 1e-3) throw new Error(`throat: a ${r.part} line fades by ${q.toFixed(3)} from the front, not as anatomy3d.ts did`);
    fade = "ring";
  }
  return [{ ...r, part: r.part, fade, normal }];
});

// ---- the cat: its mouth (the traced line's lowest stretch) and its shell's slices
const catLines = parseCatLines(JSON.parse(readFileSync(`${CAT}/cat-lines.json`, "utf8")));
const shell = parseCatRings(new Uint8Array(readFileSync(`${CAT}/cat-rings.bin`)).buffer);
const mouthLine = catLines.groups.find((g) => g.name === "mouth")?.lines.flatMap((l) => Array.from(l));
const noseLine = catLines.groups.find((g) => g.name === "nose")?.lines.flatMap((l) => Array.from(l));
if (!mouthLine || !noseLine) throw new Error("throat: cat-lines.json has no mouth or nose");
const pts3 = (a: number[]) => Array.from({ length: a.length / 3 }, (_, i) => [a[3 * i], a[3 * i + 1], a[3 * i + 2]]);
const mouthPts = pts3(mouthLine), mouthBottom = Math.min(...mouthPts.map((p) => p[1]));
// the mouth's opening: the lowest 0.6 units of the line (above that it is the philtrum)
const opening = mouthPts.filter((p) => p[1] < mouthBottom + 0.6);
const mean = (ps: number[][], k: number) => ps.reduce((s, p) => s + p[k], 0) / ps.length;
/** the head's midline: the nose's middle */
const midX = (Math.min(...pts3(noseLine).map((p) => p[0])) + Math.max(...pts3(noseLine).map((p) => p[0]))) / 2;
const mouthY = mean(opening, 1), mouthZ = mean(opening, 2);

/** the body slices: height and the closed outline (x, z) */
const slices = shell.rings.slice(0, shell.shell).map(({ start, count }) => {
  const xz: [number, number][] = [];
  for (let i = start; i < start + count; i++) xz.push([shell.pos[3 * i], shell.pos[3 * i + 2]]);
  return { y: shell.pos[3 * start + 1], xz };
});
const sliceAt = (y: number) => slices.reduce((b, s) => (Math.abs(s.y - y) < Math.abs(b.y - y) ? s : b));
/** the shell's front and back on the midline at a height */
function depthAt(y: number): [number, number] {
  let back = Infinity, front = -Infinity;
  const xz = sliceAt(y).xz;
  for (let i = 0; i < xz.length; i++) {
    const [x0, z0] = xz[i], [x1, z1] = xz[(i + 1) % xz.length];
    if ((x0 - midX) * (x1 - midX) > 0 || x0 === x1) continue;
    const z = z0 + ((midX - x0) / (x1 - x0)) * (z1 - z0);
    back = Math.min(back, z);
    front = Math.max(front, z);
  }
  return [back, front];
}
/** how far inside the shell's slice (x, z) is at height y (negative: outside) */
function inside(x: number, y: number, z: number): number {
  const s = sliceAt(y).xz;
  let d = Infinity, in_ = false;
  for (let i = 0, j = s.length - 1; i < s.length; j = i++) {
    const [xi, zi] = s[i], [xj, zj] = s[j];
    if (zi > z !== zj > z && x < ((xj - xi) * (z - zi)) / (zj - zi) + xi) in_ = !in_;
    const ex = xj - xi, ez = zj - zi, t = Math.max(0, Math.min(1, ((x - xi) * ex + (z - zi) * ez) / (ex * ex + ez * ez || 1)));
    d = Math.min(d, Math.hypot(x - xi - t * ex, z - zi - t * ez));
  }
  return in_ ? d : -d;
}

// ---- the fit. Landmarks in body cm: the airway's mouth end (the middle of its last grid line, as
// the airway's rings hang it) and the glottis. The mouth end goes BEHIND units behind the traced
// mouth's opening; the glottis on the midline halfway between the shell's front and back at its height.
// That sets the scale; then the whole throat sits SEAT units further back, because singing pushes
// the lips' end of the airway up to 0.35 units forward of where it rests (round 5).
const BEHIND = 0.45, SEAT = 0.5;
const grid = f.grid, last = grid[grid.length - 1];
const ux = last.outer.x - last.inner.x, uy = last.outer.y - last.inner.y, ul = Math.hypot(ux, uy);
const mouthEnd = { x: last.outer.x - (ux / ul) * (last.d / 2), y: last.outer.y - (uy / ul) * (last.d / 2) };
const gl = f.glottis;
const mouthAt: [number, number, number] = [midX, mouthY, mouthZ - BEHIND];
let s = 0.5;
for (let it = 0; it < 50; it++) {
  const [back, front] = depthAt(mouthAt[1] - (mouthEnd.y - gl.y) * s);
  s = (mouthAt[2] - (back + front) / 2) / (mouthEnd.x - gl.x);
}
mouthAt[2] -= SEAT;
/** body cm → cat units: forward is towards the viewer, the face's right side is the viewer's left */
const place = (x: number, y: number, z: number): [number, number, number] => [
  mouthAt[0] - s * z,
  mouthAt[1] + s * (y - mouthEnd.y),
  mouthAt[2] + s * (x - mouthEnd.x),
];
const r3 = (v: number) => Math.round(v * 1000) / 1000;
let worst = Infinity, worstAt = "";
const out = lines.map((l) => {
  const p: number[] = [];
  for (let i = 0; i < l.pts.length; i += 3) {
    const q = place(l.pts[i], l.pts[i + 1], l.pts[i + 2]);
    const m = inside(q[0], q[1], q[2]);
    if (m < worst) (worst = m), (worstAt = `${l.part} at ${q.map((v) => v.toFixed(2)).join(", ")}`);
    p.push(...q.map(r3));
  }
  return {
    part: l.part,
    color: l.color,
    width: l.width,
    alpha: r3(l.alpha),
    ...(l.hot ? { hot: true } : {}),
    ...(l.fade ? { fade: l.fade } : {}),
    // the ring's normal, turned into the cat's frame as the points are
    ...(l.normal ? { normal: [0, r3(l.normal[1]), r3(l.normal[0])] } : {}),
    p,
  };
});
if (worst < 0.2) throw new Error(`throat: ${worstAt} is only ${worst.toFixed(2)} units inside the cat`);

const [glX, glY, glZ] = place(gl.x, gl.y, 0);
const range = (k: number) => {
  let a = Infinity, b = -Infinity;
  for (const l of lines) for (let i = k; i < l.pts.length; i += 3) (a = Math.min(a, l.pts[i])), (b = Math.max(b, l.pts[i]));
  return [r3(a), r3(b)];
};
/** in CHIMERA's body cm: the head's centre (x, y) and the throat's extent (x0, x1, y0, y1), for the compare sheet */
const source = { centre: [r3(centre.x), r3(centre.y)], box: [...range(0), ...range(1)] };
const file = {
  version: 1,
  note: "Generated by tools/cattrace/throat.ts from src/ui/render/anatomy3d.ts; never edit. Cat units.",
  // centre: the head's middle, which its fades are measured from
  fit: { scale: r3(s), mouth: mouthAt.map(r3), glottis: [glX, glY, glZ].map(r3), centre: place(centre.x, centre.y, centre.z).map(r3), margin: r3(worst), source },
  lines: out,
};
const json = JSON.stringify(file);
const args = process.argv.slice(2);
if (!args.includes("--sing")) {
  writeFileSync(OUT, json + "\n");
  console.log(`${OUT}: ${(json.length / 1024).toFixed(1)} KB, ${out.length} lines (${PARTS.map((p) => `${p} ${out.filter((l) => l.part === p).length}`).join(", ")})`);
  console.log(`body cm: head centre ${source.centre.join(", ")}; throat x, x, y, y ${source.box.join(", ")}`);
  console.log(`scale ${s.toFixed(4)} units per cm; mouth end at ${mouthAt.map((v) => v.toFixed(2)).join(", ")}; glottis at ${[glX, glY, glZ].map((v) => v.toFixed(2)).join(", ")}; closest to the surface: ${worstAt}, ${worst.toFixed(2)} inside`);
} else {
  // ---- the throat singing: each frame of the track, from the side, placed by the rest pose's fit
  if (!process.env.CAT_DATA) throw new Error("throat: --sing writes to $CAT_DATA/work/sing; set CAT_DATA");
  const SING = resolve(process.env.CAT_DATA, "work/sing");
  const track = parseSingTrack(JSON.parse(readFileSync(`${CAT}/sing-track.generated.json`, "utf8")));
  const at = args.indexOf("--frame");
  const only = at >= 0 ? Number(args[at + 1]) : null;
  if (only !== null && !(Number.isInteger(only) && only >= 0 && only < track.frames)) throw new Error(`throat: --frame takes 0..${track.frames - 1}`);
  interface Drawn {
    part: Part;
    color: string;
    width: number;
    hot: boolean;
    alpha: number;
    n: number;
    p: number[];
  }
  const kind = (l: { part: Part | null; color: string; width: number; hot?: boolean; n: number }) => `${l.part} ${l.color} ${l.width} ${!!l.hot} ${l.n}`;
  /** which line of `of` each line of `template` is (-1: not drawn), in order; null when `of` has one the template lacks */
  const align = (template: string[], of: string[]): number[] | null => {
    let j = 0;
    const m = template.map((k) => (j < of.length && of[j] === k ? j++ : -1));
    return j === of.length ? m : null;
  };
  let closest = Infinity, closestAt = "";
  const frames: Drawn[][] = [];
  /** frames with a point outside the cat, by part */
  const outside = new Map<Part, number[]>();
  for (let i = only ?? 0; i < (only === null ? track.frames : only + 1); i++) {
    const t = i / track.fps, a = articAt(track, t);
    // the folds replay at the head's slow stroboscope speed, as the page will run them
    const got = draw([0, 0, 1], a, model.frame(a), teleAt(track, t, a), 1 / track.fps);
    frames.push(got.flatMap((r) => {
      if (!r.part) return [];
      const p: number[] = [];
      for (let k = 0; k < r.pts.length; k += 3) {
        const q = place(r.pts[k], r.pts[k + 1], r.pts[k + 2]);
        const m = inside(q[0], q[1], q[2]);
        if (m < closest) (closest = m), (closestAt = `frame ${i}, ${r.part}`);
        const o = outside.get(r.part) ?? [];
        if (m < 0 && o[o.length - 1] !== i) outside.set(r.part, [...o, i]);
        p.push(...q);
      }
      return [{ part: r.part, color: r.color, width: r.width, hot: r.hot, alpha: r.alpha, n: r.pts.length / 3, p }];
    }));
  }
  // the lines every frame draws, in order: the frame with the most, if every other frame's lines are among them
  const most = frames.reduce((b, f) => (f.length > b.length ? f : b));
  const template = most.map(kind);
  const rest = align(template, out.map((l) => kind({ ...l, n: l.p.length / 3 })));
  const maps = frames.map((f) => align(template, f.map(kind)));
  if (!rest || maps.some((m) => !m)) throw new Error("throat: the frames draw lines that do not line up with one another or with the rest pose");
  /** each template line's fade, from the rest pose's line, or the line before of its kind */
  const meta = most.map((l, k) => {
    let r = rest[k];
    for (let j = k; r < 0 && j > 0 && template[j - 1] === template[k]; j--) r = rest[j - 1];
    const from = r >= 0 ? out[r] : null;
    const shown = maps.filter((m) => m && m[k] >= 0).length;
    // the pose set (poses.py) keeps one alpha per line
    frames.forEach((f, i) => {
      const got = maps[i]?.[k] ?? -1;
      if (got >= 0 && Math.abs(f[got].alpha - l.alpha) > 1e-6) throw new Error(`throat: a ${l.part} line's alpha changes while singing (frame ${i})`);
    });
    return { part: l.part, color: l.color, width: l.width, alpha: r3(l.alpha), ...(l.hot ? { hot: true } : {}), ...(from?.fade ? { fade: from.fade } : {}), n: l.n, ...(shown < frames.length ? { shown } : {}) };
  });
  if (only !== null) {
    const f = frames[0];
    const one = { ...file, note: `Throat at frame ${only} of src/cat/sing-track.generated.json, by tools/cattrace/throat.ts --sing (side view; ring normals left out).`, lines: f.map((l, k) => ({ ...meta[maps[0]?.indexOf(k) ?? k], n: undefined, shown: undefined, p: l.p.map(r3) })) };
    writeFileSync(`${SING}/throat-frame-${only}.json`, JSON.stringify(one) + "\n");
  } else {
    const n = most.reduce((s, l) => s + l.n, 0);
    const bin = new Float32Array(frames.length * n * 3).fill(NaN);
    frames.forEach((f, i) => {
      const m = maps[i];
      let o = i * n * 3;
      most.forEach((l, k) => {
        const got = m ? m[k] : -1;
        if (got >= 0) bin.set(f[got].p, o);
        o += 3 * l.n;
      });
    });
    // the cat's midline from the side, for context: each slice's height, back and front
    const profile = slices.map((sl) => [sl.y, ...depthAt(sl.y)].map(r3)).filter((v) => v.every(Number.isFinite));
    writeFileSync(`${SING}/throat-frames.json`, JSON.stringify({ frames: frames.length, fps: track.fps, points: n, lines: meta, profile }) + "\n");
    writeFileSync(`${SING}/throat-frames.bin`, new Uint8Array(bin.buffer));
  }
  const optional = meta.filter((l) => "shown" in l);
  console.log(`${SING}: ${frames.length} frame(s), ${most.length} lines; ${optional.length ? optional.map((l) => `a ${l.part} line of ${l.n} points drawn in ${l.shown}`).join(", ") : "every line in every frame"}; the rest are drawn in every frame with the rest pose's point counts; closest to the cat's surface ${closest.toFixed(2)} (${closestAt})`);
  for (const [p, f] of outside) console.log(`  ${p} pokes out of the cat in ${f.length} frames: ${f.join(" ")}`);
}
head.dispose();
