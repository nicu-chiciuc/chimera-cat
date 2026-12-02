/**
 * Checks the performing cat keeps its throat inside, for every frame and every half frame of the
 * song, with the page's own code (perform.ts, poses.ts, throat.ts):
 *   bun tools/cattrace/perform_check.ts [--out perform-check.json]
 * The head's turn bends space (perform.ts `Bend`), and the shell and the throat both go through it.
 * A throat point is inside the bent shell exactly when it was inside the rest shell, as long as
 * the bend never folds space over itself, so this measures:
 * - the bend's Jacobian determinant on the dense shell slices (cat-rings.bin) in the neck's band,
 *   where the turn fades out; for a slice the determinant is linear in x and z, so its least value
 *   over the slice's inside is on the outline, and the slice points cover the inside too;
 * - every drawn throat point's margin inside the rest shell (throat.ts's `inside()`, the nearest slice);
 * - the bent throat's clearance from the bent shell's points (unsigned, as a check on the above).
 */
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { parseCatRings } from "../../src/cat/lines.ts";
import { parsePoses, poseSampler } from "../../src/cat/poses.ts";
import { parseThroat } from "../../src/cat/throat.ts";
import { Bend, faceAt, HEAD_Y, NECK_Y, parseMotion, type Face } from "../../src/cat/perform.ts";

const CAT = resolve(import.meta.dir, "../../src/cat");
const json = (f: string): unknown => JSON.parse(readFileSync(`${CAT}/${f}`, "utf8"));
const poses = parsePoses(json("throat-poses.generated.json"));
const throat = parseThroat(json("throat.generated.json"), poses);
const motion = parseMotion(json("motion-track.generated.json"));
const shell = parseCatRings(new Uint8Array(readFileSync(`${CAT}/cat-rings.bin`)).buffer);

const slices = shell.rings.slice(0, shell.shell).map(({ start, count }) => {
  const xz: [number, number][] = [];
  for (let i = start; i < start + count; i++) xz.push([shell.pos[3 * i], shell.pos[3 * i + 2]]);
  return { y: shell.pos[3 * start + 1], xz };
});
const sliceAt = (y: number) => slices.reduce((b, s) => (Math.abs(s.y - y) < Math.abs(b.y - y) ? s : b));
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

// the body's slice points (no ear flaps), and those in the band where the turn fades
const bodyN = shell.rings[shell.shell - 1].start + shell.rings[shell.shell - 1].count;
const body = shell.pos.subarray(0, 3 * bodyN);
const bandIdx: number[] = [];
for (let i = 0; i < bodyN; i++) if (body[3 * i + 1] > NECK_Y - 0.01 && body[3 * i + 1] < HEAD_Y + 0.01) bandIdx.push(i);

const sample = poseSampler(poses);
const pose = new Float32Array(3 * poses.points), bent = new Float32Array(pose.length), bentBody = new Float32Array(body.length);
const bend = new Bend(), face: Face = { on: 1, mouth: 0, eyeL: 1, eyeR: 1, yaw: 0, pitch: 0, roll: 0 };
const H = 1e-3, probe = new Float32Array(18), probeOut = new Float32Array(18);

/** the bend's Jacobian determinant at a point */
function det(x: number, y: number, z: number): number {
  for (let a = 0; a < 3; a++)
    for (let s = 0; s < 2; s++) {
      const o = 3 * (2 * a + s);
      probe[o] = x;
      probe[o + 1] = y;
      probe[o + 2] = z;
      probe[o + a] += s ? -H : H;
    }
  bend.apply(probe, 0, probeOut, 0, 6);
  const c = (a: number, k: number) => (probeOut[6 * a + k] - probeOut[6 * a + 3 + k]) / (2 * H);
  return c(0, 0) * (c(1, 1) * c(2, 2) - c(2, 1) * c(1, 2)) - c(1, 0) * (c(0, 1) * c(2, 2) - c(2, 1) * c(0, 2)) + c(2, 0) * (c(0, 1) * c(1, 2) - c(1, 1) * c(0, 2));
}

/** a hash of the bent shell's points for the clearance */
const CELL = 0.6;
function nearest(grid: Map<string, number[]>, x: number, y: number, z: number): number {
  const gx = Math.floor(x / CELL), gy = Math.floor(y / CELL), gz = Math.floor(z / CELL);
  let best = Infinity;
  for (let a = -1; a <= 1; a++)
    for (let b = -1; b <= 1; b++)
      for (let c = -1; c <= 1; c++) {
        const cell = grid.get(`${gx + a},${gy + b},${gz + c}`);
        if (cell) for (const i of cell) best = Math.min(best, Math.hypot(bentBody[3 * i] - x, bentBody[3 * i + 1] - y, bentBody[3 * i + 2] - z));
      }
  return best;
}

let worstDet = Infinity, worstDetAt = "", worstIn = Infinity, worstInAt = "", worstClear = Infinity, worstClearAt = "", outside = 0;
const perFrame: { t: number; det: number; inside: number; clearance: number }[] = [];
for (let h = 0; h <= 2 * (poses.frames - 1); h++) {
  const t = h / 2 / poses.fps;
  faceAt(motion, t, face);
  bend.set(face);
  sample(t, pose);
  bend.apply(pose, 0, bent, 0, poses.points);
  bend.apply(body, 0, bentBody, 0, bodyN);
  let d = Infinity;
  for (const i of bandIdx) d = Math.min(d, det(body[3 * i], body[3 * i + 1], body[3 * i + 2]));
  const grid = new Map<string, number[]>();
  for (let i = 0; i < bodyN; i++) {
    const k = `${Math.floor(bentBody[3 * i] / CELL)},${Math.floor(bentBody[3 * i + 1] / CELL)},${Math.floor(bentBody[3 * i + 2] / CELL)}`;
    const cell = grid.get(k);
    if (cell) cell.push(i);
    else grid.set(k, [i]);
  }
  let m = Infinity, clear = Infinity, out = false;
  for (const l of throat.lines) {
    // a trachea ring shows only once it has risen past the trachea's end (throat.ts)
    if (l.trachea && pose[3 * l.start + 1] <= poses.end) continue;
    for (let i = l.start; i < l.start + l.n; i++) {
      const v = inside(pose[3 * i], pose[3 * i + 1], pose[3 * i + 2]);
      if (v < 0) out = true;
      m = Math.min(m, v);
      clear = Math.min(clear, nearest(grid, bent[3 * i], bent[3 * i + 1], bent[3 * i + 2]));
    }
  }
  if (out) outside++;
  const at = `t ${t.toFixed(3)} s (frame ${h / 2})`;
  if (d < worstDet) [worstDet, worstDetAt] = [d, at];
  if (m < worstIn) [worstIn, worstInAt] = [m, at];
  if (clear < worstClear) [worstClear, worstClearAt] = [clear, at];
  perFrame.push({ t, det: +d.toFixed(4), inside: +m.toFixed(4), clearance: +clear.toFixed(4) });
}
const lines = [
  `frames and half frames checked: ${perFrame.length}`,
  `bend's least Jacobian determinant in the neck band (${bandIdx.length} slice points): ${worstDet.toFixed(3)} at ${worstDetAt}${worstDet > 0 ? " (positive everywhere: the bend never folds)" : " (FOLDS)"}`,
  `throat's least margin inside the shell (rest frame, as drawn): ${worstIn.toFixed(3)} units at ${worstInAt}; frames with a point outside: ${outside}`,
  `bent throat's least clearance from the bent shell's points: ${worstClear.toFixed(3)} units at ${worstClearAt}`,
];
console.log(lines.join("\n"));
const outArg = process.argv.indexOf("--out");
if (outArg > 0) writeFileSync(process.argv[outArg + 1], JSON.stringify({ summary: lines, perFrame }));
if (worstDet <= 0 || outside) process.exit(1);
