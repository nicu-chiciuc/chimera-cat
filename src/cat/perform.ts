/**
 * The kitten's own performance: the motion track measured from the video
 * (`motion-track.generated.json`) and its traced extreme shapes (`motion-shapes.generated.json`),
 * from tools/cattrace/motion_*.py. `faceAt` gives the mouth, each eye's opening and the head's pose
 * at a song time; `Bend` turns the head by that pose, fading the turn out down the neck so the body
 * stays put; `FaceShapes` blends the mouth, lids and teeth.
 */
import * as THREE from "three";
import type { PawTrack } from "./paws.ts";

/** a moment of the performance; `on` 0 is the page at rest, 1 the shapes and pose fully applied */
export interface Face {
  on: number;
  mouth: number;
  /** eye openings, viewer's left (x < 0) and right: 0 shut .. 1 wide */
  eyeL: number;
  eyeR: number;
  /** degrees, three.js Euler order YXZ: +yaw nose to the viewer's right, +pitch nose down, +roll anticlockwise as seen */
  yaw: number;
  pitch: number;
  roll: number;
}

/** what the page needs to perform */
export interface CatPerformance {
  motion: Motion;
  shapes: FaceShapes;
  paws: PawTrack;
}

export const REST_FACE: Readonly<Face> ={ on: 0, mouth: 0, eyeL: 1, eyeR: 1, yaw: 0, pitch: 0, roll: 0 };

type Channel = "mouth" | "eyeL" | "eyeR" | "yaw" | "pitch" | "roll";
const CHANNELS: Channel[] = ["mouth", "eyeL", "eyeR", "yaw", "pitch", "roll"];

export interface Motion {
  fps: number;
  frames: number;
  /** per channel, per frame, after the rules below */
  track: Record<Channel, Float32Array>;
  /**
   * per frame, where the head's middle is in the video (x, y down, as shares of the frame) and its
   * width over the frame's, averaged within the shot over ±2 frames (the width over ±3)
   */
  place: { x: Float32Array; y: Float32Array; size: Float32Array };
}

/**
 * Pitch is measured by turning the shell's outline onto the kitten's, so its size follows the
 * shell's guessed crown and reads too large where the head bows (shot 6 starts at +41°, where the
 * video's kitten bows about +20°). It goes through a soft limit, PITCH · tanh(p / PITCH).
 */
export const PITCH = 24;
/** confidence below which a value is eased over its neighbours, fully at LOW_CONF and under */
const LOW_CONF = 0.35, OK_CONF = 0.65;
/** frames: the widest ease, for the least sure values */
const EASE_FRAMES = 6;
/** frames: the pose's ease across the video's cuts, so a cut turns the head quickly but not in one frame */
const CUT_EASE = 1.5;

const isRecord = (x: unknown): x is Record<string, unknown> => typeof x === "object" && x !== null;
const isNums = (x: unknown, n?: number): x is number[] =>
  Array.isArray(x) && (n === undefined || x.length === n) && x.every((v) => typeof v === "number" && Number.isFinite(v));
const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** a Gaussian average per frame over `sigma[i]` frames, weighted by `w`, within `same` neighbours */
function ease(v: number[], w: number[], sigma: (i: number) => number, same: (i: number, j: number) => boolean): Float32Array {
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) {
    const s = sigma(i);
    if (s <= 0.05) {
      out[i] = v[i];
      continue;
    }
    const r = Math.ceil(3 * s);
    let sum = 0, tot = 0;
    for (let j = Math.max(0, i - r); j <= Math.min(v.length - 1, i + r); j++) {
      if (!same(i, j)) continue;
      const g = Math.exp(-((j - i) ** 2) / (2 * s * s)) * w[j];
      sum += g * v[j];
      tot += g;
    }
    out[i] = tot > 1e-9 ? sum / tot : v[i];
  }
  return out;
}

export function parseMotion(x: unknown): Motion {
  if (!isRecord(x) || x.version !== 1 || typeof x.fps !== "number" || typeof x.frames !== "number") throw new Error("motion track: not a version 1 file");
  const n = x.frames;
  const field = (k: string) => {
    const v = x[k];
    if (!isNums(v, n)) throw new Error(`motion track: ${k} needs ${n} numbers`);
    return v;
  };
  const shot = field("shot");
  const sameShot = (i: number, j: number) => shot[i] === shot[j];
  const src: Record<Channel, [number[], number[]]> = {
    mouth: [field("mouth"), field("conf_mouth")],
    eyeL: [field("eye_l"), field("conf_eyes")],
    eyeR: [field("eye_r"), field("conf_eyes")],
    yaw: [field("yaw"), field("conf_pose")],
    pitch: [field("pitch").map((p) => PITCH * Math.tanh(p / PITCH)), field("conf_pose")],
    roll: [field("roll"), field("conf_pose")],
  };
  const channel = (k: Channel) => {
    const [v, c] = src[k];
    // a sure value stays as measured; a doubtful one is averaged over its neighbours, the surer ones counting more
    const w = c.map((ci) => 0.15 + smooth(LOW_CONF, OK_CONF, ci));
    const out = ease(v, w, (i) => EASE_FRAMES * (1 - smooth(LOW_CONF, OK_CONF, c[i])), sameShot);
    return k === "yaw" || k === "pitch" || k === "roll" ? ease(Array.from(out), v.map(() => 1), () => CUT_EASE, () => true) : out;
  };
  const track = { mouth: channel("mouth"), eyeL: channel("eyeL"), eyeR: channel("eyeR"), yaw: channel("yaw"), pitch: channel("pitch"), roll: channel("roll") };
  const mean = (v: number[], r: number) =>
    Float32Array.from(v, (_, i) => {
      let sum = 0, k = 0;
      for (let j = Math.max(0, i - r); j <= Math.min(n - 1, i + r); j++) {
        if (!sameShot(i, j)) continue;
        sum += v[j];
        k++;
      }
      return sum / k;
    });
  const place = { x: mean(field("x"), 2), y: mean(field("y"), 2), size: mean(field("size"), 3) };
  return { fps: x.fps, frames: n, track, place };
}

/** the performance at song time t (s), linear between frames, into out (with on = 1) */
export function faceAt(m: Motion, t: number, out: Face): Face {
  const u = Math.min(Math.max(t * m.fps, 0), m.frames - 1), i = Math.floor(u), j = Math.min(i + 1, m.frames - 1), w = u - i;
  for (const k of CHANNELS) out[k] = m.track[k][i] + (m.track[k][j] - m.track[k][i]) * w;
  out.on = 1;
  return out;
}

/** a mixed into b by e, into out */
export function mixFace(a: Face, b: Face, e: number, out: Face): Face {
  out.on = a.on + (b.on - a.on) * e;
  for (const k of CHANNELS) out[k] = a[k] + (b[k] - a[k]) * e;
  return out;
}

/**
 * the head turns fully above HEAD_Y and not at all below NECK_Y (units; the chin is at −4.7). The
 * shell's neck is as wide as the head, so a shorter band folds it at the strongest roll (+23° at
 * 19.8 s); over this one the bend never folds (tools/cattrace/perform_check.ts).
 */
export const HEAD_Y = -3, NECK_Y = -7.5;

/**
 * The head's turn as a bend of space: a point at height y turns about the origin (mid-head), about
 * the pose's own axis, by the pose's angle times smooth(NECK_Y, HEAD_Y, y). Lines and the throat go
 * through the same bend, so whatever was inside the cat stays inside.
 */
export class Bend {
  /** the head's full rotation (w = 1), for directions */
  readonly q = new THREE.Quaternion();
  private axis = new THREE.Vector3(0, 1, 0);
  private angle = 0;
  private e = new THREE.Euler(0, 0, 0, "YXZ");
  scratch = new Float32Array(3 * 256);

  get idle(): boolean {
    return this.angle === 0;
  }

  set(f: Face): void {
    const r = THREE.MathUtils.degToRad, q = this.q;
    this.e.set(r(f.pitch) * f.on, r(f.yaw) * f.on, r(f.roll) * f.on, "YXZ");
    q.setFromEuler(this.e);
    if (q.w < 0) q.set(-q.x, -q.y, -q.z, -q.w);
    const s = Math.sqrt(Math.max(0, 1 - q.w * q.w));
    this.angle = s < 1e-7 ? 0 : 2 * Math.acos(Math.min(1, q.w));
    if (this.angle) this.axis.set(q.x / s, q.y / s, q.z / s);
  }

  /** how much of the turn a point at height y takes */
  static weight(y: number): number {
    return smooth(NECK_Y, HEAD_Y, y);
  }

  /** n points of src (xyz from 3·from) into dst (from 3·to) */
  apply(src: ArrayLike<number>, from: number, dst: Float32Array, to: number, n: number): void {
    const k = this.axis;
    for (let i = 0; i < n; i++) {
      const a = 3 * (from + i), b = 3 * (to + i);
      const x = src[a], y = src[a + 1], z = src[a + 2];
      const phi = this.angle * Bend.weight(y);
      if (phi === 0) {
        dst[b] = x;
        dst[b + 1] = y;
        dst[b + 2] = z;
        continue;
      }
      const c = Math.cos(phi), s = Math.sin(phi), d = (k.x * x + k.y * y + k.z * z) * (1 - c);
      dst[b] = x * c + (k.y * z - k.z * y) * s + k.x * d;
      dst[b + 1] = y * c + (k.z * x - k.x * z) * s + k.y * d;
      dst[b + 2] = z * c + (k.x * y - k.y * x) * s + k.z * d;
    }
  }

  /** a polyline bent into the scratch buffer (valid until the next call) */
  line(src: ArrayLike<number>, n = src.length / 3): Float32Array {
    if (this.scratch.length < 3 * n) this.scratch = new Float32Array(3 * n * 2);
    this.apply(src, 0, this.scratch, 0, n);
    return this.scratch;
  }

  /** one point, in place */
  point(p: THREE.Vector3): THREE.Vector3 {
    const w = Bend.weight(p.y);
    return this.angle === 0 || w === 0 ? p : p.applyAxisAngle(this.axis, this.angle * w);
  }

  /** a direction at height y, in place */
  dir(d: THREE.Vector3, y: number): THREE.Vector3 {
    const w = Bend.weight(y);
    return this.angle === 0 || w === 0 ? d : d.applyAxisAngle(this.axis, this.angle * w);
  }
}

/** a closed loop's xy: is (x, y) inside, and how far from its edge (units) */
export function insideLoop(loop: Float32Array, x: number, y: number): number {
  const n = loop.length / 3;
  let inside = false, d2 = Infinity;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = loop[3 * i], yi = loop[3 * i + 1], xj = loop[3 * j], yj = loop[3 * j + 1];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    const ex = xj - xi, ey = yj - yi, l2 = ex * ex + ey * ey;
    const t = l2 > 0 ? Math.min(1, Math.max(0, ((x - xi) * ex + (y - yi) * ey) / l2)) : 0;
    d2 = Math.min(d2, (xi + t * ex - x) ** 2 + (yi + t * ey - y) ** 2);
  }
  return inside ? Math.sqrt(d2) : -Math.sqrt(d2);
}

interface Stops {
  at: number[];
  loops: Float32Array[];
}

/** piecewise linear through the loops at their `at` values (extrapolated past the last), into out */
function blend(s: Stops, v: number, out: Float32Array): Float32Array {
  let i = 0;
  while (i < s.at.length - 2 && v > s.at[i + 1]) i++;
  const w = (v - s.at[i]) / (s.at[i + 1] - s.at[i]), a = s.loops[i], b = s.loops[i + 1];
  for (let k = 0; k < out.length; k++) out[k] = a[k] + (b[k] - a[k]) * w;
  return out;
}

/** how far past the widest traced mouth (at 0.91) the mouth may be drawn */
const MOUTH_MAX = 1.05;

export interface FaceShapes {
  /** the mouth's outline (the dark lips' edge) and inside (the black) at an opening */
  mouth(v: number): { outline: Float32Array; inside: Float32Array };
  /** the teeth at an opening: each moves with its anchor on the outline (call after mouth()) */
  teeth(): Float32Array[];
  /** an eye's lid loop at an opening, 0 left (x < 0), 1 right */
  lid(eye: 0 | 1, v: number): Float32Array;
}

export function parseShapes(x: unknown): FaceShapes {
  if (!isRecord(x) || x.version !== 1 || !Array.isArray(x.groups) || !isRecord(x.meta)) throw new Error("motion shapes: not a version 1 file");
  const meta = x.meta;
  const groups = new Map<string, Float32Array[]>();
  for (const g of x.groups) {
    if (!isRecord(g) || typeof g.name !== "string" || !Array.isArray(g.lines) || !g.lines.every((l) => isNums(l))) throw new Error("motion shapes: malformed group");
    groups.set(g.name, g.lines.map((l) => new Float32Array(l)));
  }
  const get = (name: string, i = 0) => {
    const l = groups.get(name)?.[i];
    if (!l) throw new Error(`motion shapes: no ${name}`);
    return l;
  };
  const at = (name: string, d: number) => {
    const m = meta[name];
    return isRecord(m) && typeof m.at === "number" ? m.at : d;
  };
  const mouthStops = (i: number): Stops => ({ at: [0, at("mouth.half", 0.49), at("mouth.open", 0.91)], loops: [get("mouth.rest", i), get("mouth.half", i), get("mouth.open", i)] });
  const outline = mouthStops(0), inside = mouthStops(1);
  const teethMeta = meta["mouth.open.teeth"];
  const anchors = isRecord(teethMeta) && isNums(teethMeta.anchors) ? teethMeta.anchors : [];
  const teeth = groups.get("mouth.open.teeth") ?? [];
  const open = get("mouth.open");
  const eyes = ["left", "right"].map((side): Stops => ({
    at: [0, at(`eye.${side}.squint`, 0.2), 1],
    loops: [get(`eye.${side}.shut`), get(`eye.${side}.squint`), get(`eye.${side}.rest`)],
  }));
  const o = new Float32Array(open.length), ins = new Float32Array(open.length);
  const lids = eyes.map((e) => new Float32Array(e.loops[0].length));
  const toothBufs = teeth.map((t) => new Float32Array(t.length));
  return {
    mouth(v) {
      const m = Math.min(MOUTH_MAX, Math.max(0, v));
      return { outline: blend(outline, m, o), inside: blend(inside, m, ins) };
    },
    teeth() {
      return teeth.map((t, i) => {
        const a = 3 * (anchors[i] ?? 0), out = toothBufs[i];
        for (let k = 0; k < t.length; k++) out[k] = t[k] + o[a + (k % 3)] - open[a + (k % 3)];
        return out;
      });
    },
    lid(eye, v) {
      return blend(eyes[eye], Math.min(1, Math.max(0, v)), lids[eye]);
    },
  };
}
