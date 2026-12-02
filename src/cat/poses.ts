/**
 * The throat singing, as blendable poses (`throat-poses.generated.json`, from
 * tools/cattrace/poses.py): per part of the throat a mean pose plus K offset poses with a weight
 * per frame of the song, and the few points the blend misses by more than 3 px stored exactly.
 * Every line keeps its point count in every frame, so a pose is one flat xyz array (`layout`).
 */
export type Fade = "cut" | "art" | "ring";

export interface PoseLine {
  part: string;
  color: string;
  width: number;
  alpha: number;
  hot: boolean;
  fade: Fade | null;
  /** first point and point count in a pose */
  start: number;
  n: number;
  /** the rest file's line (throat.generated.json), or null for a trachea ring the rest pose doesn't draw */
  rest: number | null;
  /** a trachea ring: it fades in as it rises past the trachea's end */
  trachea: boolean;
}

interface Group {
  /** the points it moves */
  idx: Uint16Array;
  k: number;
  mean: Float32Array;
  /** k offset poses, 3 × idx.length each */
  basis: Float32Array;
  /** k per frame */
  weights: Float32Array;
}

export interface ThroatPoses {
  fps: number;
  frames: number;
  /** points in a pose */
  points: number;
  lines: PoseLine[];
  step: [number, number, number];
  /** the trachea's end (y) */
  end: number;
  groups: Group[];
  /** per frame, its exact points: fixAt[f] to fixAt[f + 1] in fixPoint and fixValue (xyz) */
  fixAt: Uint32Array;
  fixPoint: Uint16Array;
  fixValue: Float32Array;
}

const isRecord = (x: unknown): x is Record<string, unknown> => typeof x === "object" && x !== null;
const isNums = (x: unknown, n?: number): x is number[] =>
  Array.isArray(x) && (n === undefined || x.length === n) && x.every((v) => typeof v === "number" && Number.isFinite(v));
const isFade = (x: unknown): x is Fade => x === "cut" || x === "art" || x === "ring";

/** little-endian base64 arrays */
function bytes(s: unknown, what: string): DataView {
  if (typeof s !== "string") throw new Error(`throat poses: ${what} is missing`);
  const b = atob(s), u = new Uint8Array(b.length);
  for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
  return new DataView(u.buffer);
}
const i16 = (s: unknown, what: string, scale: (i: number) => number): Float32Array => {
  const d = bytes(s, what);
  return Float32Array.from({ length: d.byteLength / 2 }, (_, i) => d.getInt16(2 * i, true) * scale(i));
};
const u16 = (s: unknown, what: string) => {
  const d = bytes(s, what);
  return Uint16Array.from({ length: d.byteLength / 2 }, (_, i) => d.getUint16(2 * i, true));
};

export function parsePoses(x: unknown): ThroatPoses {
  if (!isRecord(x) || x.version !== 1 || typeof x.fps !== "number" || typeof x.frames !== "number" || typeof x.q !== "number") throw new Error("throat poses: not a version 1 file");
  if (!Array.isArray(x.lines) || !Array.isArray(x.groups) || !isRecord(x.trachea) || !isNums(x.trachea.step, 3) || typeof x.trachea.end !== "number" || !isRecord(x.fix)) throw new Error("throat poses: malformed");
  const F = x.frames, q = x.q;
  let points = 0;
  const lines = x.lines.map((l, i): PoseLine => {
    if (!isRecord(l) || typeof l.part !== "string" || typeof l.color !== "string" || typeof l.width !== "number" || typeof l.alpha !== "number" || typeof l.n !== "number") throw new Error(`throat poses: line ${i} is malformed`);
    const line = { part: l.part, color: l.color, width: l.width, alpha: l.alpha, hot: l.hot === true, fade: isFade(l.fade) ? l.fade : null, start: points, n: l.n, rest: typeof l.rest === "number" ? l.rest : null, trachea: l.trachea === true };
    points += l.n;
    return line;
  });
  const groups = x.groups.map((g, i): Group => {
    if (!isRecord(g) || typeof g.k !== "number" || !isNums(g.basisScale, g.k) || !isNums(g.weightScale, g.k)) throw new Error(`throat poses: group ${i} is malformed`);
    const idx = u16(g.points, "points"), n3 = 3 * idx.length, k = g.k, bs = g.basisScale, ws = g.weightScale;
    const group = { idx, k, mean: i16(g.mean, "mean", () => q), basis: i16(g.basis, "basis", (j) => bs[Math.floor(j / n3)]), weights: i16(g.weights, "weights", (j) => ws[j % k]) };
    if (group.mean.length !== n3 || group.basis.length !== k * n3 || group.weights.length !== F * k) throw new Error(`throat poses: group ${i} has the wrong sizes`);
    return group;
  });
  const fixAt = (() => {
    const d = bytes(x.fix.at, "fix.at");
    return Uint32Array.from({ length: d.byteLength / 4 }, (_, i) => d.getUint32(4 * i, true));
  })();
  const fixPoint = u16(x.fix.point, "fix.point"), fixValue = i16(x.fix.value, "fix.value", () => q);
  if (fixAt.length !== F + 1 || fixValue.length !== 3 * fixPoint.length || fixAt[F] !== fixPoint.length) throw new Error("throat poses: the exact points don't add up");
  const [sx, sy, sz] = x.trachea.step;
  return { fps: x.fps, frames: F, points, lines, step: [sx, sy, sz], end: x.trachea.end, groups, fixAt, fixPoint, fixValue };
}

/** frame f's pose into out */
function framePose(p: ThroatPoses, f: number, out: Float32Array): void {
  for (const g of p.groups) {
    const n3 = 3 * g.idx.length, w = g.weights.subarray(f * g.k, (f + 1) * g.k);
    for (let j = 0; j < g.idx.length; j++) {
      for (let c = 0; c < 3; c++) {
        let v = g.mean[3 * j + c];
        for (let k = 0; k < g.k; k++) v += w[k] * g.basis[k * n3 + 3 * j + c];
        out[3 * g.idx[j] + c] = v;
      }
    }
  }
  for (let i = p.fixAt[f]; i < p.fixAt[f + 1]; i++) {
    const o = 3 * p.fixPoint[i];
    out[o] = p.fixValue[3 * i];
    out[o + 1] = p.fixValue[3 * i + 1];
    out[o + 2] = p.fixValue[3 * i + 2];
  }
}

/** a sampler of the song's poses: the pose at time t (s), between frames linearly, held at the ends */
export function poseSampler(p: ThroatPoses): (t: number, out: Float32Array) => void {
  const a = new Float32Array(3 * p.points), b = new Float32Array(3 * p.points);
  let fa = -1, fb = -1;
  return (t, out) => {
    const u = Math.min(Math.max(t * p.fps, 0), p.frames - 1), i = Math.floor(u), j = Math.min(i + 1, p.frames - 1), w = u - i;
    if (fa !== i) framePose(p, (fa = i), a);
    if (fb !== j) framePose(p, (fb = j), b);
    for (let k = 0; k < out.length; k++) out[k] = a[k] + (b[k] - a[k]) * w;
  };
}
