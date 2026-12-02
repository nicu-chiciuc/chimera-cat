/**
 * The traced cat's lines (`src/cat/cat-lines.json`): groups of polylines, each a flat xyz array.
 * Units: the head is 10 wide. x to the viewer's right, y up, z towards the viewer (the front view
 * looks along −z); the origin is the middle of the head.
 */
export interface CatGroup {
  name: string;
  lines: Float32Array[];
}

export interface CatLines {
  groups: CatGroup[];
}

declare global {
  interface Window {
    /** set once the cat is drawn (with `still=1`, for screenshots) */
    __catReady?: boolean;
    /** for headless checks: the song time the throat was last drawn at (null: not singing), its clock and the sound */
    __catSing?: { t: number | null; clock: string; audio: HTMLAudioElement | null; video: HTMLVideoElement | null };
    /** for headless renders: draws the cat at this song time (s) now, performing, with the sway taken from the time (or none); on the video page the video shows that frame */
    __catAt?: (t: number, sway?: boolean) => void;
  }
}

const isRecord = (x: unknown): x is Record<string, unknown> => typeof x === "object" && x !== null;
const isPolyline = (x: unknown): x is number[] =>
  Array.isArray(x) && x.length >= 6 && x.length % 3 === 0 && x.every((v) => typeof v === "number" && Number.isFinite(v));

/** the file's JSON, checked; polylines that aren't whole xyz points are skipped */
export function parseCatLines(x: unknown): CatLines {
  if (!isRecord(x) || x.version !== 1 || !Array.isArray(x.groups)) throw new Error('cat lines: expected { "version": 1, "groups": [...] }');
  return {
    groups: x.groups.map((g, i) => {
      if (!isRecord(g) || typeof g.name !== "string" || !Array.isArray(g.lines)) throw new Error(`cat lines: group ${i} needs a name and lines`);
      return { name: g.name, lines: g.lines.filter(isPolyline).map((l) => new Float32Array(l)) };
    }),
  };
}

/** a wireframe polyline; `tone` (0..1) and `rgb` (sRGB 0..1, at full brightness) per point when it carries the still */
export interface WireLine {
  pts: Float32Array;
  tone: Float32Array | null;
  rgb: Float32Array | null;
}

export interface WireEye {
  /** the eyeball's centre, radius and where it looks (unit vector) */
  c: [number, number, number];
  r: number;
  d: [number, number, number];
  /** the pupil's radius on the ball (the kitten's dark iris fills the lids' opening) */
  pupil: number;
}

/** The cat drawn as the 3D head is drawn (`src/cat/cat-wire.json`, written by tools/cattrace/wire.py). */
export interface CatWire {
  groups: { name: string; lines: WireLine[] }[];
  eyes: WireEye[];
}

const isNums = (x: unknown, n?: number): x is number[] =>
  Array.isArray(x) && (n === undefined || x.length === n) && x.every((v) => typeof v === "number" && Number.isFinite(v));

export function parseCatWire(x: unknown): CatWire {
  if (!isRecord(x) || x.version !== 1 || !Array.isArray(x.groups) || !Array.isArray(x.eyes)) throw new Error("cat wire: not a version 1 file");
  const groups = x.groups.map((g, i) => {
    if (!isRecord(g) || typeof g.name !== "string" || !Array.isArray(g.lines)) throw new Error(`cat wire: group ${i} needs a name and lines`);
    const lines = g.lines.map((l, j): WireLine => {
      if (!isRecord(l) || !isPolyline(l.p)) throw new Error(`cat wire: ${g.name} line ${j} is not a polyline`);
      const n = l.p.length / 3;
      const t = isNums(l.t, n) ? l.t : null, c = typeof l.c === "string" && l.c.length === 6 * n ? l.c : null;
      if (!t || !c) return { pts: new Float32Array(l.p), tone: null, rgb: null };
      const rgb = new Float32Array(3 * n);
      for (let k = 0; k < 3 * n; k++) rgb[k] = parseInt(c.slice(2 * k, 2 * k + 2), 16) / 255;
      return { pts: new Float32Array(l.p), tone: new Float32Array(t.map((v) => v / 255)), rgb };
    });
    return { name: g.name, lines };
  });
  const eyes = x.eyes.map((e, i): WireEye => {
    if (!isRecord(e) || !isNums(e.c, 3) || !isNums(e.d, 3) || typeof e.r !== "number" || typeof e.pupil !== "number") throw new Error(`cat wire: eye ${i} is malformed`);
    return { c: [e.c[0], e.c[1], e.c[2]], r: e.r, d: [e.d[0], e.d[1], e.d[2]], pupil: e.pupil };
  });
  return { groups, eyes };
}

/**
 * The shell's slices (`src/cat/cat-rings.bin`, written by tools/cattrace/export.py): closed
 * horizontal slices of the cat's surface 0.15 units apart. The page no longer draws them;
 * tools/cattrace/throat.ts fits the throat inside them.
 */
export interface CatRings {
  /** per ring: first point and point count; a ring's last point joins its first */
  rings: { start: number; count: number }[];
  /** the first `shell` rings slice the body, one per height from the top down; the rest are the ear flaps */
  shell: number;
  /** xyz per point, same units as the lines */
  pos: Float32Array;
  /** brightness per point, 0..1 */
  tone: Float32Array;
  /** colour at full brightness per point, sRGB 0..1 */
  rgb: Float32Array;
}

/**
 * reads the rings file: "CATR", u16 version 1, u16 rings R, u32 points N, f32 step, u16 shell rings,
 * u16 0; i16 y[R], u16 count[R]; i16 x[N], i16 z[N], u8 tone[N], u8 rgb[3N] (tools/cattrace/export.py)
 */
export function parseCatRings(buf: ArrayBuffer): CatRings {
  const d = new DataView(buf);
  const magic = String.fromCharCode(d.getUint8(0), d.getUint8(1), d.getUint8(2), d.getUint8(3));
  if (magic !== "CATR" || d.getUint16(4, true) !== 1) throw new Error("cat rings: not a version 1 CATR file");
  const R = d.getUint16(6, true), N = d.getUint32(8, true), step = d.getFloat32(12, true), shell = d.getUint16(16, true);
  const need = 20 + 4 * R + 8 * N;
  if (buf.byteLength !== need || shell > R) throw new Error(`cat rings: ${buf.byteLength} bytes, expected ${need}`);
  let o = 20;
  const ys: number[] = [];
  for (let r = 0; r < R; r++, o += 2) ys.push(d.getInt16(o, true) * step);
  const rings: CatRings["rings"] = [];
  let start = 0;
  for (let r = 0; r < R; r++, o += 2) {
    const count = d.getUint16(o, true);
    rings.push({ start, count });
    start += count;
  }
  if (start !== N) throw new Error("cat rings: ring counts don't add up");
  const pos = new Float32Array(3 * N), tone = new Float32Array(N), rgb = new Float32Array(3 * N);
  const xo = o, zo = o + 2 * N, to = o + 4 * N, co = o + 5 * N;
  rings.forEach(({ start, count }, r) => {
    for (let i = start; i < start + count; i++) {
      pos[3 * i] = d.getInt16(xo + 2 * i, true) * step;
      pos[3 * i + 1] = ys[r];
      pos[3 * i + 2] = d.getInt16(zo + 2 * i, true) * step;
    }
  });
  for (let i = 0; i < N; i++) tone[i] = d.getUint8(to + i) / 255;
  for (let i = 0; i < 3 * N; i++) rgb[i] = d.getUint8(co + i) / 255;
  return { rings, shell, pos, tone, rgb };
}

/** the colour the cat is drawn in (`color=` in the address, address.ts) */
export type Look = "brown" | "blue";

/** the tools' view options, from the URL: yaw and pitch in degrees (0/0 is the front); the controls' options are in address.ts */
export interface ViewOpts {
  yaw: number;
  pitch: number;
  ortho: boolean;
  zoom: number;
  /** look at this x, y (units) instead of the middle of the model */
  at: [number, number] | null;
  /** ortho only: screen px per unit, overriding zoom (to lay a shot over a video still) */
  ppu: number;
  only: Set<string> | null;
  hide: Set<string>;
  /** no idle motion; draw only when something changes */
  still: boolean;
  /** hold the throat and the cat's performance at this time of the song (s), silent */
  song: number | null;
  /** show the controls (bar=0 hides them, for renders) */
  bar: boolean;
  /** every line and its glow this many times as wide (for clips shown small) */
  thick: number;
}

export function viewOpts(search: string): ViewOpts {
  const q = new URLSearchParams(search);
  const num = (k: string, d: number) => {
    const v = Number(q.get(k) ?? "");
    return q.has(k) && Number.isFinite(v) ? v : d;
  };
  const names = (k: string) => new Set((q.get(k) ?? "").split(",").map((s) => s.trim()).filter(Boolean));
  const flag = (k: string) => q.has(k) && q.get(k) !== "0";
  const at = (q.get("at") ?? "").split(",").filter(Boolean).map(Number);
  return {
    // by default a little turned and from a little above, so the cat reads as round at once
    yaw: num("yaw", 18),
    pitch: num("pitch", 6),
    ortho: flag("ortho"),
    zoom: Math.max(0.05, num("zoom", 1)),
    at: at.length === 2 && at.every(Number.isFinite) ? [at[0], at[1]] : null,
    ppu: Math.max(0, num("ppu", 0)),
    only: names("only").size ? names("only") : null,
    hide: names("hide"),
    still: flag("still"),
    song: q.get("song") ? Math.max(0, num("song", 0)) : null,
    bar: q.get("bar") !== "0",
    thick: Math.min(8, Math.max(0.25, num("thick", 1))),
  };
}
