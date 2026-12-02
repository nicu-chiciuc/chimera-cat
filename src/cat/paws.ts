/**
 * The front legs and paws, drawn by the shell's recipe (wire.ts): rings round each leg and a few
 * lines along it, in the shell's line style, with its fade at the bottom and the colours of the
 * kitten's fur. At rest the kitten sits with its legs down in front of the body, paws on the floor.
 * While it sings they follow the video (`paws-track.generated.json`, tools/cattrace/paw_track.py):
 * whenever the kitten's paws show, they are pressed together, toes up, in front of the chest.
 */
import * as THREE from "three";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import type { Look, WireLine } from "./lines.ts";
import { FADE, shade, shellMaterial, touch } from "./wire.ts";

/** r: 0 at rest, 1 pressed together toes up; x, y: where the pair's toes are then (units) */
export interface PawPose {
  r: number;
  x: number;
  y: number;
}

interface Swatch {
  tone: number;
  rgb: [number, number, number];
}

export interface PawTrack {
  fps: number;
  frames: number;
  /** per frame, after the rules in parsePaws */
  r: Float32Array;
  x: Float32Array;
  y: Float32Array;
  /** the legs' fur, and the raised paws' own colour */
  fur: Swatch;
  pad: Swatch;
}

/** where the toes go when raised from rest with no sighting to follow */
const RAISED_AT: [number, number] = [0, -10.5];
export const REST_PAWS: Readonly<PawPose> = { r: 0, x: RAISED_AT[0], y: RAISED_AT[1] };

/** the raised toes' depth, in front of the chest */
const PAW_Z = 6.2;
/** units from the head's origin to the camera, times the head's size in the frame: the video's lens taken as the page's 24°, framing the whole frame */
const LENS = 5 / Math.tan(THREE.MathUtils.degToRad(12));
/** units: an unseen paw's toes stay this far under the frame's lower edge */
const UNDER = 0.6;
/** the raised paws' brightness, as a fur tone: the palest, so they stand out from the rings behind */
const RAISED_TONE = 1;
/** frames: the ease over the measured tip and over the rules' changes, so nothing pops */
const EASE = 2;

const isRecord = (x: unknown): x is Record<string, unknown> => typeof x === "object" && x !== null;
const isNums = (x: unknown, n?: number): x is number[] =>
  Array.isArray(x) && (n === undefined || x.length === n) && x.every((v) => typeof v === "number" && Number.isFinite(v));
const isSeen = (x: unknown, n: number): x is (number | null)[] =>
  Array.isArray(x) && x.length === n && x.every((v) => v === null || (typeof v === "number" && Number.isFinite(v)));
const swatch = (x: unknown): Swatch => {
  if (!isRecord(x) || typeof x.tone !== "number" || !isNums(x.rgb, 3)) throw new Error("paws track: a colour is malformed");
  return { tone: x.tone, rgb: [x.rgb[0], x.rgb[1], x.rgb[2]] };
};
const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

function gauss(v: Float32Array, s: number): Float32Array {
  const out = new Float32Array(v.length), r = Math.ceil(3 * s);
  for (let i = 0; i < v.length; i++) {
    let sum = 0, tot = 0;
    for (let j = Math.max(0, i - r); j <= Math.min(v.length - 1, i + r); j++) {
      const g = Math.exp(-((j - i) ** 2) / (2 * s * s));
      sum += g * v[j];
      tot += g;
    }
    out[i] = sum / tot;
  }
  return out;
}

/**
 * The track as the page performs it. A sighting puts the pair's toes there, brought from the head's
 * scale to the paws' depth. Unseen in a shot where they show, they go between the shot's sightings
 * on either side (or stay at the one there is), kept under the frame's lower edge; in a shot where
 * they never show the kitten sits at rest. Everything is then eased over EASE frames.
 */
export function parsePaws(x: unknown, motion: unknown): PawTrack {
  if (!isRecord(x) || x.version !== 1 || typeof x.fps !== "number" || typeof x.frames !== "number") throw new Error("paws track: not a version 1 file");
  const n = x.frames;
  const vis = x.vis, px = x.x, py = x.y, bottom = x.bottom;
  if (!isNums(vis, n) || !isSeen(px, n) || !isSeen(py, n) || !isNums(bottom, n)) throw new Error(`paws track: vis, x, y and bottom need ${n} values`);
  if (!isRecord(motion)) throw new Error("paws track: no motion track");
  const mx = motion.x, my = motion.y, size = motion.size, shot = motion.shot;
  if (!isNums(mx, n) || !isNums(my, n) || !isNums(size, n) || !isNums(shot, n)) throw new Error("paws track: the motion track doesn't match it");
  const toDepth = (i: number, a: number, b: number): [number, number] => {
    const d = LENS / size[i], k = (d - PAW_Z) / d;
    const cx = ((0.5 - mx[i]) / size[i]) * 10, cy = (-(0.5 - my[i]) / size[i]) * 10;
    return [cx + (a - cx) * k, cy + (b - cy) * k];
  };
  const seen = vis.map((v, i) => {
    const a = px[i], b = py[i];
    return v > 0 && a !== null && b !== null ? toDepth(i, a, b) : null;
  });
  const r = new Float32Array(n), tx = new Float32Array(n), ty = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = seen[i];
    if (s) {
      r[i] = 1;
      [tx[i], ty[i]] = s;
      continue;
    }
    let a = i - 1, b = i + 1;
    while (a >= 0 && shot[a] === shot[i] && !seen[a]) a--;
    while (b < n && shot[b] === shot[i] && !seen[b]) b++;
    const pa = a >= 0 && shot[a] === shot[i] ? seen[a] : null, pb = b < n && shot[b] === shot[i] ? seen[b] : null;
    const p0 = pa ?? pb, p1 = pb ?? pa;
    if (!p0 || !p1) {
      [tx[i], ty[i]] = RAISED_AT;
      continue;
    }
    const w = pa && pb ? (i - a) / (b - a) : 0;
    r[i] = 1;
    tx[i] = p0[0] + (p1[0] - p0[0]) * w;
    ty[i] = Math.min(p0[1] + (p1[1] - p0[1]) * w, toDepth(i, 0, bottom[i])[1] - UNDER);
  }
  return { fps: x.fps, frames: n, r: gauss(r, EASE), x: gauss(tx, EASE), y: gauss(ty, EASE), fur: swatch(x.fur), pad: swatch(x.pad) };
}

/** the paws at song time t (s), linear between frames, into out */
export function pawsAt(p: PawTrack, t: number, out: PawPose): PawPose {
  const u = Math.min(Math.max(t * p.fps, 0), p.frames - 1), i = Math.floor(u), j = Math.min(i + 1, p.frames - 1), w = u - i;
  out.r = p.r[i] + (p.r[j] - p.r[i]) * w;
  out.x = p.x[i] + (p.x[j] - p.x[i]) * w;
  out.y = p.y[i] + (p.y[j] - p.y[i]) * w;
  return out;
}

/** a mixed into b by e, into out */
export function mixPaws(a: PawPose, b: PawPose, e: number, out: PawPose): PawPose {
  out.r = a.r + (b.r - a.r) * e;
  out.x = a.x + (b.x - a.x) * e;
  out.y = a.y + (b.y - a.y) * e;
  return out;
}

/*
 * The leg, for the viewer's right (x > 0); the left mirrors it. Units, the head 10 wide. The upper
 * arm runs from the shoulder, inside the chest, to the elbow; the forearm swings about the elbow,
 * forwards, from hanging down to the floor (rest) to standing up under the pressed paws (raised),
 * as the kitten's do.
 */
const SHOULDER = new THREE.Vector3(2.5, -9, 2.6);
const FORE = 3, PAW = 1.8;
const REST_ELBOW = new THREE.Vector3(2.3, -12, 3.9);
/** the forearm's way (elbow to wrist), the paw's (wrist to toes) and its top, at rest and raised */
const REST_ARM = new THREE.Vector3(0, -1, 0.22).normalize(), UP_ARM = new THREE.Vector3(0, 1, 0.12).normalize();
const REST_DIR = new THREE.Vector3(0, -0.25, 1).normalize(), REST_TOP = new THREE.Vector3(0, 1, 0.25).normalize();
const UP_DIR = new THREE.Vector3(0, 1, 0.08).normalize(), UP_TOP = new THREE.Vector3(0.85, 0, 0.5).normalize();
/** half-widths: at the shoulder, elbow and wrist; the paw across and through; the toes' rounding */
const R_TOP = 1.25, R_ELBOW = 0.95, R_WRIST = 0.7, PAW_W = 0.8, PAW_T = 0.36, CAP = 0.75;
/** the pressed paws' middles are this far either side of the pair's, and the raised elbows a little further */
const GAP = PAW_T, ELBOW_GAP = GAP + 0.45;
/** the toes' grooves run back this far from the tip */
const TOE = 0.85;
/** the legs cover the shell behind them by this much, and only what is no more than BEHIND in front of their middle */
const COVER = 0.7, BEHIND = 1;
/** the lines go into the chest over this stretch from the shoulder */
const INTO = [0.6, 2.8];
/** the curve's arc-length table: the shoulder, elbow, wrist and toes are at 0, 1/3, 2/3 and 1 of it */
const ARC = 300;
/** rings: the shell's spacing, counted back from the toes (those past the shoulder are not drawn) */
const RING_STEP = 0.93, RING_TIP = 0.4;
const DENSE = 96, ALONG = 56, RINGS = 10, RING_PTS = 20, GROOVE_PTS = 10;
const GROOVES = [-0.5, 0, 0.5].map((q) => Math.asin(q));
/** the lines along the leg: front, sides, back; the front one stops where the toes' grooves start */
const ALONG_AT = [0, Math.PI / 2, Math.PI, (3 * Math.PI) / 2];
const SEGMENTS = 2 * (RINGS * RING_PTS + ALONG_AT.length * (ALONG - 1) + GROOVES.length * (GROOVE_PTS - 1));

class Leg {
  private curve: THREE.CatmullRomCurve3;
  private c = new Float32Array(3 * DENSE);
  private u = new Float32Array(3 * DENSE);
  private v = new Float32Array(3 * DENSE);
  private t = new Float32Array(3 * DENSE);
  private s = new Float32Array(DENSE);
  /** per sample, the outline's half-width as the front view sees it; the first sample past the elbow; the outline's box (x0, x1, y0, y1) */
  private reach = new Float32Array(DENSE);
  private from = 0;
  private box = new Float32Array(4);
  /** arc lengths: the elbow, the wrist and the whole leg */
  sE = 0;
  sW = 0;
  len = 1;
  private restElbow: THREE.Vector3;
  private upTop: THREE.Vector3;
  private tmp = Array.from({ length: 10 }, () => new THREE.Vector3());

  constructor(readonly side: 1 | -1) {
    const m = (p: THREE.Vector3) => new THREE.Vector3(p.x * side, p.y, p.z);
    const shoulder = m(SHOULDER);
    this.restElbow = m(REST_ELBOW);
    this.upTop = m(UP_TOP);
    this.curve = new THREE.CatmullRomCurve3([shoulder, new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()], false, "centripetal");
    this.curve.arcLengthDivisions = ARC;
  }

  /** the centreline and its frames for a pose */
  place(p: PawPose): void {
    const [wrist, dir, top, elbow, a, b, arm] = this.tmp;
    const r = p.r;
    // raised: the toes on (x, y), the elbow under them; the forearm swings forwards between
    wrist.set(p.x + this.side * GAP, p.y, PAW_Z).addScaledVector(UP_DIR, -PAW);
    elbow.copy(wrist).addScaledVector(UP_ARM, -FORE).setX(p.x + this.side * ELBOW_GAP);
    a.subVectors(wrist, elbow);
    const fore = FORE + (a.length() - FORE) * r;
    a.normalize();
    elbow.lerpVectors(this.restElbow, elbow, r);
    arm.lerpVectors(REST_ARM, a, r).addScaledVector(b.set(0, 0, 1), 4 * r * (1 - r)).normalize();
    wrist.copy(elbow).addScaledVector(arm, fore);
    dir.lerpVectors(REST_DIR, UP_DIR, r).normalize();
    top.lerpVectors(REST_TOP, this.upTop, r).normalize();
    const pts = this.curve.points;
    pts[1].copy(elbow);
    pts[2].copy(wrist);
    pts[3].copy(wrist).addScaledVector(dir, PAW);
    this.curve.updateArcLengths();
    const lengths = this.curve.getLengths();
    this.len = lengths[ARC];
    this.sE = lengths[ARC / 3];
    this.sW = lengths[(2 * ARC) / 3];
    const { c, u, v, t, s } = this;
    const pt = this.tmp[8], tg = this.tmp[9];
    for (let i = 0; i < DENSE; i++) {
      const w = i / (DENSE - 1);
      this.curve.getPointAt(w, pt);
      this.curve.getTangentAt(w, tg);
      pt.toArray(c, 3 * i);
      tg.toArray(t, 3 * i);
      s[i] = w * this.len;
    }
    // frames that don't twist (double reflection), starting with the front of the leg facing forward
    const T = (i: number) => a.fromArray(t, 3 * i);
    T(0);
    b.set(0, 0, 1).addScaledVector(a, -a.z).normalize().toArray(u, 0);
    for (let i = 0; i + 1 < DENSE; i++) {
      const v1x = c[3 * i + 3] - c[3 * i], v1y = c[3 * i + 4] - c[3 * i + 1], v1z = c[3 * i + 5] - c[3 * i + 2];
      const c1 = v1x * v1x + v1y * v1y + v1z * v1z || 1e-9;
      const ru = (2 / c1) * (v1x * u[3 * i] + v1y * u[3 * i + 1] + v1z * u[3 * i + 2]);
      const rt = (2 / c1) * (v1x * t[3 * i] + v1y * t[3 * i + 1] + v1z * t[3 * i + 2]);
      const lx = u[3 * i] - ru * v1x, ly = u[3 * i + 1] - ru * v1y, lz = u[3 * i + 2] - ru * v1z;
      const v2x = t[3 * i + 3] - (t[3 * i] - rt * v1x), v2y = t[3 * i + 4] - (t[3 * i + 1] - rt * v1y), v2z = t[3 * i + 5] - (t[3 * i + 2] - rt * v1z);
      const c2 = v2x * v2x + v2y * v2y + v2z * v2z;
      const k = c2 > 1e-12 ? (2 / c2) * (v2x * lx + v2y * ly + v2z * lz) : 0;
      u[3 * i + 3] = lx - k * v2x;
      u[3 * i + 4] = ly - k * v2y;
      u[3 * i + 5] = lz - k * v2z;
    }
    // then turned, from the elbow to the paw's middle, so the paw's top faces `top`
    const mid = Math.min(DENSE - 2, Math.round(((this.sW + this.len) / 2 / this.len) * (DENSE - 1)));
    T(mid);
    b.copy(top).addScaledVector(a, -top.dot(a));
    const um = pt.fromArray(u, 3 * mid);
    const phi = Math.atan2(tg.crossVectors(um, b).dot(a), um.dot(b));
    for (let i = 0; i < DENSE; i++) {
      T(i);
      const k = phi * smooth(this.sE, s[mid], s[i]), cs = Math.cos(k), sn = Math.sin(k);
      um.fromArray(u, 3 * i);
      tg.crossVectors(a, um);
      um.multiplyScalar(cs).addScaledVector(tg, sn).normalize();
      um.toArray(u, 3 * i);
      tg.crossVectors(a, um).toArray(v, 3 * i);
    }
    // the outline seen from the front: each section's half-width across the leg's way on the screen
    const box = this.box;
    box.set([Infinity, -Infinity, Infinity, -Infinity]);
    this.from = DENSE;
    for (let i = 0; i < DENSE; i++) {
      const [wt, wa] = this.widths(s[i]);
      const tx = t[3 * i], ty = t[3 * i + 1], txy = Math.hypot(tx, ty);
      const across = (px: number, py: number) => Math.hypot(wt * (u[3 * i] * px + u[3 * i + 1] * py), wa * (v[3 * i] * px + v[3 * i + 1] * py));
      const rr = txy > 0.5 ? across(-ty / txy, tx / txy) : Math.max(across(1, 0), across(0, 1));
      this.reach[i] = rr;
      if (s[i] < this.sE - 0.3) continue;
      this.from = Math.min(this.from, i);
      box[0] = Math.min(box[0], c[3 * i] - 1.2 * rr);
      box[1] = Math.max(box[1], c[3 * i] + 1.2 * rr);
      box[2] = Math.min(box[2], c[3 * i + 1] - 1.2 * rr);
      box[3] = Math.max(box[3], c[3 * i + 1] + 1.2 * rr);
    }
  }

  /**
   * how much the leg, from the elbow on, covers a point behind it as the front view sees it: 1
   * inside its outline, 0 outside (the upper arm is inside the chest)
   */
  cover(x: number, y: number, z: number): number {
    const b = this.box;
    if (x < b[0] || x > b[1] || y < b[2] || y > b[3]) return 0;
    let k = 0;
    for (let i = this.from; i < DENSE; i += 2) {
      const cz = this.c[3 * i + 2];
      if (cz + BEHIND < z) continue;
      const d = Math.hypot(x - this.c[3 * i], y - this.c[3 * i + 1]), rr = this.reach[i];
      k = Math.max(k, 1 - smooth(rr * 0.85, rr * 1.2, d));
    }
    return k;
  }

  /** half-widths through the top and across, at arc length x */
  private widths(x: number): [number, number] {
    const { sE, sW, len } = this;
    let top: number, across: number;
    if (x < sE) top = across = R_TOP + (R_ELBOW - R_TOP) * (x / sE);
    else if (x < sW) top = across = R_ELBOW + (R_WRIST - R_ELBOW) * ((x - sE) / (sW - sE));
    else {
      const q = smooth(0, 0.45, (x - sW) / (len - sW));
      top = R_WRIST + (PAW_T - R_WRIST) * q;
      across = R_WRIST + (PAW_W - R_WRIST) * q;
    }
    const cap = x > len - CAP ? Math.sqrt(Math.max(0, 1 - ((x - len + CAP) / CAP) ** 2)) : 1;
    return [top * cap, across * cap];
  }

  /** the surface point at arc length x, angle th round from the top, into out at o */
  at(x: number, th: number, out: Float32Array, o: number): void {
    const f = Math.min(DENSE - 1.0001, Math.max(0, (x / this.len) * (DENSE - 1))), i = Math.floor(f), w = f - i;
    const [wt, wa] = this.widths(x);
    const ct = Math.cos(th) * wt, sa = Math.sin(th) * wa;
    for (let k = 0; k < 3; k++) {
      const a = 3 * i + k, b = a + 3;
      const c = this.c[a] + (this.c[b] - this.c[a]) * w;
      const u = this.u[a] + (this.u[b] - this.u[a]) * w;
      const v = this.v[a] + (this.v[b] - this.v[a]) * w;
      out[o + k] = c + u * ct + v * sa;
    }
  }
}

export interface PawView {
  group: THREE.Group;
  setLook(look: Look): void;
  /** the legs in a pose */
  draw(p: PawPose): void;
  /** counts the poses drawn, so a reader knows when `dim` changed */
  readonly drawn: number;
  /** how bright a shell point at its rest place stays behind the legs as last drawn: 1 clear, down to 1 − COVER */
  dim(x: number, y: number, z: number): number;
  setResolution(w: number, h: number): void;
  dispose(): void;
}

/** both legs, fading out going down to `bottom` as the shell does */
export function pawView(track: PawTrack, look: Look, bottom: number): PawView {
  const legs = [new Leg(-1), new Leg(1)];
  const pos = new Float32Array(6 * SEGMENTS), col = new Float32Array(6 * SEGMENTS);
  const geo = new LineSegmentsGeometry();
  geo.setPositions(pos);
  geo.setColors(col);
  const mat = shellMaterial();
  const mesh = new LineSegments2(geo, mat);
  mesh.frustumCulled = false;
  const group = new THREE.Group();
  group.add(mesh);
  let lk = look;
  const last: PawPose = { r: NaN, x: NaN, y: NaN };
  const one: WireLine = { pts: new Float32Array(3), tone: new Float32Array(1), rgb: new Float32Array(3) };
  const line = new Float32Array(3 * Math.max(ALONG, RING_PTS + 1));
  const arc = new Float32Array(Math.max(ALONG, RING_PTS + 1));
  const { fur, pad } = track;

  const draw = (p: PawPose) => {
    let o = 0;
    for (const leg of legs) {
      leg.place(p);
      /** the polyline in `line` (n points at arc lengths `arc`) as segments, coloured */
      const emit = (n: number) => {
        for (let i = 0; i < n; i++) {
          const x = arc[i], y = line[3 * i + 1];
          // the forearm and paw take the paws' own colour as they rise
          const g = p.r * smooth(leg.sE, leg.sW, x);
          if (one.tone) one.tone[0] = fur.tone + (RAISED_TONE - fur.tone) * g;
          if (one.rgb) for (let k = 0; k < 3; k++) one.rgb[k] = fur.rgb[k] + (pad.rgb[k] - fur.rgb[k]) * g;
          const fade = smooth(INTO[0], INTO[1], x) * smooth(bottom, bottom + FADE, y);
          const tmp = colOne;
          shade(lk, one, 0, fade, tmp, 0);
          if (i > 0) {
            pos.set(line.subarray(3 * i - 3, 3 * i + 3), o);
            col.set(prev, o);
            col.set(tmp, o + 3);
            o += 6;
          }
          prev.set(tmp);
        }
      };
      for (let j = 0; j < RINGS; j++) {
        const x = Math.max(0, leg.len - RING_TIP - j * RING_STEP);
        for (let i = 0; i <= RING_PTS; i++) {
          leg.at(x, (2 * Math.PI * i) / RING_PTS, line, 3 * i);
          arc[i] = x;
        }
        emit(RING_PTS + 1);
      }
      for (const th of ALONG_AT) {
        const end = th === 0 ? leg.len - TOE : leg.len;
        for (let i = 0; i < ALONG; i++) {
          arc[i] = (end * i) / (ALONG - 1);
          leg.at(arc[i], th, line, 3 * i);
        }
        emit(ALONG);
      }
      for (const th of GROOVES) {
        for (let i = 0; i < GROOVE_PTS; i++) {
          arc[i] = leg.len - TOE + ((TOE - 0.08) * i) / (GROOVE_PTS - 1);
          leg.at(arc[i], th, line, 3 * i);
        }
        emit(GROOVE_PTS);
      }
    }
    touch(geo, "instanceStart");
    touch(geo, "instanceColorStart");
    Object.assign(last, p);
    drawn++;
  };
  let drawn = 0;
  const colOne = new Float32Array(3), prev = new Float32Array(3);
  draw(REST_PAWS);
  return {
    group,
    setLook(l) {
      lk = l;
      draw({ ...last });
    },
    draw(p) {
      if (p.r !== last.r || p.x !== last.x || p.y !== last.y) draw(p);
    },
    get drawn() {
      return drawn;
    },
    dim: (x, y, z) => 1 - COVER * Math.max(legs[0].cover(x, y, z), legs[1].cover(x, y, z)),
    setResolution: (w, h) => mat.resolution.set(w, h),
    dispose() {
      geo.dispose();
      mat.dispose();
    },
  };
}
