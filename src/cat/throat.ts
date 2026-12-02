/**
 * CHIMERA's throat inside the cat (`throat.generated.json`, from tools/cattrace/throat.ts): the
 * tongue, airway, soft palate, epiglottis and larynx as the 3D head draws them at rest, fitted
 * into the cat. Drawn with the head's own beams, through the shell, and faded as the head fades
 * them when it turns (src/ui/render/anatomy3d.ts update()). Its lines are laid out as the song's
 * poses are (poses.ts), so the same drawing shows the rest pose or any moment of the song.
 */
import * as THREE from "three";
import { Beams } from "../../vendor/chimera/ui/render/beams3d.ts";
import type { PoseLine, ThroatPoses } from "./poses.ts";
import type { Bend } from "./perform.ts";

export interface Throat {
  /** what the head turns about (its middle), cat units */
  centre: THREE.Vector3;
  /** the head's side (CHIMERA's z) in cat units */
  side: THREE.Vector3;
  lines: PoseLine[];
  /** the rest pose, every line's points one after another (xyz) */
  rest: Float32Array;
  poses: ThroatPoses;
}

const isRecord = (x: unknown): x is Record<string, unknown> => typeof x === "object" && x !== null;
const isNums = (x: unknown, n?: number): x is number[] =>
  Array.isArray(x) && (n === undefined || x.length === n) && x.every((v) => typeof v === "number" && Number.isFinite(v));

/** the rest file, in the poses' layout; the trachea rings it doesn't draw sit a step below the one above */
export function parseThroat(x: unknown, poses: ThroatPoses): Throat {
  if (!isRecord(x) || x.version !== 1 || !Array.isArray(x.lines) || !isRecord(x.fit) || !isNums(x.fit.centre, 3)) throw new Error("throat: not a version 1 file");
  const src = x.lines;
  const rest = new Float32Array(3 * poses.points);
  for (const l of poses.lines) {
    const o = 3 * l.start;
    if (l.rest === null) {
      for (let i = 0; i < 3 * l.n; i++) rest[o + i] = rest[o - 3 * l.n + i] + poses.step[i % 3];
      continue;
    }
    const r = src[l.rest];
    if (!isRecord(r) || !isNums(r.p, 3 * l.n) || r.color !== l.color) throw new Error(`throat: line ${l.rest} doesn't match the poses`);
    rest.set(r.p, o);
  }
  return { centre: new THREE.Vector3(...x.fit.centre), side: new THREE.Vector3(-1, 0, 0), lines: poses.lines, rest, poses };
}

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export interface ThroatView {
  group: THREE.Group;
  /** the pose it draws (laid out as `Throat.rest`); starts at rest */
  pose: Float32Array;
  /**
   * draws it for an eye at this point (the model's own frame), this bright, turned with the head by
   * `bend` when given; returns how much it is seen from the side (0 front or back, 1 side)
   */
  draw(eye: THREE.Vector3, gain: number, bend?: Bend | null): number;
  setResolution(w: number, h: number): void;
  dispose(): void;
}

export function throatView(t: Throat): ThroatView {
  const beams = new Beams();
  const v = new THREE.Vector3(), mid = new THREE.Vector3(), normal = new THREE.Vector3();
  const pose = t.rest.slice(), bent = t.rest.slice();
  const views = t.lines.map((l) => pose.subarray(3 * l.start, 3 * (l.start + l.n)));
  const bentViews = t.lines.map((l) => bent.subarray(3 * l.start, 3 * (l.start + l.n)));
  const centre = new THREE.Vector3(), sideDir = new THREE.Vector3();
  const rise = Math.abs(t.poses.step[1]) / 2;
  return {
    group: beams.group,
    pose,
    draw(eye, gain, bend) {
      const b = bend && !bend.idle ? bend : null, turned = !!b;
      centre.copy(t.centre);
      sideDir.copy(t.side);
      if (b) {
        b.apply(pose, 0, bent, 0, pose.length / 3);
        b.dir(sideDir, centre.y);
        b.point(centre);
      }
      // the head's midline section fades as it is seen edge-on, its articulators' outlines less
      const side = smooth(0.25, 0.8, Math.abs(v.copy(eye).sub(centre).normalize().dot(sideDir)));
      const cut = 0.22 + 0.78 * side, art = 0.45 + 0.55 * side;
      beams.begin();
      beams.gain = gain;
      t.lines.forEach((l, i) => {
        const p = turned ? bentViews[i] : views[i];
        let a = l.alpha;
        if (l.fade === "cut") a *= cut;
        else if (l.fade === "art") a *= art;
        else if (l.fade === "ring") {
          // an airway ring's plane holds the left-right axis and the line from its first point to the opposite one
          const h = 3 * Math.floor(l.n / 2);
          mid.set((p[0] + p[h]) / 2, (p[1] + p[h + 1]) / 2, (p[2] + p[h + 2]) / 2);
          normal.set(0, p[h + 2] - p[2], p[1] - p[h + 1]).normalize();
          const facing = Math.abs(v.copy(eye).sub(mid).normalize().dot(normal));
          a *= 1 - 0.65 * facing * facing;
        }
        if (l.trachea) a *= smooth(t.poses.end, t.poses.end + rise, views[i][1]);
        if (a > 1e-3) beams.line(p, l.n, l.color, l.width, { alpha: a, hot: l.hot });
      });
      beams.end();
      return side;
    },
    setResolution: (w, h) => beams.setResolution(w, h),
    dispose: () => beams.dispose(),
  };
}
