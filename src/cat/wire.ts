/**
 * The cat's shell (rings, verticals, meridians) as one static mesh of fat line segments, built
 * once and styled as the head styles its shell (src/ui/render/anatomy3d.ts update(): blueDim,
 * 0.85 px, alpha 0.42): max blending, fog, no depth test, so it is see-through. Each point's
 * brightness follows the video still around that level; the brown look takes the still's colour.
 */
import * as THREE from "three";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { V } from "../../vendor/chimera/ui/colors.ts";
import type { CatWire, Look, WireLine } from "./lines.ts";
import type { Bend } from "./perform.ts";

export const SHELL_GROUPS = new Set(["rings", "verticals", "meridians"]);
const WIDTH = 0.85, ALPHA = 0.42;
/** the tone the head's own shell brightness stands for (mid fur) */
const MID = 0.65;
const CONTRAST = 1.6, GAIN = 2;
/** the brown look's brightness for mid fur, so it reads about as bright as the blue, and its saturation boost */
const CAT = 0.3, SAT = 1.3;
/** the lines fade out over this many units at the bottom, where the video cuts the body */
export const FADE = 2.5;

const hex = (h: string): [number, number, number] => {
  const v = parseInt(h.slice(1), 16);
  return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
};
const DIM = hex(V.blueDim), BRIGHT = hex(V.blue);
const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** a point's colour in a look, into out[o..o+2]: mid fur at the head's shell brightness, dark fur
 *  fading out, pale fur up to GAIN times as bright and towards the brighter blue */
export function shade(look: Look, l: WireLine, i: number, fade: number, out: Float32Array, o: number): void {
  const t = l.tone ? l.tone[i] : MID;
  const k = Math.min(GAIN, (t / MID) ** CONTRAST) * fade;
  if (look === "brown" && l.rgb) {
    // thin lines on black wash the ginger towards tan, so it is made a little stronger
    const r = l.rgb, m = Math.max(r[3 * i], r[3 * i + 1], r[3 * i + 2]);
    for (let c = 0; c < 3; c++) out[o + c] = CAT * k * Math.max(0, m - (m - r[3 * i + c]) * SAT);
    return;
  }
  const p = smooth(MID, 1, t);
  for (let c = 0; c < 3; c++) out[o + c] = ALPHA * k * (DIM[c] + (BRIGHT[c] - DIM[c]) * p);
}

export interface WireMesh {
  group: THREE.Group;
  setLook(look: Look): void;
  /**
   * the shell turned by `bend` (null: at rest) and each point dimmed by `dim` at its rest place
   * (null: none); both null puts back exactly the rest mesh
   */
  perform(bend: Bend | null, dim: ((x: number, y: number, z: number) => number) | null): void;
  setResolution(w: number, h: number): void;
  dispose(): void;
}

export const touch = (geo: LineSegmentsGeometry, name: string) => {
  const a = geo.getAttribute(name);
  if (a instanceof THREE.InterleavedBufferAttribute) a.data.needsUpdate = true;
};

/** the shell's line style: see-through, max blending, fog, colour per point */
export function shellMaterial(): LineMaterial {
  const mat = new LineMaterial({ linewidth: WIDTH, vertexColors: true, transparent: true, depthTest: false, depthWrite: false, toneMapped: false });
  mat.blending = THREE.CustomBlending;
  mat.blendEquation = THREE.MaxEquation;
  mat.fog = true;
  return mat;
}

/** the shell groups `keep` passes; they fade out going down to `bottom` */
export function wireMesh(w: CatWire, look: Look, bottom: number, keep: (group: string) => boolean): WireMesh {
  const lines = w.groups.filter((g) => SHELL_GROUPS.has(g.name) && keep(g.name)).flatMap((g) => g.lines);
  const pos: number[] = [];
  for (const l of lines) for (let i = 0; i + 5 < l.pts.length; i += 3) for (let k = 0; k < 6; k++) pos.push(l.pts[i + k]);
  const geo = new LineSegmentsGeometry();
  // the geometry keeps these arrays, so the song can move and dim them in place
  const rest = new Float32Array(pos), live = new Float32Array(pos);
  geo.setPositions(live);
  const col = new Float32Array(pos.length), liveCol = new Float32Array(pos.length);
  let moved = false, dimmed = false;
  const colour = (lk: Look) => {
    let o = 0;
    for (const l of lines) {
      const n = l.pts.length / 3;
      for (let i = 0; i < n - 1; i++, o += 6) {
        shade(lk, l, i, smooth(bottom, bottom + FADE, l.pts[3 * i + 1]), col, o);
        shade(lk, l, i + 1, smooth(bottom, bottom + FADE, l.pts[3 * i + 4]), col, o + 3);
      }
    }
    liveCol.set(col);
    dimmed = false;
    geo.setColors(liveCol);
  };
  colour(look);
  const perform = (bend: Bend | null, dim: ((x: number, y: number, z: number) => number) | null) => {
    if (bend && !bend.idle) {
      bend.apply(rest, 0, live, 0, rest.length / 3);
      moved = true;
      touch(geo, "instanceStart");
    } else if (moved) {
      live.set(rest);
      moved = false;
      touch(geo, "instanceStart");
    }
    if (dim) {
      for (let i = 0; i < rest.length; i += 3) {
        const k = dim(rest[i], rest[i + 1], rest[i + 2]);
        liveCol[i] = col[i] * k;
        liveCol[i + 1] = col[i + 1] * k;
        liveCol[i + 2] = col[i + 2] * k;
      }
      dimmed = true;
      touch(geo, "instanceColorStart");
    } else if (dimmed) {
      liveCol.set(col);
      dimmed = false;
      touch(geo, "instanceColorStart");
    }
  };
  const mat = shellMaterial();
  const mesh = new LineSegments2(geo, mat);
  mesh.frustumCulled = false;
  const group = new THREE.Group();
  group.add(mesh);
  return {
    group,
    setLook: colour,
    perform,
    setResolution: (wd, h) => mat.resolution.set(wd, h),
    dispose() {
      geo.dispose();
      mat.dispose();
    },
  };
}
