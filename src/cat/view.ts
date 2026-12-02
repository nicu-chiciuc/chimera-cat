/**
 * The traced cat, drawn as CHIMERA's 3D head is (its src/ui/render/anatomy3d.ts, AnatomyView3D): a
 * see-through wireframe of fat lines with max blending and fog, the WebGL frame copied into a 2D
 * canvas and given the 2D screens' `Glow`. The shell (wire.ts) is the head's recipe: rings by
 * height, verticals over the face, meridians round the back. The midline profile is the strong
 * line, and the features are their own groups, each in its own style; CHIMERA's throat
 * (throat.ts) shows through, and SING plays the video's sound while it sings along (player.ts,
 * poses.ts) and the cat performs the kitten's own mouth, eyes and head (perform.ts). Drag to turn, wheel or pinch to zoom, right-drag to pan, double-click to go back to
 * the start. VIDEO shows the clip beside the cat on the sound's clock, and the camera frames the cat
 * as the clip frames the kitten.
 */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Beams } from "../../vendor/chimera/ui/render/beams3d.ts";
import { Glow } from "../../vendor/chimera/ui/render/vector.ts";
import { V } from "../../vendor/chimera/ui/colors.ts";
import type { CatLines, CatWire, Look, ViewOpts, WireEye } from "./lines.ts";
import { SHELL_GROUPS, wireMesh } from "./wire.ts";
import { throatView, type Throat } from "./throat.ts";
import { poseSampler } from "./poses.ts";
import { songPlayer } from "./player.ts";
import { Bend, faceAt, insideLoop, mixFace, REST_FACE, type Face, type CatPerformance } from "./perform.ts";
import { mixPaws, pawsAt, pawView, REST_PAWS, type PawPose } from "./paws.ts";

interface Style {
  color: string;
  width: number;
  alpha: number;
  hot?: boolean;
}

/**
 * Each feature group's beam per look. Blue is the head's own: the midline profile as its skin
 * outline, the ears as its ears, the eyes as its eyes (ball, pupil, lids; the kitten's iris
 * fills the opening, so a separate iris ring made a target of each eye), the nose and mouth as its
 * nose. The cat look takes warm colours at the same weights.
 */
const STYLES: Record<Look, Record<string, Style>> = {
  blue: {
    profile: { color: V.blue, width: 1.5, alpha: 1 },
    earwire: { color: V.blueDim, width: 1.05, alpha: 0.9 },
    ball: { color: V.blueMid, width: 1.0, alpha: 0.35 },
    pupil: { color: V.blue, width: 1.0, alpha: 0.7 },
    lids: { color: V.blue, width: 1.25, alpha: 0.95 },
    highlights: { color: V.white, width: 1.3, alpha: 1, hot: true },
    nose: { color: V.blueMid, width: 1.0, alpha: 0.8 },
    mouth: { color: V.blueMid, width: 1.0, alpha: 0.8 },
    mouthOpen: { color: V.blue, width: 1.3, alpha: 0.95 },
    teeth: { color: "#dff3ff", width: 1.0, alpha: 0.85 },
    whiskers: { color: V.blueMid, width: 0.85, alpha: 0.6 },
    markings: { color: V.blueDim, width: 0.9, alpha: 0.6 },
    muzzle: { color: V.blueMid, width: 0.9, alpha: 0.5 },
  },
  cat: {
    profile: { color: "#ffa860", width: 1.5, alpha: 1 },
    earwire: { color: "#c8703a", width: 1.05, alpha: 0.9 },
    ball: { color: "#b07850", width: 1.0, alpha: 0.35 },
    pupil: { color: "#ffd8b0", width: 1.0, alpha: 0.7 },
    lids: { color: "#ffe9d2", width: 1.25, alpha: 0.95 },
    highlights: { color: V.white, width: 1.3, alpha: 1, hot: true },
    nose: { color: "#f0a890", width: 1.0, alpha: 0.8 },
    mouth: { color: "#f0a890", width: 1.0, alpha: 0.8 },
    mouthOpen: { color: "#ffb8a0", width: 1.3, alpha: 0.95 },
    teeth: { color: "#fff6ea", width: 1.0, alpha: 0.85 },
    whiskers: { color: "#fff6ea", width: 0.85, alpha: 0.6 },
    markings: { color: "#a8582c", width: 0.9, alpha: 0.6 },
    muzzle: { color: "#f0dcc8", width: 0.9, alpha: 0.5 },
  },
};
/** traced groups the wireframe draws again, cleaner (cat-lines.json keeps them for tools/cattrace/throat.ts) */
const REDRAWN = new Set(["eyes", "ears", "nose", "mouth"]);
/** the midline profile fades as the head's does when seen edge-on (anatomy3d.ts update(): `cut`) */
const FADES = new Set(["profile"]);

/** the head's fog runs from 3 cm in front of its middle to 30 cm behind, on a head 15 cm wide */
const FOG_NEAR = 2, FOG_FAR = 20;
/** room round the model in the framed view */
const MARGIN = 1.08;
const FOV = 24;
/** seconds to ease the throat back to rest when the song stops */
const EASE_REST = 0.3;
/** the open mouth's hole: lines in front of this depth fade over it, from this mouth opening to full */
const HOLE_Z = 2.5, HOLE_FROM = 0.08, HOLE_FULL = 0.3;
/** the teeth show from this mouth opening, fully at the next */
const TEETH_FROM = 0.35, TEETH_FULL = 0.55;
/** a glint goes as its eye's opening falls from GLINT_OPEN to GLINT_SHUT */
const GLINT_SHUT = 0.25, GLINT_OPEN = 0.5;
/** the slow idle sway: radians and its rate (rad/s) */
const SWAY = 0.05, SWAY_RATE = 0.5;
/** VIDEO: frames the playing video may drift from the sound before it is set right */
const DRIFT = 1.5;

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
const rad = THREE.MathUtils.degToRad;
const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** the look switch's two words, and when there is a throat its on/off word and the song's, and the video's, in the box's top-right corner */
function lookSwitch(
  box: HTMLElement,
  look: Look,
  onPick: (l: Look) => void,
  throat: { on: boolean; toggle: () => void; sing: () => void } | null,
  video: { on: boolean; toggle: () => void } | null,
): HTMLElement & { show: (l: Look, throatOn: boolean, singing: boolean, videoOn: boolean) => void } {
  if (getComputedStyle(box).position === "static") box.style.position = "relative";
  const bar = document.createElement("div");
  bar.style.cssText = "position:absolute;top:10px;right:12px;display:flex;gap:2px;z-index:1";
  const word = (text: string, onClick: () => void) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = text;
    b.style.cssText =
      "font:500 11px/1 system-ui,sans-serif;letter-spacing:.14em;text-transform:uppercase;background:none;border:0;padding:8px 8px;cursor:pointer";
    b.addEventListener("click", onClick);
    bar.append(b);
    return b;
  };
  const buttons = (["cat", "blue"] as const).map((l) => ({ l, b: word(l, () => onPick(l)) }));
  const throatButton = throat ? word("throat", throat.toggle) : null;
  if (throatButton) throatButton.style.marginLeft = "10px";
  const singButton = throat ? word("sing", throat.sing) : null;
  const videoButton = video ? word("video", video.toggle) : null;
  if (videoButton) videoButton.style.marginLeft = "10px";
  const mark = (b: HTMLButtonElement, on: boolean) => {
    b.setAttribute("aria-pressed", String(on));
    b.style.color = on ? V.blue : V.blueDim;
  };
  const show = (cur: Look, throatOn: boolean, singing: boolean, videoOn: boolean) => {
    for (const { l, b } of buttons) mark(b, l === cur);
    if (throatButton) mark(throatButton, throatOn);
    if (singButton) mark(singButton, singing);
    if (videoButton) mark(videoButton, videoOn);
  };
  show(look, throat?.on ?? false, false, video?.on ?? false);
  box.append(bar);
  return Object.assign(bar, { show });
}

/** points kept by a clip, at their rest place */
type Keep = (x: number, y: number, z: number) => boolean;
/** draws a group's polyline: `mul` on its alpha, only the runs `keep` passes, `placed` when already turned with the head */
type Put = (name: string, pts: Float32Array, o?: { mul?: number; keep?: Keep | null; placed?: boolean }) => void;

/**
 * an eyeball as the head draws one, for an eye at `cam`: its outline facing the camera and the pupil
 * on its front (the lids are a wire group). While the cat performs, the ball turns with the head
 * (`place`), the pupil shows only inside the lid (`keep`) and the outline dims as the eye shuts.
 */
function eyeball(put: Put, e: WireEye, cam: THREE.Vector3, shown: (n: string) => boolean, tmp: THREE.Vector3[], perf: { place: (p: THREE.Vector3) => void; keep: Keep; open: number } | null): void {
  const [c, u, v, n] = tmp;
  c.set(...e.c);
  const circle = (centre: THREE.Vector3, normal: THREE.Vector3, r: number, steps: number) => {
    u.set(0, 1, 0);
    if (Math.abs(normal.y) > 0.9) u.set(1, 0, 0);
    u.cross(normal).normalize();
    v.copy(normal).cross(u);
    const a = new Float32Array(3 * (steps + 1));
    for (let i = 0; i <= steps; i++) {
      const t = (i / steps) * Math.PI * 2, cs = Math.cos(t) * r, sn = Math.sin(t) * r;
      a[3 * i] = centre.x + u.x * cs + v.x * sn;
      a[3 * i + 1] = centre.y + u.y * cs + v.y * sn;
      a[3 * i + 2] = centre.z + u.z * cs + v.z * sn;
    }
    return a;
  };
  if (shown("ball")) {
    const placed = tmp[5].copy(c);
    perf?.place(placed);
    put("ball", circle(placed, n.copy(cam).sub(placed).normalize(), e.r, 36), perf ? { mul: 0.45 + 0.55 * smooth(0.1, 0.6, perf.open), placed: true } : undefined);
  }
  n.set(...e.d);
  const on = (r: number) => tmp[4].copy(c).addScaledVector(n, Math.sqrt(Math.max(0, e.r * e.r - r * r)));
  if (shown("pupil")) put("pupil", circle(on(e.pupil), n, e.pupil, 20), perf ? { keep: perf.keep } : undefined);
}

/** Draws the cat into `box` (filled by a canvas); returns a function that takes it down. */
export function mountCat(
  box: HTMLElement,
  data: CatLines,
  wire: CatWire | null,
  throat: Throat | null,
  o: ViewOpts,
  /**
   * audio: the video's sound (a URL or data URI) for SING; without it the song runs silent. perf: the kitten's own motion, performed while singing.
   * video: the clip without its sound, for VIDEO (needs perf)
   */
  opts: { touchScroll?: boolean; onDrawn?: () => void; audio?: string | null; perf?: CatPerformance | null; video?: string | null } = {},
): () => void {
  const canvas = document.createElement("canvas");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", "A cat in glowing lines. Drag to turn it, scroll or pinch to zoom, double-click to go back to the start.");
  canvas.style.cssText = "display:block;width:100%;height:100%";
  box.append(canvas);
  // VIDEO: the clip beside the cat, on the song's clock, and the camera following its framing
  const videoSrc = throat && opts.perf ? (opts.video ?? null) : null;
  const video = videoSrc ? document.createElement("video") : null;
  let videoOn = !!video && o.video, videoAsked = false, videoBlob = "";
  /** the clip fetched whole, so it can be seeked anywhere even where the server ignores byte ranges */
  const loadVideo = () => {
    if (!video || !videoSrc || videoAsked) return;
    videoAsked = true;
    fetch(videoSrc)
      .then((r) => (r.ok ? r.blob() : Promise.reject(new Error(String(r.status)))))
      .then((b) => (video.src = videoBlob = URL.createObjectURL(b)))
      .catch(() => (video.src = videoSrc));
  };
  if (video) {
    video.muted = video.defaultMuted = true;
    video.playsInline = true;
    video.preload = "auto";
    // set to its time once it can show a frame
    video.addEventListener("loadeddata", () => wake());
    video.style.cssText = "display:none;flex:none;background:#000";
    canvas.style.flex = "none";
    box.style.alignItems = box.style.justifyContent = "center";
    box.insertBefore(video, canvas);
    if (videoOn) loadVideo();
  }
  /** VIDEO on: two equal squares, side by side in a wide box, the video on top in a tall one */
  const place = () => {
    if (!video) return;
    box.style.display = videoOn ? "flex" : "";
    video.style.display = videoOn ? "block" : "none";
    if (!videoOn) {
      canvas.style.width = canvas.style.height = "100%";
      return;
    }
    const cs = getComputedStyle(box);
    const bw = box.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    const bh = box.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
    const wide = bw > bh, s = Math.floor(wide ? Math.min(bw / 2, bh) : Math.min(bw, bh / 2));
    box.style.flexDirection = wide ? "row" : "column";
    for (const el of [video, canvas]) el.style.width = el.style.height = `${s}px`;
  };
  place();
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("no 2D canvas");
  const glCanvas = document.createElement("canvas");
  const gl = new THREE.WebGLRenderer({ canvas: glCanvas, antialias: true, alpha: false, powerPreference: "high-performance" });
  // the palette's sRGB values go straight through, as on the 2D screens
  gl.outputColorSpace = THREE.LinearSRGBColorSpace;
  gl.setClearColor(0x000000, 1);
  const glow = new Glow();

  const scene = new THREE.Scene();
  const fog = new THREE.Fog(0x000000, 1, 2);
  scene.fog = fog;
  const model = new THREE.Group();
  scene.add(model);

  const shown = (name: string) => !(o.only && !o.only.has(name)) && !o.hide.has(name);
  // framing comes from everything but the faded bottom, so a filtered view lines up with the whole one
  const bounds = new THREE.Box3();
  const v = new THREE.Vector3(), eye = new THREE.Vector3(), toCam = new THREE.Vector3(), headX = new THREE.Vector3();
  let bottom = Infinity;
  for (const g of wire?.groups ?? []) for (const l of g.lines) for (let i = 1; i < l.pts.length; i += 3) bottom = Math.min(bottom, l.pts[i]);
  for (const g of data.groups) for (const l of g.lines) for (let i = 0; i < l.length; i += 3) bounds.expandByPoint(v.set(l[i], l[i + 1], l[i + 2]));
  for (const g of wire?.groups ?? []) for (const l of g.lines) for (let i = 0; i < l.pts.length; i += 3) if (l.pts[i + 1] > bottom + 1) bounds.expandByPoint(v.fromArray(l.pts, i));
  if (bounds.isEmpty()) bounds.set(new THREE.Vector3(-5, -5, -5), new THREE.Vector3(5, 5, 5));

  const shell = wire ? wireMesh(wire, o.look, bottom, shown) : null;
  if (shell) model.add(shell.group);
  // the front legs: kept out of the framing above, so they never move the camera
  const legs = wire && opts.perf && shown("paws") ? pawView(opts.perf.paws, o.look, bottom) : null;
  if (legs) model.add(legs.group);
  const beams = new Beams();
  model.add(beams.group);
  // the throat is seen through the shell, as the head's insides are through its skin
  const inner = throat ? throatView(throat) : null;
  let throatOn = !!inner && shown("throat");
  if (inner) model.add(inner.group);
  // the song: the throat's pose follows the sound's clock, and eases back to rest when it stops
  const sample = throat ? poseSampler(throat.poses) : null;
  const goal = new Float32Array(throat?.rest.length ?? 0), from = new Float32Array(goal.length);
  let singing = false, easeT = 1;
  const player = throat ? songPlayer(opts.audio ?? null, throat.poses.frames / throat.poses.fps, () => setSinging(false)) : null;
  const probe: NonNullable<Window["__catSing"]> = { t: null, clock: "off", audio: player?.audio ?? null, video };
  window.__catSing = probe;
  // the kitten's own performance eases in and out with the throat
  const perf = throat ? (opts.perf ?? null) : null;
  const face: Face = { ...REST_FACE }, faceFrom: Face = { ...REST_FACE }, faceGoal: Face = { ...REST_FACE };
  const paw: PawPose = { ...REST_PAWS }, pawFrom: PawPose = { ...REST_PAWS }, pawGoal: PawPose = { ...REST_PAWS };
  const bend = new Bend();
  /** the song time a headless render holds (window.__catAt), over the clock and `song=` */
  let renderT: number | null = null;
  /** the song time the camera follows the video's framing at */
  let followT = 0;
  function setSinging(on: boolean) {
    if (!player || !inner) return;
    if (on) {
      throatOn = true;
      player.start();
      // in the same tap as the sound, so phones let it play
      if (video && videoOn) {
        video.currentTime = 0;
        video.play().catch(() => {});
      }
    } else player.stop();
    singing = on;
    from.set(inner.pose);
    Object.assign(faceFrom, face);
    Object.assign(pawFrom, paw);
    easeT = 0;
    bar.show(look, throatOn, singing, videoOn);
    wake();
  }
  /** the video on the song's clock: playing while the sound runs, set right when it drifts; otherwise held on the frame of `at` */
  const syncVideo = (at: number) => {
    if (!video || !videoOn || !perf || !player) return;
    const live = singing && renderT === null;
    if (live && player.clock === "wait") return;
    const run = live && (player.clock === "timer" || player.audio?.paused === false);
    if (run && video.paused && !video.ended) video.play().catch(() => {});
    if (!run && !video.paused) video.pause();
    const fps = perf.motion.fps, want = run ? at : (Math.floor(at * fps + 1e-6) + 0.5) / fps;
    if (!video.seeking && Math.abs(video.currentTime - want) > (run ? DRIFT : 0.4) / fps) video.currentTime = want;
  };
  const stepPose = (dt: number) => {
    if (!inner || !throat || !sample || !player) return;
    const t = singing ? player.time() : null;
    const at = renderT ?? (singing ? t : o.song);
    if (at !== null) sample(at, goal);
    else goal.set(throat.rest);
    if (perf && at !== null) faceAt(perf.motion, at, faceGoal);
    else Object.assign(faceGoal, REST_FACE);
    if (perf && at !== null) pawsAt(perf.paws, at, pawGoal);
    else Object.assign(pawGoal, REST_PAWS);
    if (easeT < 1) {
      easeT = o.still ? 1 : Math.min(1, easeT + dt / EASE_REST);
      const e = ease(easeT);
      for (let i = 0; i < goal.length; i++) inner.pose[i] = from[i] + (goal[i] - from[i]) * e;
      mixFace(faceFrom, faceGoal, e, face);
      mixPaws(pawFrom, pawGoal, e, paw);
    } else {
      inner.pose.set(goal);
      Object.assign(face, faceGoal);
      Object.assign(paw, pawGoal);
    }
    bend.set(face);
    followT = at ?? 0;
    syncVideo(followT);
    probe.t = singing ? t : null;
    probe.clock = player.clock;
  };
  let look = o.look;
  const tmp = Array.from({ length: 6 }, () => new THREE.Vector3());
  // the open mouth's hole: shell and feature lines over it fade, so it reads dark
  let holeLoop: Float32Array | null = null, holeK = 0;
  const hb = { x0: 0, x1: 0, y0: 0, y1: 0 };
  const holeDim = (x: number, y: number, z: number) => {
    if (!holeLoop || z < HOLE_Z || x < hb.x0 || x > hb.x1 || y < hb.y0 || y > hb.y1) return 1;
    return 1 - holeK * smooth(-0.02, 0.12, insideLoop(holeLoop, x, y));
  };
  // the legs cover the shell behind them, as the mouth's hole does
  const shellDim = (x: number, y: number, z: number) => holeDim(x, y, z) * (legs ? legs.dim(x, y, z) : 1);
  const outsideHole: Keep = (x, y, z) => shellDim(x, y, z) > 0.5;
  let wasPerforming = true, shellDrawn: number | undefined = -1;
  /** the features, for an eye at `cam` (the model's frame); `side` is how much it is seen from the side */
  const drawLines = (cam: THREE.Vector3, side: number) => {
    const S = STYLES[look], cut = 0.22 + 0.78 * side;
    const performing = !!perf && face.on > 0;
    beams.begin();
    const put: Put = (name, pts, { mul = 1, keep = null, placed = false } = {}) => {
      const s = S[name];
      if (!s) return;
      const alpha = s.alpha * mul * (FADES.has(name) ? cut : 1);
      if (alpha <= 0) return;
      const run = (a: number, b: number) => {
        if (b - a < 2) return;
        const p = a === 0 && 3 * b === pts.length ? pts : pts.subarray(3 * a, 3 * b);
        beams.line(performing && !placed ? bend.line(p) : p, b - a, s.color, s.width, { alpha, hot: s.hot });
      };
      const n = pts.length / 3;
      if (!keep) return run(0, n);
      let start = -1;
      for (let i = 0; i <= n; i++) {
        const ok = i < n && keep(pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]);
        if (ok && start < 0) start = i;
        else if (!ok && start >= 0) {
          run(start, i);
          start = -1;
        }
      }
    };
    if (!perf || !performing) {
      holeK = 0;
      for (const g of wire?.groups ?? []) if (!SHELL_GROUPS.has(g.name) && shown(g.name)) for (const l of g.lines) put(g.name, l.pts);
      for (const g of data.groups) if (shown(g.name) && !(wire && REDRAWN.has(g.name))) for (const l of g.lines) put(g.name, l);
      for (const e of wire?.eyes ?? []) eyeball(put, e, cam, shown, tmp, null);
      beams.end();
      return;
    }
    // performing: the traced shapes take over from the rest drawing's mouth opening and lids as `on` rises
    const on = face.on, mouth = perf.shapes.mouth(face.mouth);
    holeLoop = mouth.inside;
    holeK = on * smooth(HOLE_FROM, HOLE_FULL, face.mouth);
    hb.x0 = hb.y0 = Infinity;
    hb.x1 = hb.y1 = -Infinity;
    for (let i = 0; i < holeLoop.length; i += 3) {
      hb.x0 = Math.min(hb.x0, holeLoop[i] - 0.2);
      hb.x1 = Math.max(hb.x1, holeLoop[i] + 0.2);
      hb.y0 = Math.min(hb.y0, holeLoop[i + 1] - 0.2);
      hb.y1 = Math.max(hb.y1, holeLoop[i + 1] + 0.2);
    }
    const hole = holeK > 0 || legs ? outsideHole : null;
    const lids = [perf.shapes.lid(0, face.eyeL), perf.shapes.lid(1, face.eyeR)];
    const opening = [face.eyeL, face.eyeR];
    const eyeOf = (x: number) => (x < 0 ? 0 : 1);
    const inLid: Keep = (x, y) => insideLoop(lids[eyeOf(x)], x, y) > 0;
    for (const g of wire?.groups ?? []) {
      if (SHELL_GROUPS.has(g.name) || !shown(g.name)) continue;
      g.lines.forEach((l, i) => {
        // the rest drawing's lids and mouth opening (the mouth's first line; the second is the philtrum)
        if (g.name === "lids" || (g.name === "mouth" && i === 0)) put(g.name, l.pts, { mul: 1 - on });
        else put(g.name, l.pts, { keep: g.name === "nose" || g.name === "earwire" ? null : hole });
      });
    }
    if (shown("lids")) for (const lid of lids) put("lids", lid, { mul: on });
    if (shown("mouth")) {
      // an open mouth is drawn as boldly as the lids, so it reads over the throat behind it
      const bold = smooth(HOLE_FROM, HOLE_FULL, face.mouth);
      put("mouth", mouth.outline, { mul: on * (1 - bold) });
      put("mouthOpen", mouth.outline, { mul: on * bold });
      const teeth = on * smooth(TEETH_FROM, TEETH_FULL, face.mouth);
      if (teeth > 0) for (const t of perf.shapes.teeth()) put("teeth", t, { mul: teeth });
    }
    for (const g of data.groups) {
      if (!shown(g.name) || (wire && REDRAWN.has(g.name))) continue;
      for (const l of g.lines) {
        if (g.name !== "highlights") put(g.name, l, { keep: hole });
        else {
          // a glint shows only inside its lid, and goes as the eye shuts
          const open = opening[eyeOf(l[0])];
          put(g.name, l, { keep: inLid, mul: 1 - on + on * smooth(GLINT_SHUT, GLINT_OPEN, open) });
        }
      }
    }
    const place = (p: THREE.Vector3) => void bend.point(p);
    for (const e of wire?.eyes ?? []) eyeball(put, e, cam, shown, tmp, { place, keep: inLid, open: 1 - on + on * opening[eyeOf(e.c[0])] });
    beams.end();
  };

  const target = bounds.getCenter(new THREE.Vector3());
  if (o.at) target.set(o.at[0], o.at[1], target.z);
  const half = bounds.getSize(new THREE.Vector3()).multiplyScalar(0.5);
  // across the screen it may be turned any way round
  const reach = Math.hypot(half.x, half.z);

  const persp = new THREE.PerspectiveCamera(FOV, 1, 0.1, 2000);
  const orthoCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 2000);
  const camera = o.ortho ? orthoCam : persp;
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = !o.still;
  controls.dampingFactor = 0.08;
  controls.rotateSpeed = 0.7;
  controls.zoomSpeed = 0.8;
  controls.screenSpacePanning = true;
  controls.target.copy(target);
  controls.enabled = !videoOn;
  // a page in a scrolling frame: vertical swipes scroll it, sideways ones turn the cat
  if (opts.touchScroll) canvas.style.touchAction = "pan-y";

  let w = 0, h = 0, dpr = 1;
  /** the camera distance that frames the model (perspective; the ortho camera stands back this far) */
  let fitDist = 1;
  /** the ortho camera's half-height at zoom 1 */
  let fitHalf = 1;
  const homePos = (out: THREE.Vector3) => {
    const yaw = rad(o.yaw), pitch = rad(o.pitch);
    const d = o.ortho ? fitDist : fitDist / o.zoom;
    return out.set(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)).multiplyScalar(d).add(target);
  };
  const fit = () => {
    const b = canvas.getBoundingClientRect();
    dpr = Math.min(2, window.devicePixelRatio || 1);
    w = Math.max(1, b.width);
    h = Math.max(1, b.height);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    gl.setPixelRatio(dpr);
    gl.setSize(w, h, false);
    beams.setResolution(w, h);
    shell?.setResolution(w, h);
    legs?.setResolution(w, h);
    inner?.setResolution(w, h);
    const aspect = w / h, t = Math.tan(rad(FOV / 2));
    fitHalf = MARGIN * Math.max(half.y, reach / aspect);
    fitDist = fitHalf / t + reach;
    persp.aspect = aspect;
    persp.updateProjectionMatrix();
    orthoCam.left = -fitHalf * aspect;
    orthoCam.right = fitHalf * aspect;
    orthoCam.top = fitHalf;
    orthoCam.bottom = -fitHalf;
    orthoCam.updateProjectionMatrix();
    controls.minDistance = 0.25 * fitDist;
    controls.maxDistance = 2.8 * fitDist;
  };
  fit();
  camera.position.copy(homePos(v));
  const homeZoom = () => (!o.ortho ? 1 : o.ppu ? (o.ppu * 2 * fitHalf) / h : o.zoom);
  orthoCam.zoom = homeZoom();
  orthoCam.updateProjectionMatrix();
  controls.minZoom = 0.35;
  controls.maxZoom = 6;
  controls.update();

  // double-click: back to the starting view, orbiting round the target (as the head's)
  const tween = { on: false, t: 0, p0: new THREE.Vector3(), p1: new THREE.Vector3(), q0: new THREE.Vector3(), z0: 1, z1: 1 };
  const s0 = new THREE.Spherical(), s1 = new THREE.Spherical(), off = new THREE.Vector3();
  const home = () => {
    tween.p0.copy(camera.position);
    tween.q0.copy(controls.target);
    homePos(tween.p1);
    tween.z0 = orthoCam.zoom;
    tween.z1 = homeZoom();
    tween.t = 0;
    tween.on = true;
    wake();
  };
  const stepTween = (dt: number) => {
    if (!tween.on) return;
    tween.t = o.still ? 1 : Math.min(1, tween.t + dt / 0.9);
    const e = ease(tween.t);
    s0.setFromVector3(off.copy(tween.p0).sub(tween.q0));
    s1.setFromVector3(off.copy(tween.p1).sub(target));
    let dth = s1.theta - s0.theta;
    dth -= Math.round(dth / (2 * Math.PI)) * 2 * Math.PI;
    s0.set(s0.radius + (s1.radius - s0.radius) * e, s0.phi + (s1.phi - s0.phi) * e, s0.theta + dth * e);
    controls.target.lerpVectors(tween.q0, target, e);
    camera.position.copy(controls.target).add(off.setFromSpherical(s0));
    orthoCam.zoom = tween.z0 + (tween.z1 - tween.z0) * e;
    orthoCam.updateProjectionMatrix();
    if (tween.t >= 1) tween.on = false;
  };
  canvas.addEventListener("dblclick", home);

  /** VIDEO: from the front, the head's middle (the head is 10 units wide) where the kitten's is in the video's frame at song time t, at its size */
  const follow = (t: number) => {
    if (!perf) return;
    const m = perf.motion, i = Math.min(m.frames - 1, Math.max(0, Math.floor(t * m.fps + 1e-6))), s = m.place.size[i];
    const x = ((0.5 - m.place.x[i]) * 10) / s, y = ((m.place.y[i] - 0.5) * 10) / s;
    controls.target.set(x, y, target.z);
    persp.position.set(x, y, 5 / (s * Math.tan(rad(FOV / 2))));
    persp.lookAt(controls.target);
  };
  const setVideo = (on: boolean) => {
    if (!video) return;
    videoOn = on;
    controls.enabled = !on;
    if (on) loadVideo();
    else {
      video.pause();
      home();
    }
    place();
    fit();
    bar.show(look, throatOn, singing, videoOn);
    wake();
  };

  const bar = lookSwitch(
    box,
    look,
    (l) => {
      look = l;
      shell?.setLook(l);
      legs?.setLook(l);
      bar.show(l, throatOn, singing, videoOn);
      wake();
    },
    inner
      ? {
          on: throatOn,
          toggle: () => {
            throatOn = !throatOn;
            // a hidden throat doesn't sing
            if (!throatOn && singing) setSinging(false);
            bar.show(look, throatOn, singing, videoOn);
            wake();
          },
          sing: () => setSinging(!singing),
        }
      : null,
    video ? { on: videoOn, toggle: () => setVideo(!videoOn) } : null,
  );
  if (!o.bar) bar.style.display = "none";

  // idle: a slow sway, held while the cat is being turned
  let clock = 0, idle = 1, held = false;
  controls.addEventListener("start", () => {
    tween.on = false;
    held = true;
  });
  controls.addEventListener("end", () => (held = false));

  const draw = () => {
    if (videoOn) follow(followT);
    const view = videoOn ? persp : camera;
    const dist = view.position.distanceTo(controls.target);
    fog.near = dist - FOG_NEAR;
    fog.far = fog.near + FOG_NEAR + FOG_FAR;
    model.updateMatrixWorld();
    model.worldToLocal(eye.copy(view.position));
    const performing = !!perf && face.on > 0;
    // seen from the side: the eye's direction across the head (the midline section faces x, turned with the head)
    headX.set(1, 0, 0);
    if (performing) headX.applyQuaternion(bend.q);
    const side = smooth(0.25, 0.8, Math.abs(toCam.copy(eye).sub(videoOn ? controls.target : target).normalize().dot(headX)));
    legs?.draw(paw);
    drawLines(eye, side);
    // at rest the cover holds, so the shell is only redone when something moved
    if (performing || wasPerforming || legs?.drawn !== shellDrawn) shell?.perform(performing ? bend : null, legs || (performing && holeK > 0) ? shellDim : null);
    wasPerforming = performing;
    shellDrawn = legs?.drawn;
    if (inner) {
      inner.group.visible = throatOn;
      if (throatOn) inner.draw(eye, 1, performing ? bend : null, legs ? legs.dim : null);
    }
    gl.render(scene, view);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(glCanvas, 0, 0, canvas.width, canvas.height);
    glow.apply(canvas, ctx, dpr);
  };

  let raf = 0, last = performance.now(), drawn = false;
  const frame = (now: number) => {
    raf = 0;
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    stepTween(dt);
    stepPose(dt);
    // following the video, the camera is set in draw
    const moved = !videoOn && controls.update(dt);
    if (!o.still) {
      clock += dt;
      idle = held ? Math.max(0, idle - dt * 2) : Math.min(1, idle + dt * 0.4);
      model.rotation.y = SWAY * idle * Math.sin(clock * SWAY_RATE);
    }
    draw();
    if (!drawn) {
      drawn = true;
      opts.onDrawn?.();
    }
    if (!o.still || tween.on || moved || singing || easeT < 1) wake();
  };
  function wake() {
    if (!raf) raf = requestAnimationFrame(frame);
  }
  controls.addEventListener("change", wake);
  // a headless render: the cat at song time t, drawn now, with the sway taken from t so runs repeat
  window.__catAt = (t: number, sway = true) => {
    renderT = t;
    model.rotation.y = sway ? SWAY * Math.sin(t * SWAY_RATE) : 0;
    stepPose(0);
    draw();
  };
  const ro = new ResizeObserver(() => {
    place();
    fit();
    wake();
  });
  ro.observe(canvas);
  if (video) ro.observe(box);
  wake();

  return () => {
    if (raf) cancelAnimationFrame(raf);
    ro.disconnect();
    canvas.removeEventListener("dblclick", home);
    controls.dispose();
    player?.dispose();
    if (window.__catSing === probe) window.__catSing = undefined;
    window.__catAt = undefined;
    beams.dispose();
    shell?.dispose();
    legs?.dispose();
    inner?.dispose();
    gl.dispose();
    gl.forceContextLoss();
    canvas.remove();
    bar.remove();
    if (video) {
      video.pause();
      video.removeAttribute("src");
      video.load();
      video.remove();
      if (videoBlob) URL.revokeObjectURL(videoBlob);
      box.style.display = "";
    }
  };
}
