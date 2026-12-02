/**
 * The throat singing along to the video's sound (`sing-track.generated.json`, from
 * tools/cattrace/sing_track.ts): CHIMERA's articulation at a fixed frame rate, as its engine moved
 * while singing the voice's notes and syllables, with the voice's pitch, voicing and glottal opening.
 * Sampled at the audio's current time; no engine needed to read it.
 */
import type { HumanArtic } from "../../vendor/chimera/wasm/types.ts";
import type { TelemetryMessage } from "../../vendor/chimera/worklet/protocol.ts";

const KEYS = ["jaw", "tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "lipAp", "lipProt", "lipWidth", "labiodental", "velum", "larynx", "epilarynx", "ventricular", "lateral", "dorsum"] as const;
type Key = (typeof KEYS)[number];

export interface SingTrack {
  fps: number;
  frames: number;
  artic: Record<Key, Float32Array>;
  /** Hz (0: none) */
  f0: Float32Array;
  /** 0..1 */
  voicing: Float32Array;
  /** the glottis's widest opening over the last cycle (cm²) */
  glottis: Float32Array;
}

const isRecord = (x: unknown): x is Record<string, unknown> => typeof x === "object" && x !== null;
const isNums = (x: unknown, n: number): x is number[] => Array.isArray(x) && x.length === n && x.every((v) => typeof v === "number" && Number.isFinite(v));

export function parseSingTrack(x: unknown): SingTrack {
  if (!isRecord(x) || x.version !== 1 || typeof x.fps !== "number" || typeof x.frames !== "number" || !isRecord(x.artic)) throw new Error("sing track: not a version 1 file");
  const n = x.frames, a = x.artic;
  const col = (v: unknown, name: string) => {
    if (!isNums(v, n)) throw new Error(`sing track: ${name} needs ${n} numbers`);
    return new Float32Array(v);
  };
  const artic: Record<Key, Float32Array> = {
    jaw: col(a.jaw, "jaw"), tbX: col(a.tbX, "tbX"), tbY: col(a.tbY, "tbY"), ttX: col(a.ttX, "ttX"), ttY: col(a.ttY, "ttY"), ttCurl: col(a.ttCurl, "ttCurl"),
    root: col(a.root, "root"), lipAp: col(a.lipAp, "lipAp"), lipProt: col(a.lipProt, "lipProt"), lipWidth: col(a.lipWidth, "lipWidth"), labiodental: col(a.labiodental, "labiodental"),
    velum: col(a.velum, "velum"), larynx: col(a.larynx, "larynx"), epilarynx: col(a.epilarynx, "epilarynx"), ventricular: col(a.ventricular, "ventricular"), lateral: col(a.lateral, "lateral"), dorsum: col(a.dorsum, "dorsum"),
  };
  return { fps: x.fps, frames: n, artic, f0: col(x.f0, "f0"), voicing: col(x.voicing, "voicing"), glottis: col(x.glottis, "glottis") };
}

/** frame index and blend for time t (s), held at the ends */
function at(tr: SingTrack, t: number): [number, number, number] {
  const u = Math.min(Math.max(t * tr.fps, 0), tr.frames - 1);
  const i = Math.floor(u);
  return [i, Math.min(i + 1, tr.frames - 1), u - i];
}

/** The articulation at time t (s), between frames linearly. */
export function articAt(tr: SingTrack, t: number): HumanArtic {
  const [i, j, w] = at(tr, t);
  const v = (k: Key) => tr.artic[k][i] + (tr.artic[k][j] - tr.artic[k][i]) * w;
  return {
    jaw: v("jaw"), tbX: v("tbX"), tbY: v("tbY"), ttX: v("ttX"), ttY: v("ttY"), ttCurl: v("ttCurl"), root: v("root"), lipAp: v("lipAp"), lipProt: v("lipProt"),
    lipWidth: v("lipWidth"), labiodental: v("labiodental"), velum: v("velum"), larynx: v("larynx"), epilarynx: v("epilarynx"), ventricular: v("ventricular"), lateral: v("lateral"), dorsum: v("dorsum"),
  };
}

/**
 * What the head's vocal folds read from the engine's telemetry, made from the track at time t: one
 * glottal cycle of the recorded opening while voiced (the head replays it slowly, as a stroboscope
 * would), nothing otherwise. Everything else is empty or zero, so it draws no air, pressure or sparks.
 */
export function teleAt(tr: SingTrack, t: number, artic: HumanArtic): TelemetryMessage {
  const [i, j, w] = at(tr, t);
  const voicing = tr.voicing[i] + (tr.voicing[j] - tr.voicing[i]) * w;
  const peak = voicing > 0.3 ? tr.glottis[i] + (tr.glottis[j] - tr.glottis[i]) * w : 0;
  // an open quotient of about 0.6: a raised cosine, then closed
  const glottalArea = Float32Array.from({ length: 64 }, (_, k) => (k < 38 ? peak * 0.5 * (1 - Math.cos((2 * Math.PI * k) / 38)) : 0));
  const none = new Float32Array(0);
  return {
    type: "telemetry",
    t: {
      artic: Float32Array.from(KEYS.map((k) => artic[k])),
      phAreas: none, orAreas: none, phLen: 0, orLen: 0, pressureRms: none, flow: none, velumPort: 0,
      glottalArea, glottalFlow: none,
      f0: tr.f0[i] + (tr.f0[j] - tr.f0[i]) * w,
      voicing, pLung: 0, outRms: 0, noiseLevel: 0, noiseNode: -1, gate: 1, clock: t, active: [],
    },
    load: 0,
    body: { female: 0, child: 0 },
    nPh: 0,
    nOr: 0,
    beatStep: -1,
  };
}
