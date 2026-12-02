/**
 * The CHIMERA checkout that the engine-dependent extractors (throat.ts, sing_track.ts) run:
 * upstream jamesondh/chimera-vocal-synth at COMMIT, after `bun install` and `bun run wasm`. Given as
 * `--chimera <path>`. Its modules are loaded from there at run time, so this repository holds none
 * of the engine; the types below say what the extractors use of them.
 */
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import type { BodyMix, Gesture, HumanArtic, HumanFrame, Segment, SungNote, VoiceTelemetry } from "../../vendor/chimera/wasm/types.ts";
import type { TelemetryMessage } from "../../vendor/chimera/worklet/protocol.ts";

/** the upstream commit the generated files were made with (vendor/chimera/README.md) */
export const COMMIT = "9ce7771455630d616f29a4aa5cf1e152643ddb75";

const at = process.argv.indexOf("--chimera");
const given = at >= 0 ? process.argv[at + 1] : undefined;
if (!given) throw new Error("give the CHIMERA checkout: --chimera <path> (see tools/cattrace/README.md)");
export const ROOT = resolve(given);
if (!existsSync(`${ROOT}/src/wasm/chimera.wasm`)) throw new Error(`${ROOT}: no src/wasm/chimera.wasm; run \`bun install && bun run wasm\` there`);
const head = Bun.spawnSync(["git", "-C", ROOT, "rev-parse", "HEAD"]).stdout.toString().trim();
if (head !== COMMIT) console.warn(`chimera: ${ROOT} is at ${head || "no git commit"}, not ${COMMIT}; the output may differ from the committed files`);

/** a module of the checkout, by its path there */
export const load = (path: string) => import(`${ROOT}/${path}`);

export interface Harness {
  initEngine(): Promise<void>;
  wasmModule: WebAssembly.Module;
}

export interface Engine {
  NEUTRAL: Readonly<HumanArtic>;
  ARTIC_KEYS: readonly string[];
  VOWEL_TARGETS: Record<string, Record<string, { formants: number[] } | undefined>>;
  tokenizeIpa(text: string): Segment[];
  planSong(notes: SungNote[], options: { body: BodyMix; bpm: number; t0: number; vibrato: number }): { gestures: Gesture[] };
  restTip(jaw: number, tbX: number, tbY: number): { x: number; y: number };
}

export interface Wire {
  writeGestures(buf: ArrayBuffer, at: number, gestures: readonly Gesture[], max: number): number;
}

export interface Telemetry {
  TELE_HEADER: number;
  TELE_LABELS: number;
  telemetryLength(head: Float64Array): number;
  decodeTelemetry(block: Float64Array, labels: Uint8Array): { t: VoiceTelemetry; nPh: number; nOr: number };
}

export interface VoiceModel {
  frame(a: HumanArtic): HumanFrame;
}

export interface Analysis {
  VoiceModel: new (body: BodyMix, fs: number) => VoiceModel;
}

export interface Body {
  PRESETS: Record<"male", BodyMix>;
}

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

/** the 3D head (src/ui/render/anatomy3d.ts) */
export interface Head {
  drawing: Record<string, unknown>;
  readonly camera: { position: { set(x: number, y: number, z: number): unknown }; lookAt(v: Vec3): void };
  resize(w: number, h: number): void;
  poses(model: VoiceModel): { target: Vec3 };
  update(model: VoiceModel, f: HumanFrame, a: HumanArtic, tele: TelemetryMessage | null, show: { pressure: boolean; particles: boolean; grid: boolean; calipers: boolean }, dt: number): void;
  dispose(): void;
}

export interface Anatomy {
  Anatomy3D: { new (): Head; prototype: object };
}
