/**
 * The throat's singing for the cat page: `src/cat/sing-track.generated.json`.
 *   bun tools/cattrace/sing_track.ts --chimera <checkout>   (after tools/cattrace/sing_audio.py; chimera.ts)
 *
 * Reads the sung score `sing_audio.py` heard in the video (`$CAT_DATA/work/sing/score.json`: each note's time,
 * pitch and syllable in IPA). Each phrase between rests goes to CHIMERA's own song planner
 * (`planSong`, as Sing plans a tune) at the time it was sung; then one engine instance runs the
 * whole plan through the audio thread's ABI, as the AudioWorklet does, and its telemetry is read
 * every frame: the articulators where the engine has moved them, its pitch and voicing, and the
 * glottis's opening. The sound it makes is thrown away: the page plays the video's own.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import type { Gesture, Segment, SungNote, Syllable } from "../../vendor/chimera/wasm/types.ts";
import { load, type Engine, type Harness, type Telemetry, type Wire } from "./chimera.ts";

const { initEngine, wasmModule }: Harness = await load("tests/harness.ts");
const { writeGestures }: Wire = await load("src/wasm/wire.ts");
const { TELE_HEADER, TELE_LABELS, decodeTelemetry, telemetryLength }: Telemetry = await load("src/worklet/telemetry.ts");
await initEngine();
const { planSong, tokenizeIpa, ARTIC_KEYS, VOWEL_TARGETS }: Engine = await load("src/wasm/engine.ts");

if (!process.env.CAT_DATA) throw new Error("sing: set CAT_DATA, the folder that holds work/sing/score.json");
const SCORE = resolve(process.env.CAT_DATA, "work/sing/score.json");
const OUT = resolve(import.meta.dir, "../../src/cat/sing-track.generated.json");
const FS = 48000, FPS = 30;
/** the body the cat's throat was drawn from (throat.ts: the male preset) */
const MALE = { female: 0, child: 0 };

interface Note {
  t0: number;
  t1: number;
  midi: number;
  onset: string[];
  nucleus: string;
  coda: string[];
  phraseEnd: boolean;
}

const isRecord = (x: unknown): x is Record<string, unknown> => typeof x === "object" && x !== null;
const isStrings = (x: unknown): x is string[] => Array.isArray(x) && x.every((s) => typeof s === "string");
function parseScore(x: unknown): { duration: number; notes: Note[] } {
  if (!isRecord(x) || typeof x.duration !== "number" || !Array.isArray(x.notes)) throw new Error(`sing: ${SCORE} is not a score`);
  const notes = x.notes.map((n, i): Note => {
    if (!isRecord(n) || typeof n.t0 !== "number" || typeof n.t1 !== "number" || typeof n.midi !== "number" || typeof n.nucleus !== "string" || !isStrings(n.onset) || !isStrings(n.coda) || typeof n.phraseEnd !== "boolean")
      throw new Error(`sing: note ${i} is malformed`);
    return { t0: n.t0, t1: n.t1, midi: n.midi, onset: n.onset, nucleus: n.nucleus, coda: n.coda, phraseEnd: n.phraseEnd };
  });
  return { duration: x.duration, notes };
}

/**
 * A singer's vowel on a high note: once the pitch passes the vowel's first formant the jaw opens
 * until the formant is above it again (formant tuning), so /u/ at 490 Hz is sung nearer /ɔ/. Each
 * series opens one vowel into the next with the same rounding; F1 from the engine's vowel table.
 */
const SERIES = [["u", "ʊ", "o", "ɔ", "ɑ"], ["i", "ɪ", "e", "ɛ", "æ"], ["ə", "ʌ", "a"], ["y", "ø", "œ"]];
const TUNE = 1.1;
const F1 = (v: string): number => VOWEL_TARGETS.male[v]?.formants[0] ?? 0;
function tuned(v: string, midi: number): string {
  const hz = 440 * 2 ** ((midi - 69) / 12);
  const s = SERIES.find((s) => s.includes(v));
  if (!s) return v;
  let k = s.indexOf(v);
  while (k + 1 < s.length && F1(s[k]) < TUNE * hz) k++;
  return s[k];
}

const segs = (ipa: string[]): Segment[] => ipa.flatMap((p) => tokenizeIpa(p));
function syllable(n: Note, phraseEnd: boolean): Syllable {
  const [nucleus] = tokenizeIpa(tuned(n.nucleus, n.midi));
  if (!nucleus) throw new Error(`sing: no vowel in ${n.nucleus}`);
  return { text: n.nucleus, onset: segs(n.onset), nucleus: { ...nucleus, stress: 1 }, coda: segs(n.coda), wordEnd: true, phraseEnd };
}

// ---- the plan: a planSong call for each phrase, at the time it was sung (one beat a second)
const score = parseScore(JSON.parse(readFileSync(SCORE, "utf8")));
const phrases: Note[][] = [[]];
for (const n of score.notes) {
  phrases[phrases.length - 1].push(n);
  if (n.phraseEnd) phrases.push([]);
}
const gestures: Gesture[] = [];
for (const p of phrases.filter((p) => p.length)) {
  const notes = p.map((n, k): SungNote => ({ midi: n.midi, beats: (k + 1 < p.length ? p[k + 1].t0 : n.t1) - n.t0, syl: syllable(n, k === p.length - 1) }));
  gestures.push(...planSong(notes, { body: MALE, bpm: 60, t0: p[0].t0, vibrato: 0 }).gestures);
}

// ---- one engine, as the worklet runs it
const ex = new WebAssembly.Instance(wasmModule, {}).exports;
const fn = (name: string) => {
  const f = ex[name];
  if (typeof f !== "function") throw new Error(`sing: the engine has no ${name}`);
  return (...a: number[]): number => Number(f(...a));
};
const buffer = () => {
  const m = ex.memory;
  if (!(m instanceof WebAssembly.Memory)) throw new Error("sing: the engine exports no memory");
  return m.buffer;
};
const h = fn("engine_new")(FS);
fn("engine_set_body")(h, MALE.female, MALE.child);
const MAX = 4000;
if (gestures.length > MAX) throw new Error(`sing: ${gestures.length} gestures, the engine takes ${MAX}`);
fn("engine_schedule")(h, writeGestures(buffer(), fn("engine_records")(h), gestures, MAX), 0, 1);

const frames = Math.ceil(score.duration * FPS);
const cols: number[][] = ARTIC_KEYS.map(() => []);
const f0: number[] = [], voicing: number[] = [], glottis: number[] = [];
const render = fn("engine_render"), tele = fn("engine_telemetry"), labels = fn("engine_tele_labels");
let done = 0;
for (let i = 0; i < frames; i++) {
  const want = Math.round((i / FPS) * FS);
  while (done < want) {
    const m = Math.min(128, want - done);
    render(h, m);
    done += m;
  }
  const p = tele(h);
  const block = new Float64Array(buffer(), p, telemetryLength(new Float64Array(buffer(), p, TELE_HEADER)));
  const { t } = decodeTelemetry(block, new Uint8Array(buffer(), labels(h), TELE_LABELS));
  ARTIC_KEYS.forEach((_, k) => cols[k].push(t.artic[k]));
  f0.push(t.voicing > 0.05 ? t.f0 : 0);
  voicing.push(t.voicing);
  glottis.push(t.glottalArea.reduce((a, b) => Math.max(a, b), 0));
}

const r = (d: number) => (v: number) => Math.round(v * 10 ** d) / 10 ** d;
const file = {
  version: 1,
  note: "Generated by tools/cattrace/sing_track.ts from the video's sung notes through CHIMERA's planSong and engine; never edit.",
  fps: FPS,
  frames,
  body: "male",
  artic: Object.fromEntries(ARTIC_KEYS.map((k, i) => [k, cols[i].map(r(3))])),
  f0: f0.map(r(1)),
  voicing: voicing.map(r(2)),
  glottis: glottis.map(r(3)),
};
const json = JSON.stringify(file);
writeFileSync(OUT, json + "\n");
const range = (a: number[]) => `${Math.min(...a).toFixed(2)}..${Math.max(...a).toFixed(2)}`;
console.log(`${OUT}: ${(json.length / 1024).toFixed(1)} KB, ${frames} frames at ${FPS} fps, ${phrases.filter((p) => p.length).length} phrases, ${gestures.length} gestures`);
console.log(ARTIC_KEYS.map((k, i) => `${k} ${range(cols[i])}`).join("; "));
console.log(`voiced frames ${voicing.filter((v) => v > 0.3).length}; glottis ${range(glottis)}`);
const opened = score.notes.filter((n) => tuned(n.nucleus, n.midi) !== n.nucleus).map((n) => `${n.nucleus}→${tuned(n.nucleus, n.midi)}`);
console.log(`vowels opened for high notes: ${opened.length} of ${score.notes.length} (${opened.join(" ")})`);
