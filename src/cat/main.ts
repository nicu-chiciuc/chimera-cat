/**
 * index.html: the traced cat on CHIMERA's screen. Shows the wireframe in src/cat/cat-wire.json with
 * the traced features in src/cat/cat-lines.json, or the placeholder lines with `data=placeholder`
 * or while the cat's files are missing. URL parameters: `viewOpts` in lines.ts. SING plays
 * /cat-audio.m4a (public/); without it the throat sings silently. VIDEO shows /cat-video.mp4.
 */
import { parseCatLines, parseCatWire, viewOpts } from "./lines.ts";
import { mountCat } from "./view.ts";
import { parseThroat } from "./throat.ts";
import { parsePoses } from "./poses.ts";
import throatFile from "./throat.generated.json";
import posesFile from "./throat-poses.generated.json";
import motionFile from "./motion-track.generated.json";
import shapesFile from "./motion-shapes.generated.json";
import pawsFile from "./paws-track.generated.json";
import { parseMotion, parseShapes } from "./perform.ts";
import { parsePaws } from "./paws.ts";

const sources = import.meta.glob("./*-lines.json", { import: "default" });
const wires = import.meta.glob("./cat-wire.json", { import: "default" });
const PLACEHOLDER = "./placeholder-lines.json";
const want = new URLSearchParams(location.search).get("data") === "placeholder" ? PLACEHOLDER : "./cat-lines.json";
const load = sources[want] ?? sources[PLACEHOLDER];
if (!sources[want]) console.info(`cat: ${want} is not there yet, showing the placeholder`);
const loadWire = want === PLACEHOLDER ? undefined : wires["./cat-wire.json"];
const box = document.getElementById("cat");
if (!box || !load) throw new Error("cat: no #cat box or no lines");
const wire = loadWire ? parseCatWire(await loadWire()) : null;
// the throat is fitted to the traced cat, so it comes with the wireframe
const throat = wire ? parseThroat(throatFile, parsePoses(posesFile)) : null;
const perf = wire ? { motion: parseMotion(motionFile), shapes: parseShapes(shapesFile), paws: parsePaws(pawsFile, motionFile) } : null;
mountCat(box, parseCatLines(await load()), wire, throat, viewOpts(location.search), { audio: "/cat-audio.m4a", video: "/cat-video.mp4", perf, onDrawn: () => (window.__catReady = true) });
