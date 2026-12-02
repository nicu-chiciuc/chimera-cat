/**
 * The single-file build's entry (tools/cattrace/bundle.ts): the lines and the wireframe come inlined
 * in <script id="cat-lines"> and <script id="cat-wire"> (JSON), the video's sound in
 * <script id="cat-audio"> and the video in <script id="cat-video"> (data URIs), and the cat fills the #cat box.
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

const box = document.getElementById("cat");
const json = document.getElementById("cat-lines")?.textContent;
if (!box || !json) throw new Error("cat: no #cat box or no inlined lines");
const wireJson = document.getElementById("cat-wire")?.textContent;
const wire = wireJson ? parseCatWire(JSON.parse(wireJson)) : null;
const audio = document.getElementById("cat-audio")?.textContent?.trim() || null;
const video = document.getElementById("cat-video")?.textContent?.trim() || null;
const throat = wire ? parseThroat(throatFile, parsePoses(posesFile)) : null;
const perf = wire ? { motion: parseMotion(motionFile), shapes: parseShapes(shapesFile), paws: parsePaws(pawsFile, motionFile) } : null;
mountCat(box, parseCatLines(JSON.parse(json)), wire, throat, viewOpts(location.search), { touchScroll: true, audio, video, perf, onDrawn: () => (window.__catReady = true) });
