/**
 * The cat viewer as one self-contained HTML file (script, lines and wireframe inlined, no requests),
 * to show inline in a chat frame: a 560 px box, full width, dark only inside the box.
 *   bun tools/cattrace/bundle.ts --out cat.html [--data placeholder | --data lines.json] [--wire wire.json] [--audio cat-audio.m4a] [--video cat-video.mp4]
 * Without --data: src/cat/cat-lines.json and src/cat/cat-wire.json, or the placeholder while the
 * lines are missing. --audio inlines the video's sound for Play as a data URI; without it Play is silent.
 * --video inlines the clip for the page with the video (`video=1`); without it there are no page tabs.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { parseCatLines, parseCatWire } from "../../src/cat/lines.ts";

const CAT = resolve(import.meta.dir, "../../src/cat");
const args = process.argv.slice(2);
const arg = (k: string) => {
  const i = args.indexOf(k);
  return i >= 0 ? args[i + 1] : undefined;
};
const out = arg("--out");
if (!out) throw new Error("usage: bun tools/cattrace/bundle.ts --out file.html [--data placeholder|file.json] [--wire file.json]");
const data = arg("--data");
const src =
  data === "placeholder" ? `${CAT}/placeholder-lines.json`
  : data ? resolve(data)
  : existsSync(`${CAT}/cat-lines.json`) ? `${CAT}/cat-lines.json`
  : `${CAT}/placeholder-lines.json`;

/** a JSON file, checked here so a bad file fails now, not in the reader's browser, ready for a script tag */
const inline = <T,>(path: string, parse: (x: unknown) => T): [string, T] => {
  const raw: unknown = JSON.parse(readFileSync(path, "utf8"));
  return [JSON.stringify(raw).replace(/</g, "\\u003c"), parse(raw)];
};
const [json, lines] = inline(src, parseCatLines);
const wireArg = arg("--wire");
const wireSrc = wireArg ? resolve(wireArg) : !data && existsSync(`${CAT}/cat-wire.json`) ? `${CAT}/cat-wire.json` : null;
const wire = wireSrc ? inline(wireSrc, parseCatWire) : null;
const audioArg = arg("--audio");
const MIME: Record<string, string> = { m4a: "audio/mp4", mp4: "audio/mp4", aac: "audio/aac", mp3: "audio/mpeg", ogg: "audio/ogg", opus: "audio/ogg", wav: "audio/wav" };
const audioType = audioArg ? MIME[audioArg.split(".").pop()?.toLowerCase() ?? ""] : undefined;
if (audioArg && !audioType) throw new Error(`--audio: unknown sound type ${audioArg}`);
const audio = audioArg ? `data:${audioType};base64,${readFileSync(resolve(audioArg)).toString("base64")}` : null;
const videoArg = arg("--video");
const video = videoArg ? `data:video/mp4;base64,${readFileSync(resolve(videoArg)).toString("base64")}` : null;

const built = await Bun.build({ entrypoints: [`${CAT}/embed.ts`], target: "browser", format: "iife", minify: true });
if (!built.success) {
  for (const m of built.logs) console.error(m);
  process.exit(1);
}
const js = (await built.outputs[0].text()).replace(/<\/script/gi, "<\\/script");

const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CHIMERA cat</title>
<link rel="icon" href="data:,">
<style>
  body { margin: 0; }
  #cat { box-sizing: border-box; width: 100%; height: 560px; padding: 16px; background: #000; border-radius: 12px; overflow: hidden; }
</style>
</head>
<body>
<div id="cat"></div>
<script id="cat-lines" type="application/json">${json}</script>
${wire ? `<script id="cat-wire" type="application/json">${wire[0]}</script>\n` : ""}${audio ? `<script id="cat-audio" type="text/plain">${audio}</script>\n` : ""}${video ? `<script id="cat-video" type="text/plain">${video}</script>\n` : ""}
<script>${js}</script>
</body>
</html>
`;
mkdirSync(dirname(resolve(out)), { recursive: true });
writeFileSync(out, html);
const n = lines.groups.reduce((s, g) => s + g.lines.length, 0);
const wireNote = wire ? `, wireframe of ${wire[1].groups.reduce((s, g) => s + g.lines.length, 0)} lines from ${wireSrc}` : ", no wireframe";
const audioNote = audio ? `, sound ${audio.length} bytes as a data URI from ${resolve(audioArg ?? "")}` : ", no sound";
const videoNote = video ? `, video ${video.length} bytes` : "";
console.log(`${resolve(out)}: ${Buffer.byteLength(html)} bytes, ${lines.groups.length} groups, ${n} lines from ${src}${wireNote}${audioNote}${videoNote}`);
