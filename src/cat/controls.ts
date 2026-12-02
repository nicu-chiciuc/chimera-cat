/**
 * The page's controls, each drawn as what it is: the two pages as tabs (links), the code as a link,
 * Play as the one round button, the colour as a two-way choice (radios) and the throat as a switch (a checkbox).
 * They read and write only the address (address.ts); the view follows the address.
 */
import { COLOR, THROAT, type Address, type Page } from "./address.ts";
import type { Look } from "./lines.ts";
import { V } from "../../vendor/chimera/ui/colors.ts";

const CSS = `
.cat-ui { position: absolute; left: 0; right: 0; z-index: 1; box-sizing: border-box; display: flex; align-items: center;
  font: 15px/1.25 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: #ececec; pointer-events: none;
  -webkit-tap-highlight-color: transparent; }
.cat-ui *, .cat-ui *::after { box-sizing: border-box; }
.cat-ui a, .cat-ui button, .cat-ui label { pointer-events: auto; }
.cat-top { top: 0; padding: 6px 10px 0; }
.cat-tabs { display: flex; gap: 4px; }
.cat-top a { display: flex; align-items: center; gap: 8px; min-height: 44px; padding: 0 12px; color: #a6a6a6; text-decoration: none;
  border-bottom: 2px solid transparent; }
.cat-top a:hover { color: #fff; }
.cat-code { margin-left: auto; }
.cat-code svg { display: block; width: 20px; height: 20px; }
.cat-tabs a[aria-current="page"] { color: #fff; border-bottom-color: #fff; font-weight: 600; }
.cat-bar { bottom: 0; flex-wrap: wrap; gap: 12px 28px; padding: 12px 16px 16px; }
.cat-song { display: flex; align-items: center; gap: 16px; flex: 1 1 240px; }
.cat-play { flex: none; display: grid; place-items: center; width: 56px; height: 56px; padding: 0; border: 0; border-radius: 50%;
  background: #f2f2f2; color: #000; cursor: pointer; }
.cat-play:hover { background: #fff; }
.cat-play svg { display: block; width: 24px; height: 24px; }
.cat-line { flex: 1; max-width: 360px; height: 4px; border-radius: 2px; background: rgba(255, 255, 255, 0.22); overflow: hidden; }
.cat-fill { height: 100%; background: #f2f2f2; transform-origin: left; transform: scaleX(0); }
.cat-settings { display: flex; flex-wrap: wrap; align-items: center; gap: 12px 20px; }
.cat-seg { display: flex; padding: 3px; border: 1px solid rgba(255, 255, 255, 0.3); border-radius: 999px; }
.cat-seg label { position: relative; display: flex; align-items: center; gap: 8px; min-height: 40px; padding: 0 16px 0 12px;
  border-radius: 999px; color: #b0b0b0; cursor: pointer; }
.cat-seg label:hover { color: #fff; }
.cat-seg label:has(:checked) { background: rgba(255, 255, 255, 0.18); color: #fff; }
.cat-swatch { flex: none; width: 14px; height: 14px; border-radius: 50%; }
.cat-ui input { position: absolute; width: 1px; height: 1px; margin: 0; opacity: 0; pointer-events: none; }
.cat-switch { position: relative; display: flex; align-items: center; gap: 10px; min-height: 44px; padding: 0 4px; border-radius: 8px; cursor: pointer; }
.cat-track { position: relative; flex: none; width: 42px; height: 24px; border-radius: 12px; background: #3a3a3a;
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.3); transition: background 0.15s; }
.cat-track::after { content: ""; position: absolute; top: 3px; left: 3px; width: 18px; height: 18px; border-radius: 50%;
  background: #c4c4c4; transition: transform 0.15s, background 0.15s; }
.cat-switch :checked + .cat-track { background: #f2f2f2; }
.cat-switch :checked + .cat-track::after { transform: translateX(18px); background: #111; }
.cat-top a:focus-visible, .cat-play:focus-visible, .cat-seg label:has(:focus-visible), .cat-switch:has(:focus-visible) {
  outline: 2px solid #fff; outline-offset: 3px; }
@media (prefers-reduced-motion: reduce) { .cat-track, .cat-track::after { transition: none; } }
`;

const PLAY = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.2v13.6L19 12z" fill="currentColor"/></svg>';
const STOP = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="1.5" fill="currentColor"/></svg>';
const CODE = "https://github.com/nicu-chiciuc/chimera-cat";
const MARK = '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8"/></svg>';
const PAGES: [Page, string][] = [["cat", "Cat"], ["video", "With the video"]];
const COLORS: [Look, string, string][] = [["brown", "Brown", "#c8703a"], ["blue", "Blue", V.blue]];

export interface Controls {
  show(singing: boolean): void;
  /** the song's progress, 0..1 */
  progress(f: number): void;
  /** the controls as the address has them */
  sync(): void;
  /** the room the top row and the bar take at the top and bottom of the box, with a little air (0 when hidden) */
  reserved(): { top: number; bottom: number };
  remove(): void;
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls: string, parent: HTMLElement | null, text = ""): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  parent?.append(e);
  return e;
}

/** pages: the tabs (when the video can be shown); play: the song (when there is a throat to sing); hidden: `bar=0` */
export function controls(box: HTMLElement, addr: Address, o: { pages: boolean; play: (() => void) | null; hidden: boolean }): Controls {
  if (!document.getElementById("cat-ui-css")) {
    const style = el("style", "", document.head, CSS);
    style.id = "cat-ui-css";
  }
  if (getComputedStyle(box).position === "static") box.style.position = "relative";

  const top = el("div", "cat-ui cat-top", null);
  const tabs = o.pages ? el("nav", "cat-tabs", top) : null;
  tabs?.setAttribute("aria-label", "Pages");
  const links = PAGES.map(([page, text]) => {
    const a = el("a", "", tabs, text);
    a.addEventListener("click", (e) => {
      if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      addr.go(page);
    });
    return { page, a };
  });

  const code = el("a", "cat-code", top);
  code.href = CODE;
  code.innerHTML = MARK;
  code.append("GitHub");

  const bar = el("div", "cat-ui cat-bar", null);
  const song = o.play ? el("div", "cat-song", bar) : null;
  const play = song ? el("button", "cat-play", song) : null;
  const fill = song ? el("div", "cat-fill", el("div", "cat-line", song)) : null;
  if (play && o.play) {
    play.type = "button";
    play.addEventListener("click", o.play);
  }
  const settings = el("div", "cat-settings", bar);
  const seg = el("div", "cat-seg", settings);
  seg.setAttribute("role", "radiogroup");
  seg.setAttribute("aria-label", "Colour");
  const radios = COLORS.map(([look, text, swatch]) => {
    const label = el("label", "", seg);
    const input = el("input", "", label);
    input.type = "radio";
    input.name = "cat-color";
    input.value = look;
    input.addEventListener("change", () => input.checked && addr.set(COLOR, look));
    el("span", "cat-swatch", label).style.background = swatch;
    label.append(text);
    return { look, input };
  });
  const throat = o.play ? el("label", "cat-switch", settings) : null;
  const throatBox = throat ? el("input", "", throat) : null;
  if (throat && throatBox) {
    throatBox.type = "checkbox";
    throatBox.setAttribute("role", "switch");
    throatBox.addEventListener("change", () => addr.set(THROAT, throatBox.checked));
    el("span", "cat-track", throat);
    throat.append("Throat");
  }

  for (const e of [top, bar]) {
    if (o.hidden) e.style.display = "none";
    box.append(e);
  }
  const ui: Controls = {
    show(singing) {
      if (!play) return;
      play.setAttribute("aria-label", singing ? "Stop" : "Play");
      play.innerHTML = singing ? STOP : PLAY;
      if (!singing) ui.progress(0);
    },
    progress(f) {
      if (fill) fill.style.transform = `scaleX(${Math.min(1, Math.max(0, f))})`;
    },
    sync() {
      for (const { page, a } of links) {
        a.href = addr.href(page);
        if (addr.page === page) a.setAttribute("aria-current", "page");
        else a.removeAttribute("aria-current");
      }
      const look = addr.get(COLOR);
      for (const r of radios) r.input.checked = r.look === look;
      if (throatBox) throatBox.checked = addr.get(THROAT);
    },
    reserved: () => {
      const air = (h: number) => (h ? h + 8 : 0);
      return { top: air(top.offsetHeight), bottom: air(bar.offsetHeight) };
    },
    remove() {
      top.remove();
      bar.remove();
    },
  };
  ui.sync();
  ui.show(false);
  return ui;
}
