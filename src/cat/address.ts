/**
 * The address is the page's state: which page is shown, and the options the controls set. Each
 * option is one entry below; a default is never written, so the plain address is the default
 * state. Option changes replace the address, page changes push a new one, and parameters the page
 * does not own (the tools' `yaw`, `still`, `song`, …) are kept as they are written.
 */
import type { Look } from "./lines.ts";

export type Page = "cat" | "video";

/** where the page lives in the address, given by the entry file: the path on the site, a parameter in the single file */
export interface Routes {
  page(url: URL): Page;
  /** the same address on another page */
  to(url: URL, page: Page): URL;
}

export interface Option<T> {
  key: string;
  fallback: T;
  /** undefined for a value it does not know */
  parse(s: string): T | undefined;
  format(v: T): string;
}

export const COLOR: Option<Look> = {
  key: "color",
  fallback: "brown",
  parse: (s) => (s === "brown" || s === "blue" ? s : undefined),
  format: (v) => v,
};

export const THROAT: Option<boolean> = {
  key: "throat",
  fallback: true,
  parse: (s) => (s === "0" ? false : s === "1" ? true : undefined),
  format: (v) => (v ? "1" : "0"),
};

const keyOf = (part: string) => new URLSearchParams(part).keys().next().value;

/** `search` with `key` set to `value` (null: removed), every other parameter left as written */
export function withParam(search: string, key: string, value: string | null): string {
  const pair = value === null ? null : `${encodeURIComponent(key)}=${encodeURIComponent(value)}`;
  let done = false;
  const parts: string[] = [];
  for (const part of search.replace(/^\?/, "").split("&")) {
    if (!part) continue;
    if (keyOf(part) !== key) parts.push(part);
    else if (!done) {
      done = true;
      if (pair) parts.push(pair);
    }
  }
  if (pair && !done) parts.push(pair);
  return parts.length ? `?${parts.join("&")}` : "";
}

export interface Address {
  readonly page: Page;
  get<T>(o: Option<T>): T;
  set<T>(o: Option<T>, v: T): void;
  /** the link to a page, with the options as they are now */
  href(page: Page): string;
  go(page: Page): void;
  /** after every change: set, go, and Back or Forward */
  onChange(f: () => void): void;
  dispose(): void;
}

export function address(routes: Routes): Address {
  let url = new URL(location.href);
  const subs: (() => void)[] = [];
  const changed = () => subs.forEach((f) => f());
  const commit = (next: URL, push: boolean) => {
    url = next;
    try {
      if (push) history.pushState(null, "", next.href);
      else history.replaceState(null, "", next.href);
    } catch {
      // a frame whose address can't change: the state stays here
    }
    changed();
  };
  const popped = () => {
    url = new URL(location.href);
    changed();
  };
  addEventListener("popstate", popped);
  return {
    get page() {
      return routes.page(url);
    },
    get<T>(o: Option<T>) {
      const v = url.searchParams.get(o.key);
      return (v === null ? undefined : o.parse(v)) ?? o.fallback;
    },
    set<T>(o: Option<T>, v: T) {
      const s = o.format(v);
      const next = new URL(url);
      next.search = withParam(url.search, o.key, s === o.format(o.fallback) ? null : s);
      if (next.href !== url.href) commit(next, false);
    },
    href: (page) => routes.to(url, page).href,
    go(page) {
      if (page !== routes.page(url)) commit(routes.to(url, page), true);
    },
    onChange: (f) => void subs.push(f),
    dispose: () => removeEventListener("popstate", popped),
  };
}
