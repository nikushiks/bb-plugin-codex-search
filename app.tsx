// Codex Search — frontend.
//
// bb's thread search is a mode of the quick palette and has no plugin slot,
// so an app-wide overlay watches for the palette's thread-search input and
// portals a "Codex" section between the input row and bb's own results.
// Portalling from the overlay keeps bb's React contexts (navigation, RPC).
import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { definePluginApp, experimental_Icon as Icon, useBbNavigate, useRpc } from "@get-bb/plugin-sdk/app";
import type { Hit, rpcContract } from "./server";

const cn = (...classes: (string | false | null | undefined)[]) => classes.filter(Boolean).join(" ");

const INPUT_SELECTOR = 'input[role="combobox"][aria-label="Search threads"]';
// The instant word pass runs almost on every keystroke; the model waits for a pause.
const QUICK_DEBOUNCE_MS = 60;
const DEBOUNCE_MS = 300;
const MIN_CHARS = 2;

interface Palette {
  input: HTMLInputElement;
  host: HTMLDivElement;
}

/** The element of the palette that holds the input row (the list's sibling). */
function headerOf(input: HTMLInputElement): HTMLElement | null {
  const list = document.getElementById(input.getAttribute("aria-controls") ?? "");
  let node: HTMLElement = input;
  if (list) {
    while (node.parentElement && !node.parentElement.contains(list)) node = node.parentElement;
    return node.parentElement ? node : input.parentElement;
  }
  return input.parentElement;
}

/**
 * Finds the thread-search input whenever the palette is open in Threads mode
 * and keeps our host element placed right after its input row. Only portals
 * added to <body> after load (dialogs, popovers) are observed, never the app
 * root, so streaming chat output does not wake this up.
 */
function usePalette(): { palette: Palette | null; query: string } {
  const [palette, setPalette] = useState<Palette | null>(null);
  const [query, setQuery] = useState("");
  const hostRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let frame = 0;
    let boundInput: HTMLInputElement | null = null;
    const onInput = () => setQuery(boundInput?.value ?? "");

    const check = () => {
      frame = 0;
      const input = document.querySelector<HTMLInputElement>(INPUT_SELECTOR);
      if (!input) {
        hostRef.current?.remove();
        if (boundInput) boundInput.removeEventListener("input", onInput);
        boundInput = null;
        setPalette(null);
        setQuery("");
        return;
      }
      if (!hostRef.current) {
        const host = document.createElement("div");
        host.dataset.codexSearch = "";
        // Radix decides "outside the dialog" by React tree, and our portal is
        // not in the dialog's tree: keep pointerdown from reaching the
        // document so a click here does not dismiss the palette.
        host.addEventListener("pointerdown", (e) => e.stopPropagation());
        hostRef.current = host;
      }
      const host = hostRef.current;
      const header = headerOf(input);
      if (header && host.previousElementSibling !== header) header.after(host);
      if (boundInput !== input) {
        boundInput?.removeEventListener("input", onInput);
        input.addEventListener("input", onInput);
        boundInput = input;
      }
      setQuery(input.value);
      setPalette((prev) => (prev?.input === input && prev.host === host ? prev : { input, host }));
    };
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(check);
    };

    const watched = new Map<Element, MutationObserver>();
    const watch = (node: Element) => {
      if (watched.has(node)) return;
      const observer = new MutationObserver(schedule);
      observer.observe(node, { childList: true, subtree: true });
      watched.set(node, observer);
    };
    const appRoots = new Set(Array.from(document.body.children));
    const bodyObserver = new MutationObserver((records) => {
      for (const record of records) {
        record.addedNodes.forEach((n) => {
          if (n instanceof Element && !appRoots.has(n) && n !== hostRef.current) watch(n);
        });
        record.removedNodes.forEach((n) => {
          if (n instanceof Element) {
            watched.get(n)?.disconnect();
            watched.delete(n);
          }
        });
      }
      schedule();
    });
    bodyObserver.observe(document.body, { childList: true });
    // A palette rendered somewhere else still shows up after a key or click.
    document.addEventListener("keydown", schedule, true);
    document.addEventListener("pointerup", schedule, true);
    schedule();

    return () => {
      if (frame) cancelAnimationFrame(frame);
      bodyObserver.disconnect();
      watched.forEach((o) => o.disconnect());
      document.removeEventListener("keydown", schedule, true);
      document.removeEventListener("pointerup", schedule, true);
      boundInput?.removeEventListener("input", onInput);
      hostRef.current?.remove();
      hostRef.current = null;
    };
  }, []);

  return { palette, query };
}

/** Closes the palette the way a click outside it would. */
function closePalette(input: HTMLInputElement) {
  document.body.dispatchEvent(
    new PointerEvent("pointerdown", { bubbles: true, cancelable: true, pointerType: "mouse", button: 0 }),
  );
  // Fallback: in Threads mode the first Escape returns to commands, the
  // second closes the palette.
  window.setTimeout(() => {
    if (!input.isConnected) return;
    const esc = () => new KeyboardEvent("keydown", { key: "Escape", code: "Escape", bubbles: true, cancelable: true });
    input.dispatchEvent(esc());
    window.setTimeout(() => document.activeElement?.dispatchEvent(esc()), 40);
  }, 60);
}

function ago(ms: number): string {
  const minutes = Math.max(0, Math.round((Date.now() - ms) / 60_000));
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.round(hours / 24);
  if (days < 60) return `${days}d ago`;
  return new Date(ms).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

type Status =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "refining" }
  | { kind: "done"; ms: number; cached: boolean }
  | { kind: "error"; message: string };

function CodexSection({ input, query }: { input: HTMLInputElement; query: string }) {
  const rpc = useRpc<typeof rpcContract>();
  const navigate = useBbNavigate();
  const [hits, setHits] = useState<Hit[]>([]);
  const [status, setStatus] = useState<Status>({ kind: "idle" });
  const [source, setSource] = useState("AI");
  const latest = useRef("");

  useEffect(() => {
    rpc.call("warm", null).then((res) => setSource(res.source), () => {});
  }, [rpc]);

  useEffect(() => {
    const q = query.trim();
    latest.current = q;
    if (q.length < MIN_CHARS) {
      setHits([]);
      setStatus({ kind: "idle" });
      return;
    }
    setStatus({ kind: "loading" });
    // Word matches show at once; the model's pick replaces them when it lands.
    let final = false;
    const quickTimer = window.setTimeout(() => {
      rpc.call("quick", { query: q }).then(
        (res) => {
          if (latest.current !== q || final || res.error) return;
          setSource(res.source);
          setHits(res.hits);
          if (res.cached) {
            final = true;
            setStatus({ kind: "done", ms: res.ms, cached: true });
          } else {
            setStatus({ kind: "refining" });
          }
        },
        () => {},
      );
    }, QUICK_DEBOUNCE_MS);
    const timer = window.setTimeout(() => {
      if (final) return;
      rpc.call("search", { query: q }).then(
        (res) => {
          if (latest.current !== q || res.error === "superseded") return;
          final = true;
          setSource(res.source);
          if (res.error) {
            // Keep the word matches on screen.
            setStatus({ kind: "error", message: res.error });
            return;
          }
          setHits(res.hits);
          setStatus({ kind: "done", ms: res.ms, cached: res.cached });
        },
        (err: unknown) => {
          if (latest.current !== q) return;
          setStatus({ kind: "error", message: err instanceof Error ? err.message : String(err) });
        },
      );
    }, DEBOUNCE_MS);
    return () => {
      window.clearTimeout(quickTimer);
      window.clearTimeout(timer);
    };
  }, [query, rpc]);

  const open = useCallback(
    (hit: Hit, split: boolean) => {
      closePalette(input);
      window.setTimeout(() => navigate.toThread(hit.id, split ? { split: true } : undefined), 0);
    },
    [input, navigate],
  );

  // ⌥1…⌥9 opens a Codex result (⌥⌘ opens it in a split). bb's own arrows and
  // Enter stay on bb's list.
  useEffect(() => {
    if (hits.length === 0) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (!e.altKey || e.shiftKey || e.ctrlKey) return;
      const match = /^Digit([1-9])$/.exec(e.code);
      const hit = match ? hits[Number(match[1]) - 1] : undefined;
      if (!hit) return;
      e.preventDefault();
      e.stopPropagation();
      open(hit, e.metaKey);
    };
    input.addEventListener("keydown", onKeyDown, true);
    return () => input.removeEventListener("keydown", onKeyDown, true);
  }, [hits, input, open]);

  if (status.kind === "idle") return null;

  const note =
    status.kind === "loading"
      ? "searching…"
      : status.kind === "refining"
        ? "refining…"
        : status.kind === "error"
          ? status.message
          : `${(status.ms / 1000).toFixed(1)} s${status.cached ? " · cached" : ""}`;

  return (
    <div className="border-b border-border/60 p-1">
      <div className="flex items-center gap-1.5 px-2 pb-1 pt-1.5 text-xs text-muted-foreground">
        <Icon name="Sparkles" className="size-3.5" aria-hidden />
        <span>{source}</span>
        <span
          className={cn("ml-auto truncate", status.kind === "error" && "text-destructive")}
          title={status.kind === "error" ? status.message : undefined}
        >
          {status.kind === "loading" || status.kind === "refining" ? (
            <Icon name="LoaderCircle" className="mr-1 inline-block size-3 animate-spin align-[-2px]" aria-hidden />
          ) : null}
          {note}
        </span>
      </div>
      {status.kind === "done" && hits.length === 0 ? (
        <div className="px-2 pb-1.5 text-xs text-muted-foreground">No matches</div>
      ) : null}
      <div className={cn(status.kind === "loading" && "opacity-60")}>
        {hits.map((hit, i) => (
          <div
            key={hit.id}
            role="button"
            tabIndex={-1}
            title={`Open (⌥${i + 1}); ⌘-click opens in a split`}
            className="flex min-h-11 min-w-0 cursor-pointer select-none items-center gap-3 rounded-md px-2 py-1.5 text-left text-sm hover:bg-state-hover hover:text-foreground"
            onMouseDown={(e) => e.preventDefault()}
            onClick={(e) => open(hit, e.metaKey || e.ctrlKey)}
          >
            <span className="min-w-0 flex-1">
              <span className="block truncate leading-5">{hit.title}</span>
              <span className="block truncate text-xs leading-4 text-muted-foreground">
                {hit.project ? (
                  <>
                    <Icon name="Folder" className="mr-1 inline-block size-3.5 align-text-bottom" aria-hidden />
                    {hit.project} ·{" "}
                  </>
                ) : null}
                {hit.archived ? "archived · " : ""}
                {ago(hit.updatedAt)}
              </span>
            </span>
            <kbd className="shrink-0 rounded border border-border/70 px-1 font-sans text-[11px] text-muted-foreground">
              ⌥{i + 1}
            </kbd>
          </div>
        ))}
      </div>
    </div>
  );
}

function CodexSearchOverlay() {
  const { palette, query } = usePalette();
  if (!palette) return null;
  return createPortal(<CodexSection input={palette.input} query={query} />, palette.host);
}

export default definePluginApp((app) => {
  app.slots.experimental_appOverlay({ id: "codex-thread-search", component: CodexSearchOverlay });
});
