// Codex Search — backend.
//
// Keeps a compact catalog of every thread (title, first-prompt snippet,
// project, last activity) and asks a fast model which threads match a
// free-form query. Two providers:
// - Codex: the ChatGPT Codex endpoint with the Account Pooler's Codex OAuth
//   credential, so no extra key is needed and a `codex exec` start-up
//   (about 9 s) is avoided.
// - OpenCode Go: the subscription's OpenAI-compatible endpoint with an
//   OpenCode API key (DeepSeek V4.1 Flash by default, reasoning off).
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import { defineRpcContract, type BbPluginApi } from "@get-bb/plugin-sdk";
import { z } from "zod";

const CODEX_RESPONSES_URL = "https://chatgpt.com/backend-api/codex/responses";
const OPENCODE_GO_CHAT_URL = "https://opencode.ai/inference/go/openai/v1/chat/completions";
const CATALOG_TTL_MS = 60_000;
const RESULT_CACHE_TTL_MS = 10 * 60_000;
const RESULT_CACHE_MAX = 200;
const MODEL_TIMEOUT_MS = 20_000;

const hitSchema = z.object({
  id: z.string(),
  title: z.string(),
  project: z.string().nullable(),
  archived: z.boolean(),
  updatedAt: z.number(),
});
export type Hit = z.infer<typeof hitSchema>;

const searchOutputSchema = z.object({
  query: z.string(),
  hits: z.array(hitSchema),
  ms: z.number(),
  cached: z.boolean(),
  source: z.string(),
  error: z.string().nullable(),
  timings: z.record(z.string(), z.union([z.number(), z.string()])).optional(),
});
export type SearchOutput = z.infer<typeof searchOutputSchema>;

export const rpcContract = defineRpcContract({
  quick: {
    input: z.object({ query: z.string().max(300) }),
    output: searchOutputSchema,
  },
  search: {
    input: z.object({ query: z.string().max(300) }),
    output: searchOutputSchema,
  },
  warm: {
    input: z.null(),
    output: z.object({ threads: z.number(), source: z.string() }),
  },
});

const poolAccountSchema = z
  .object({
    id: z.string(),
    provider: z.string(),
    kind: z.string(),
    enabled: z.boolean(),
    priority: z.number(),
    status: z.string(),
    codexAccountId: z.string().optional(),
  })
  .passthrough();
type PoolAccount = z.infer<typeof poolAccountSchema>;

const secretSchema = z
  .object({
    kind: z.literal("oauth"),
    accessToken: z.string().min(1),
    expiresAt: z.number().nullable(),
    idToken: z.string().optional(),
  })
  .passthrough();

interface CatalogRow {
  id: string;
  title: string;
  /** The first words of the first prompt, "" when the title already starts with them. */
  firstPrompt: string;
  project: string | null;
  archived: boolean;
  updatedAt: number;
  /** Lowercase words of the title and the first prompt, for the instant word match. */
  words: string[];
}

interface Catalog {
  rows: CatalogRow[];
  text: string;
  builtAt: number;
}

const INSTRUCTIONS = [
  "You are the search box of an agent IDE. Find the user's chat threads.",
  "The first message is a catalog, one thread per line: n|title|first words of the first prompt|project|date started|archived (only when archived). Titles are short and often name a different part of the work than the one the user remembers.",
  "The next message is what the user typed. It may be vague, partial, misspelled, glued together, mixed Russian and English, or describe the topic in other words than the title. It may also be typed in the wrong keyboard layout, so the same keys in the other layout are given too; use whichever reading makes sense.",
  "Under the query comes a word search of the threads' message text: which query words (cut to their stem, or split into pieces when glued) were found, and the threads where they occur with a snippet. A thread where several query words meet, or whose snippet is about the query's topic, is strong evidence even when its title says nothing. A single common word in a snippet about something else is a chance hit.",
  "Match by meaning. Return the threads that fit the query's main topic, best first; partial matches on the main topic are fine, unrelated threads are not, so never pad the list. When several fit equally, prefer the more recently active one.",
  "Reply with only the thread numbers, best first, comma-separated, or the word none when no thread fits.",
].join("\n");

const CANDIDATE_INSTRUCTIONS = [
  "You are the search box of an agent IDE. Find the user's chat threads.",
  "The message has what the user typed, then the candidate threads a word search found in titles and message text, one per line: n|title|first words of the first prompt|project|last active|archived|query words found|snippet.",
  "The query may be vague, partial, misspelled, glued together, mixed Russian and English, or typed in the wrong keyboard layout (the same keys in the other layout are given too). Titles are short and often name a different part of the work than the one the user remembers, so read the snippets.",
  "A thread where several query words meet, or whose snippet is about the query's topic, fits even when its title says nothing. A single common word in a snippet about something else is a chance hit.",
  "Return the candidates that fit the query's main topic, best first; never pad the list. When several fit equally, prefer the more recently active one.",
  "Reply with only the candidate numbers, best first, comma-separated, or the word none when no candidate fits.",
].join("\n");

const SEARCH_LIMIT_PER_GROUP = 50;
const RANKING_TTL_MS = 60_000;
const TEXT_SEARCH_TIMEOUT_MS = 5_000;
const WORD_CACHE_MAX = 500;
/** A query word found in a thread's title or first prompt weighs this many times more. */
const TITLE_BOOST = 3;
/** Instant results keep threads scoring at least this share of the best one. */
const INSTANT_MIN_SHARE = 0.5;
/** The model ranks only the candidates when the best one holds this share of the query's word weight. */
const FAST_PASS_COVERAGE = 0.6;
const MAX_WORDS = 8;
const MAX_PIECES = 12;
const MAX_CANDIDATES = 30;
const SNIPPET_CHARS = 160;

const STOP_WORDS = new Set([
  "the", "and", "for", "with", "about", "from", "that", "this", "where", "what", "thread", "chat",
  "про", "что", "как", "где", "это", "там", "тот", "эту", "этот", "мы", "был", "была", "были", "тред", "треда", "чат", "который", "которая",
]);

/** A word cut to its stem, so bb's word-prefix search also finds its other endings. */
export function stem(word: string): string {
  if (/[а-яё]/.test(word)) {
    const cut = word.replace(/[аеёиоуыэюяйь]{1,2}$/, "");
    return cut.length >= 3 ? cut : word;
  }
  if (word.length >= 5 && /[^s]s$/.test(word)) return word.slice(0, -1);
  return word;
}

/** The query's words worth a text search: letters or digits, 3+ long, no stop words, unique. */
export function queryWords(text: string): string[] {
  const out: string[] = [];
  for (const word of text.toLowerCase().split(/[^\p{L}\p{N}]+/u)) {
    if (word.length < 3 || STOP_WORDS.has(word)) continue;
    if (!out.includes(word)) out.push(word);
  }
  return out;
}

/** Ways to read a glued word as two words ("agentisland" -> agent + island); both pieces 4+ long. */
export function splits(word: string): [string, string][] {
  const out: [string, string][] = [];
  for (let i = 4; i <= word.length - 4; i++) out.push([word.slice(0, i), word.slice(i)]);
  return out;
}

// The same physical keys on a US QWERTY and a Russian ЙЦУКЕН keyboard.
const LATIN_KEYS = "qwertyuiop[]asdfghjkl;'zxcvbnm,.`";
const CYRILLIC_KEYS = "йцукенгшщзхъфывапролджэячсмитьбюё";
const toCyrillic = new Map([...LATIN_KEYS].map((c, i) => [c, CYRILLIC_KEYS[i]!]));
const toLatin = new Map([...CYRILLIC_KEYS].map((c, i) => [c, LATIN_KEYS[i]!]));

/** The query as if typed with the other keyboard layout, or null when that changes nothing. */
export function otherLayout(query: string): string | null {
  const lower = query.toLowerCase();
  const cyrillic = (lower.match(/[а-яё]/g) ?? []).length;
  const latin = (lower.match(/[a-z]/g) ?? []).length;
  if (cyrillic + latin === 0) return null;
  const map = cyrillic >= latin ? toLatin : toCyrillic;
  const converted = [...lower].map((c) => map.get(c) ?? c).join("");
  return converted === lower ? null : converted;
}

function clean(text: string | null | undefined, max: number): string {
  if (!text) return "";
  const flat = text.replace(/[\s|]+/g, " ").trim();
  return flat.length > max ? `${flat.slice(0, max - 1)}…` : flat;
}

function day(ms: number): string {
  return Number.isFinite(ms) ? new Date(ms).toISOString().slice(0, 10) : "";
}

function normalizeQuery(query: string): string {
  return query.replace(/\s+/g, " ").trim().toLowerCase();
}

function chatgptAccountId(idToken: string | undefined): string | null {
  if (!idToken) return null;
  try {
    const payload = JSON.parse(Buffer.from(idToken.split(".")[1] ?? "", "base64url").toString("utf8"));
    const id = payload?.["https://api.openai.com/auth"]?.chatgpt_account_id;
    return typeof id === "string" && id.length > 0 ? id : null;
  } catch {
    return null;
  }
}

/** Parses the Codex SSE stream into the final output text. */
async function readOutputText(res: Response): Promise<string> {
  const raw = await res.text();
  let text = "";
  let completedText: string | null = null;
  for (const line of raw.split("\n")) {
    if (!line.startsWith("data:")) continue;
    const data = line.slice(5).trim();
    if (data === "" || data === "[DONE]") continue;
    let event: { type?: string; delta?: string; response?: { output?: unknown[]; error?: { message?: string } } };
    try {
      event = JSON.parse(data);
    } catch {
      continue;
    }
    if (event.type === "response.output_text.delta" && typeof event.delta === "string") text += event.delta;
    if (event.type === "response.failed" || event.type === "error") {
      throw new Error(event.response?.error?.message ?? "Codex request failed");
    }
    if (event.type === "response.completed" && Array.isArray(event.response?.output)) {
      const parts: string[] = [];
      for (const item of event.response.output as { content?: { type?: string; text?: string }[] }[]) {
        for (const c of item.content ?? []) if (c.type === "output_text" && typeof c.text === "string") parts.push(c.text);
      }
      if (parts.length > 0) completedText = parts.join("");
    }
  }
  return completedText ?? text;
}

class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export default async function plugin(bb: BbPluginApi) {
  const settings = bb.settings.define({
    provider: {
      type: "select",
      label: "Model provider",
      description:
        "Codex uses the Codex account in Account Pooler, no key needed. OpenCode Go uses your OpenCode Go subscription and API key.",
      options: ["codex", "opencode-go"],
      experimental_optionLabels: { codex: "Codex (Account Pooler)", "opencode-go": "OpenCode Go" },
      default: "codex",
    },
    codexModel: {
      type: "string",
      label: "Codex model",
      description: "A fast model from your Codex plan. gpt-5.6-luna answers in about 2 seconds.",
      default: "gpt-5.6-luna",
    },
    codexEffort: {
      type: "select",
      label: "Codex reasoning effort",
      description: "none is fastest; low is a little smarter and 2-3 times slower.",
      options: ["none", "low", "medium"],
      default: "none",
    },
    opencodeModel: {
      type: "string",
      label: "OpenCode Go model",
      description: "A model id from the OpenCode Go list. deepseek-v4.1-flash answers in about 1 second once its cache is warm.",
      default: "deepseek-v4.1-flash",
    },
    opencodeApiKey: {
      type: "string",
      label: "OpenCode API key",
      description:
        "Leave empty to use OPENCODE_API_KEY or the opencode-go key that the opencode CLI saved in ~/.local/share/opencode/auth.json.",
      secret: true,
    },
    maxResults: {
      type: "number",
      label: "Results to show",
      default: 6,
    },
  });
  const config = await settings.get();
  const provider = config.provider === "opencode-go" ? "opencode-go" : "codex";
  const codexModel = config.codexModel.trim() || "gpt-5.6-luna";
  const codexEffort = config.codexEffort;
  const opencodeModel = config.opencodeModel.trim() || "deepseek-v4.1-flash";
  const maxResults = Math.min(9, Math.max(1, Math.round(config.maxResults)));
  const providerLabel = provider === "codex" ? "Codex" : "OpenCode Go";

  // ---- catalog ----------------------------------------------------------

  let catalog: Catalog | null = null;
  let building: Promise<Catalog> | null = null;

  async function listAll(archived: boolean): Promise<Awaited<ReturnType<typeof bb.sdk.threads.list>>> {
    const pageSize = 200;
    const rows: Awaited<ReturnType<typeof bb.sdk.threads.list>> = [];
    for (let offset = 0; offset < 20_000; offset += pageSize) {
      const page = await bb.sdk.threads.list({ archived, limit: pageSize, offset });
      rows.push(...page);
      if (page.length < pageSize) break;
    }
    return rows;
  }

  async function buildCatalog(): Promise<Catalog> {
    const [projects, active, archived] = await Promise.all([
      bb.sdk.projects.list({ includePersonal: true }),
      listAll(false),
      listAll(true),
    ]);
    const projectNames = new Map<string, string>();
    for (const p of projects as { id: string; name?: string | null }[]) projectNames.set(p.id, p.name ?? "");

    const seen = new Map<string, (typeof active)[number]>();
    for (const t of [...active, ...archived]) if (t.deletedAt == null) seen.set(t.id, t);

    // Oldest first: new threads append at the end, so the catalog prefix
    // stays stable between searches and the model's prompt cache can hit.
    const threads = [...seen.values()].sort((a, b) => a.createdAt - b.createdAt);
    const rows: CatalogRow[] = [];
    const lines: string[] = [];
    for (const t of threads) {
      const title = clean(t.title, 90);
      const firstPrompt = clean(t.titleFallback, 60);
      const shownTitle = title || firstPrompt || "Untitled";
      const project = projectNames.get(t.projectId) || null;
      const snippet = firstPrompt && !shownTitle.includes(firstPrompt.slice(0, 20)) ? firstPrompt : "";
      const words = [...new Set(`${t.title ?? ""} ${t.titleFallback ?? ""}`.toLowerCase().split(/[^\p{L}\p{N}]+/u).filter(Boolean))];
      rows.push({ id: t.id, title: shownTitle, firstPrompt: snippet, project, archived: t.archivedAt != null, updatedAt: t.updatedAt, words });
      // The start date, not the last activity: it never changes, so the
      // catalog prefix stays byte-stable and the provider's cache keeps hitting.
      lines.push(
        [rows.length, shownTitle, snippet, project ?? "", day(t.createdAt)].join("|") + (t.archivedAt != null ? "|archived" : ""),
      );
    }
    return { rows, text: `Catalog (${rows.length} threads):\n${lines.join("\n")}`, builtAt: Date.now() };
  }

  /** Fresh catalog when stale; a stale one is served while a rebuild runs. */
  async function getCatalog(): Promise<Catalog> {
    const fresh = catalog !== null && Date.now() - catalog.builtAt < CATALOG_TTL_MS;
    if (fresh && catalog) return catalog;
    if (!building) {
      building = buildCatalog()
        .then((next) => {
          catalog = next;
          return next;
        })
        .finally(() => {
          building = null;
        });
    }
    if (catalog) {
      building.catch((err) => bb.log.warn(`catalog rebuild failed: ${String(err)}`));
      return catalog;
    }
    return building;
  }

  // ---- Codex credentials from the Account Pooler -----------------------

  const poolRpc = <T>(method: string, input: unknown, outputSchema: z.ZodType<T>) =>
    bb.sdk.plugins.callRpc({ pluginId: "account-pool", method, input: input as never, outputSchema });

  async function codexAccounts(): Promise<PoolAccount[]> {
    const accounts = await poolRpc("account.list", null, z.array(poolAccountSchema));
    return accounts
      .filter((a) => a.provider === "codex" && a.kind === "oauth" && a.enabled && a.status !== "error")
      .sort((a, b) => a.priority - b.priority);
  }

  async function readSecret(accountId: string) {
    const file = `account-${accountId}.json`;
    const dirs = ["files", "secrets"].map((d) =>
      path.join(bb.server.experimental_dataDir, "plugins", "account-pool", d, "accounts", file),
    );
    let lastErr: unknown = null;
    for (const p of dirs) {
      try {
        return secretSchema.parse(JSON.parse(await readFile(p, "utf8")));
      } catch (err) {
        lastErr = err;
        if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") throw err;
      }
    }
    throw lastErr ?? new Error("Codex credential not found");
  }

  async function credential(account: PoolAccount) {
    let secret = await readSecret(account.id);
    if (secret.expiresAt === null || secret.expiresAt < Date.now() + 60_000) {
      // The pool refreshes an expiring OAuth token as part of a usage refresh.
      await poolRpc("account.refreshUsage", { accountId: account.id }, z.unknown());
      secret = await readSecret(account.id);
      if (secret.expiresAt !== null && secret.expiresAt <= Date.now()) throw new Error("Codex token expired");
    }
    const chatgptId = account.codexAccountId ?? chatgptAccountId(secret.idToken);
    if (!chatgptId) throw new Error("Codex account has no ChatGPT account id");
    return { accessToken: secret.accessToken, chatgptId };
  }

  // ---- word search: bb's index of message text plus the catalog ---------

  type SearchResponse = Awaited<ReturnType<typeof bb.sdk.threads.search>>;
  interface WordHits {
    total: number;
    snippets: Map<string, string>; // thread id -> matched message snippet, "" when only the title matched
    inTitle: Set<string>;
  }
  interface Candidate {
    id: string;
    score: number;
    words: string[];
    snippets: string[];
  }
  interface Ranking {
    candidates: Candidate[];
    /** Share of the query's word weight that the best candidate holds, 0..1. */
    coverage: number;
    summary: string;
  }

  async function wordHits(cat: Catalog, word: string, signal: AbortSignal): Promise<WordHits> {
    const snippets = new Map<string, string>();
    const inTitle = new Set<string>();
    let total = 0;
    try {
      const res: SearchResponse = await bb.sdk.threads.search({ query: word, limitPerGroup: String(SEARCH_LIMIT_PER_GROUP), signal });
      total = res.active.total + res.archived.total;
      for (const r of [...res.active.results, ...res.archived.results]) {
        const body = r.matches.find((m) => m.sourceKind !== "title" && m.sourceKind !== "title_fallback");
        snippets.set(r.thread.id, body ? clean(body.text, SNIPPET_CHARS) : "");
        if (r.matches.some((m) => m.sourceKind === "title" || m.sourceKind === "title_fallback")) inTitle.add(r.thread.id);
      }
    } catch (err) {
      if (signal.aborted) throw err;
      bb.log.warn(`text search for "${word}" failed: ${String(err)}`);
    }
    // bb returns at most 50 threads per group; the catalog adds every title hit.
    for (const r of cat.rows) {
      if (!r.words.some((w) => w.startsWith(word))) continue;
      inTitle.add(r.id);
      if (!snippets.has(r.id)) snippets.set(r.id, "");
    }
    return { total: Math.max(total, snippets.size), snippets, inTitle };
  }

  // Each word's hits for a minute: while the user types, only the word being
  // typed is searched again.
  const wordCache = new Map<string, { at: number; promise: Promise<WordHits> }>();
  function cachedWordHits(cat: Catalog, word: string): Promise<WordHits> {
    const hit = wordCache.get(word);
    if (hit && Date.now() - hit.at < RANKING_TTL_MS) return hit.promise;
    const promise = wordHits(cat, word, AbortSignal.timeout(TEXT_SEARCH_TIMEOUT_MS));
    wordCache.set(word, { at: Date.now(), promise });
    promise.catch(() => {
      if (wordCache.get(word)?.promise === promise) wordCache.delete(word);
    });
    if (wordCache.size > WORD_CACHE_MAX) wordCache.delete(wordCache.keys().next().value!);
    return promise;
  }

  /** Ranks threads by the query's words they hold: whole or by stem, glued words split in two, the other keyboard layout. */
  async function rank(cat: Catalog, query: string): Promise<Ranking> {
    const own = queryWords(query).slice(0, MAX_WORDS);
    if (own.length === 0) return { candidates: [], coverage: 0, summary: "" };
    const hits = new Map<string, WordHits>();
    const search = (w: string) => cachedWordHits(cat, w).then((h) => void hits.set(w, h));
    // The whole word and its stem: the stem finds other endings, the whole
    // word is rarer and so weighs more.
    const withStems = (ws: string[]) => [...new Set(ws.flatMap((w) => [w, stem(w)]))].filter((w) => !hits.has(w));
    await Promise.all(withStems(own).map(search));

    // Only when a word is found nowhere, or only in a thread or two (such as
    // the one where the user asked about it), try the other keyboard layout
    // and, for a long word, two words glued together (a split counts only
    // when both pieces are found).
    const weak = (w: string) => hits.get(w)!.total <= 2 && hits.get(stem(w))!.total <= 2;
    const swapped = own.some(weak) ? otherLayout(query) : null;
    const swappedOnly = (swapped ? queryWords(swapped) : []).filter((w) => !own.includes(w)).slice(0, MAX_WORDS);
    const glued = own.filter((w) => w.length >= 8 && weak(w));
    const gluedSplits = glued.map((word) => ({ word, splits: splits(word) }));
    const pieces = [...new Set(gluedSplits.flatMap((g) => g.splits.flat()))].filter((p) => !hits.has(p)).slice(0, MAX_PIECES);
    await Promise.all([...withStems(swappedOnly), ...pieces].map(search));
    const words = [...own, ...swappedOnly];
    const stems = [...new Set(words.map(stem))].filter((st) => !words.includes(st));
    const terms = [...new Set([...words, ...stems])].filter((w) => hits.get(w)!.total > 0);
    const readings = new Map<string, [string, string][]>();
    for (const g of gluedSplits) {
      const good = g.splits.filter(([a, b]) => (hits.get(a)?.total ?? 0) > 0 && (hits.get(b)?.total ?? 0) > 0);
      if (good.length) readings.set(g.word, good);
      for (const p of good.flat()) if (!terms.includes(p)) terms.push(p);
    }

    // Rarer words weigh more, and a word in the title weighs TITLE_BOOST
    // times as much. Each query word counts once: as itself, or as the two
    // pieces of a glued word, whichever the thread holds and weighs more.
    const weightOf = (w: string) => Math.log(1 + cat.rows.length / (1 + (hits.get(w)?.total ?? 0)));
    terms.sort((a, b) => weightOf(b) - weightOf(a));
    const holds = (id: string, t: string) => hits.get(t)?.snippets.has(id) ?? false;
    const boost = (id: string, t: string) => (hits.get(t)?.inTitle.has(id) ? TITLE_BOOST : 1);
    const alternatives = (w: string): string[][] => [[w], ...(stem(w) !== w ? [[stem(w)]] : []), ...(readings.get(w) ?? [])];
    const sum = (xs: number[]) => xs.reduce((s, x) => s + x, 0);
    const slotMax = (w: string) => Math.max(...alternatives(w).map((alt) => sum(alt.map(weightOf))));
    const slotScore = (id: string, w: string, boosted: boolean) =>
      Math.max(
        0,
        ...alternatives(w)
          .filter((alt) => alt.every((t) => holds(id, t)))
          .map((alt) => sum(alt.map((t) => weightOf(t) * (boosted ? boost(id, t) : 1)))),
      );
    // The query was typed either in the right layout or in the other one.
    const sets = [own, swappedOnly].filter((set) => set.length > 0);
    const setMax = sets.map((set) => sum(set.map(slotMax)));

    const rowOf = new Map(cat.rows.map((r, i) => [r.id, i]));
    const ids = new Set(terms.flatMap((t) => [...hits.get(t)!.snippets.keys()]).filter((id) => rowOf.has(id)));
    const scored: (Candidate & { coverage: number })[] = [];
    for (const id of ids) {
      const score = Math.max(...sets.map((set) => sum(set.map((w) => slotScore(id, w, true)))));
      if (score <= 0) continue;
      const coverage = Math.max(...sets.map((set, i) => (setMax[i]! > 0 ? sum(set.map((w) => slotScore(id, w, false))) / setMax[i]! : 0)));
      const held = terms.filter((t) => holds(id, t));
      const snippets = [...new Set(held.map((t) => hits.get(t)!.snippets.get(id) ?? "").filter(Boolean))].slice(0, 2);
      scored.push({ id, score, words: held, snippets, coverage });
    }
    const updated = (id: string) => cat.rows[rowOf.get(id)!]!.updatedAt;
    const top = scored.sort((a, b) => b.score - a.score || updated(b.id) - updated(a.id)).slice(0, MAX_CANDIDATES);
    const candidates: Candidate[] = top.map(({ coverage: _, ...c }) => c);
    // How much of the query (by word weight) one thread holds. Low coverage
    // means the query names its topic in other words than the threads use.
    const coverage = Math.max(0, ...top.map((c) => c.coverage));

    const counts = [...words, ...stems, ...pieces.filter((p) => terms.includes(p))].map((w) => {
      const total = hits.get(w)!.total;
      return `${w}: ${total === 0 ? "not found" : `${total}${total >= 100 ? "+" : ""} threads`}`;
    });
    const readingText = [...readings].flatMap(([w, rs]) => rs.map(([a, b]) => `${w} = ${a} + ${b}`));
    const summary = [counts.join("; "), ...(readingText.length ? [`Glued words read as: ${readingText.join("; ")}`] : [])].join("\n");
    return { candidates, coverage, summary };
  }

  // One ranking per query for a minute, shared by the instant and the model pass.
  const rankings = new Map<string, { at: number; promise: Promise<Ranking> }>();
  function ranking(cat: Catalog, query: string, key: string): Promise<Ranking> {
    const hit = rankings.get(key);
    if (hit && Date.now() - hit.at < RANKING_TTL_MS) return hit.promise;
    const promise = rank(cat, query);
    rankings.set(key, { at: Date.now(), promise });
    promise.catch(() => {
      if (rankings.get(key)?.promise === promise) rankings.delete(key);
    });
    if (rankings.size > RESULT_CACHE_MAX) rankings.delete(rankings.keys().next().value!);
    return promise;
  }

  /** The instant answer: the best word matches, those within half the top score. */
  function instantIds(r: Ranking): string[] {
    const top = r.candidates[0]?.score ?? 0;
    return r.candidates
      .filter((c) => c.score >= top * INSTANT_MIN_SHARE)
      .slice(0, maxResults)
      .map((c) => c.id);
  }

  // ---- model call -------------------------------------------------------

  function layoutLines(query: string): string[] {
    const swapped = otherLayout(query);
    return [`Query: ${query}`, ...(swapped ? [`Same keys in the other keyboard layout: ${swapped}`] : [])];
  }

  /** Fast pass: the model ranks only the word-search candidates. */
  function candidatesMessage(query: string, r: Ranking, rows: CatalogRow[]): string {
    const lines = rows.map((row, i) => {
      const c = r.candidates.find((x) => x.id === row.id)!;
      return [i + 1, row.title, row.firstPrompt, row.project ?? "", day(row.updatedAt), row.archived ? "archived" : "", c.words.join(", "), c.snippets.join(" / ")].join("|");
    });
    return [
      ...layoutLines(query),
      "",
      "Word search (bb matches the beginning of words):",
      r.summary,
      "",
      "Candidates (n|title|first words of the first prompt|project|last active|archived|query words found|snippet):",
      ...lines,
      "",
      `At most ${maxResults} numbers, or none.`,
    ].join("\n");
  }

  /** Slow pass, when the words barely match: the whole catalog plus the word-search evidence. */
  function catalogQueryMessage(cat: Catalog, query: string, r: Ranking): string {
    const rowOf = new Map(cat.rows.map((row, i) => [row.id, i]));
    const lines = r.candidates.flatMap((c) => {
      const i = rowOf.get(c.id);
      return i === undefined ? [] : [[i + 1, c.words.join(", "), day(cat.rows[i]!.updatedAt), c.snippets.join(" / ")].join("|")];
    });
    const parts = layoutLines(query);
    if (r.summary) {
      parts.push("", "Word search of the message text (bb matches the beginning of words):", r.summary);
      parts.push(
        ...(lines.length
          ? ["Threads holding those words, most and rarest words first (n|words found|last active|snippet):", ...lines]
          : ["No thread holds any of these words."]),
      );
    }
    parts.push("", `At most ${maxResults} numbers, or none.`);
    return parts.join("\n");
  }

  function parseNumbers(out: string, max: number): number[] {
    return [...new Set((out.match(/\d+/g) ?? []).map(Number))].filter((n) => n >= 1 && n <= max);
  }

  async function opencodeKey(): Promise<string> {
    const fromSettings = config.opencodeApiKey?.trim();
    if (fromSettings) return fromSettings;
    const fromEnv = process.env.OPENCODE_API_KEY?.trim();
    if (fromEnv) return fromEnv;
    const dataHome = process.env.XDG_DATA_HOME || path.join(homedir(), ".local", "share");
    try {
      const auth = JSON.parse(await readFile(path.join(dataHome, "opencode", "auth.json"), "utf8"));
      const key = auth?.["opencode-go"]?.key;
      if (typeof key === "string" && key.trim()) return key.trim();
    } catch {
      // No opencode CLI login; fall through to the error below.
    }
    throw new Error("No OpenCode API key: add one in the plugin settings");
  }

  async function askOpencode(instructions: string, messages: string[], signal: AbortSignal): Promise<string> {
    const res = await fetch(OPENCODE_GO_CHAT_URL, {
      method: "POST",
      signal: AbortSignal.any([signal, AbortSignal.timeout(MODEL_TIMEOUT_MS)]),
      headers: {
        authorization: `Bearer ${await opencodeKey()}`,
        "content-type": "application/json",
        // OpenCode Go routes requests by session; a stable id keeps the
        // catalog prefix on one cache.
        "x-opencode-session": "bb-codex-search",
      },
      body: JSON.stringify({
        model: opencodeModel,
        messages: [{ role: "system", content: instructions }, ...messages.map((content) => ({ role: "user", content }))],
        max_tokens: 60,
        stream: false,
        ...(opencodeModel.startsWith("deepseek") ? { thinking: { type: "disabled" } } : {}),
      }),
    });
    if (!res.ok) {
      const body = (await res.text().catch(() => "")).slice(0, 300);
      throw new HttpError(res.status, `OpenCode Go ${res.status}: ${body}`);
    }
    const data = (await res.json()) as { choices?: { message?: { content?: string | null } }[] };
    return data.choices?.[0]?.message?.content ?? "";
  }

  async function askCodex(instructions: string, messages: string[], signal: AbortSignal): Promise<string> {
    const accounts = await codexAccounts();
    if (accounts.length === 0) throw new Error("No enabled Codex account in the Account Pooler");
    let lastErr: unknown = null;
    for (const account of accounts) {
      let auth: Awaited<ReturnType<typeof credential>>;
      try {
        auth = await credential(account);
      } catch (err) {
        lastErr = err;
        continue;
      }
      const { accessToken, chatgptId } = auth;
      const res = await fetch(CODEX_RESPONSES_URL, {
        method: "POST",
        signal: AbortSignal.any([signal, AbortSignal.timeout(MODEL_TIMEOUT_MS)]),
        headers: {
          authorization: `Bearer ${accessToken}`,
          "chatgpt-account-id": chatgptId,
          "content-type": "application/json",
          accept: "text/event-stream",
          originator: "bb",
        },
        body: JSON.stringify({
          model: codexModel,
          instructions,
          input: messages.map((text) => ({ role: "user", content: [{ type: "input_text", text }] })),
          reasoning: { effort: codexEffort },
          stream: true,
          store: false,
          prompt_cache_key: "bb-codex-search-catalog",
        }),
      });
      if (res.ok) return readOutputText(res);
      const body = (await res.text().catch(() => "")).slice(0, 300);
      lastErr = new HttpError(res.status, `Codex ${res.status}: ${body}`);
      // Quota or auth trouble on this account: try the next one.
      if (![401, 403, 429].includes(res.status)) break;
    }
    throw lastErr ?? new Error("Codex request failed");
  }

  const askModel = (instructions: string, messages: string[], signal: AbortSignal) =>
    provider === "codex" ? askCodex(instructions, messages, signal) : askOpencode(instructions, messages, signal);

  // ---- search: an instant word pass, then the model ---------------------

  const resultCache = new Map<string, { ids: string[]; at: number }>();
  let inFlight: AbortController | null = null;

  /** Hits in the given order. */
  function hydrate(cat: Catalog, ids: string[]): Hit[] {
    const byId = new Map(cat.rows.map((r) => [r.id, r]));
    return ids.flatMap((id) => {
      const r = byId.get(id);
      return r ? [{ id: r.id, title: r.title, project: r.project, archived: r.archived, updatedAt: r.updatedAt }] : [];
    });
  }

  function cachedIds(key: string): string[] | null {
    const hit = resultCache.get(key);
    return hit && Date.now() - hit.at < RESULT_CACHE_TTL_MS ? hit.ids : null;
  }

  const empty = (query: string): SearchOutput => ({ query, hits: [], ms: 0, cached: false, source: providerLabel, error: null });

  /** Word matches only, no model: answers in about a tenth of a second. */
  async function quick(rawQuery: string): Promise<SearchOutput> {
    const started = Date.now();
    const query = rawQuery.trim();
    const key = normalizeQuery(query);
    if (key.length < 2) return empty(query);
    const cat = await getCatalog();
    const done = cachedIds(key);
    if (done) return { query, hits: hydrate(cat, done), ms: Date.now() - started, cached: true, source: providerLabel, error: null };
    try {
      const r = await ranking(cat, query, key);
      return { query, hits: hydrate(cat, instantIds(r)), ms: Date.now() - started, cached: false, source: providerLabel, error: null };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return { query, hits: [], ms: Date.now() - started, cached: false, source: providerLabel, error: message.slice(0, 200) };
    }
  }

  /** The model's pick: from the word candidates when they cover the query, from the whole catalog when not. */
  async function search(rawQuery: string): Promise<SearchOutput> {
    const started = Date.now();
    const query = rawQuery.trim();
    const key = normalizeQuery(query);
    if (key.length < 2) return empty(query);

    const cat = await getCatalog();
    const done = cachedIds(key);
    if (done) return { query, hits: hydrate(cat, done), ms: Date.now() - started, cached: true, source: providerLabel, error: null };

    inFlight?.abort();
    const controller = new AbortController();
    inFlight = controller;
    try {
      const t0 = Date.now();
      const r = await ranking(cat, query, key);
      const t1 = Date.now();
      const byId = new Map(cat.rows.map((row) => [row.id, row]));
      const rows = r.candidates.flatMap((c) => byId.get(c.id) ?? []);
      const fast = rows.length > 0 && r.coverage >= FAST_PASS_COVERAGE;
      let ids: string[];
      if (fast) {
        const out = await askModel(CANDIDATE_INSTRUCTIONS, [candidatesMessage(query, r, rows)], controller.signal);
        ids = parseNumbers(out, rows.length).map((n) => rows[n - 1]!.id);
      } else {
        const out = await askModel(INSTRUCTIONS, [cat.text, catalogQueryMessage(cat, query, r)], controller.signal);
        ids = parseNumbers(out, cat.rows.length).map((n) => cat.rows[n - 1]!.id);
      }
      ids = ids.slice(0, maxResults);
      const timings = { text: t1 - t0, model: Date.now() - t1, candidates: rows.length, coverage: Math.round(r.coverage * 100) / 100, pass: fast ? "candidates" : "catalog" };
      resultCache.set(key, { ids, at: Date.now() });
      if (resultCache.size > RESULT_CACHE_MAX) resultCache.delete(resultCache.keys().next().value!);
      return { query, hits: hydrate(cat, ids), ms: Date.now() - started, cached: false, source: providerLabel, error: null, timings };
    } catch (err) {
      if (controller.signal.aborted) return { query, hits: [], ms: Date.now() - started, cached: false, source: providerLabel, error: "superseded" };
      bb.log.warn(`${providerLabel} search failed: ${String(err)}`);
      const message = err instanceof Error ? err.message : String(err);
      return { query, hits: [], ms: Date.now() - started, cached: false, source: providerLabel, error: message.slice(0, 200) };
    } finally {
      if (inFlight === controller) inFlight = null;
    }
  }

  bb.rpc.register(rpcContract, {
    quick: ({ query }) => quick(query),
    search: ({ query }) => search(query),
    warm: async () => ({ threads: (await getCatalog()).rows.length, source: providerLabel }),
  });

  bb.cli.register({
    name: "codex-search",
    summary: "Find threads by meaning with a fast Codex or OpenCode Go model",
    commands: [{ name: "search", summary: "Search threads by meaning", usage: "bb codex-search search <query> [--quick] [--json]" }],
    async run(argv) {
      const json = argv.includes("--json");
      const instant = argv.includes("--quick");
      const words = argv.filter((a) => a !== "--json" && a !== "--quick");
      if (words[0] === "search") words.shift();
      const query = words.join(" ").trim();
      if (query === "" || query === "--help" || query === "help") {
        return { exitCode: query === "" ? 1 : 0, stdout: "Usage: bb codex-search search <query> [--quick] [--json]" };
      }
      const result = instant ? await quick(query) : await search(query);
      if (json) return { exitCode: result.error ? 1 : 0, stdout: JSON.stringify(result) };
      if (result.error) return { exitCode: 1, stderr: result.error };
      const lines = result.hits.map(
        (h, i) => `${i + 1}. ${h.title}  [${h.id}${h.project ? ` · ${h.project}` : ""}${h.archived ? " · archived" : ""} · ${day(h.updatedAt)}]`,
      );
      const how = instant ? "word match" : result.timings ? `${result.timings.pass} pass` : "";
      return {
        exitCode: 0,
        stdout: [
          ...(lines.length ? lines : ["No matching threads."]),
          `(${instant ? "instant" : result.source}, ${result.ms} ms${result.cached ? ", cached" : ""}${how ? `, ${how}` : ""})`,
        ].join("\n"),
      };
    },
  });

  // Build the catalog once at load so the first search does not wait for it.
  getCatalog().catch((err) => bb.log.warn(`initial catalog build failed: ${String(err)}`));

  bb.onDispose(() => {
    inFlight?.abort();
  });
}
