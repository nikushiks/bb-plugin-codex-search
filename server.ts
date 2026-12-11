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
});
export type SearchOutput = z.infer<typeof searchOutputSchema>;

export const rpcContract = defineRpcContract({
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
  project: string | null;
  archived: boolean;
  updatedAt: number;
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

const SEARCH_LIMIT_PER_GROUP = 50;
const MAX_WORDS = 8;
const MAX_PIECES = 12;
const MAX_CANDIDATES = 25;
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

/** The query's words worth a text search: letters or digits, 3+ long, no stop words, stemmed, unique. */
export function queryWords(text: string): string[] {
  const out: string[] = [];
  for (const raw of text.toLowerCase().split(/[^\p{L}\p{N}]+/u)) {
    if (raw.length < 3 || STOP_WORDS.has(raw)) continue;
    const word = stem(raw);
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
      rows.push({ id: t.id, title: shownTitle, project, archived: t.archivedAt != null, updatedAt: t.updatedAt });
      const snippet = firstPrompt && !shownTitle.includes(firstPrompt.slice(0, 20)) ? firstPrompt : "";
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

  // ---- model call -------------------------------------------------------

  // ---- word search of the message text (bb's own index) ----------------

  type SearchResponse = Awaited<ReturnType<typeof bb.sdk.threads.search>>;
  interface WordHits {
    total: number;
    threads: Map<string, string>; // thread id -> first matched snippet
  }
  interface TextEvidence {
    summary: string;
    lines: string[];
  }

  async function wordHits(word: string, signal: AbortSignal): Promise<WordHits> {
    let res: SearchResponse;
    try {
      res = await bb.sdk.threads.search({ query: word, limitPerGroup: String(SEARCH_LIMIT_PER_GROUP), signal });
    } catch (err) {
      if (signal.aborted) throw err;
      bb.log.warn(`text search for "${word}" failed: ${String(err)}`);
      return { total: 0, threads: new Map() };
    }
    const threads = new Map<string, string>();
    for (const group of [res.active, res.archived]) {
      for (const r of group.results) {
        const text = r.matches.find((m) => m.sourceKind !== "title" && m.sourceKind !== "title_fallback")?.text ?? r.matches[0]?.text ?? "";
        threads.set(r.thread.id, clean(text, SNIPPET_CHARS));
      }
    }
    return { total: res.active.total + res.archived.total, threads };
  }

  /** Searches the message text for the query's words, their stems and, for glued words, their pieces. */
  async function textEvidence(cat: Catalog, query: string, signal: AbortSignal): Promise<TextEvidence | null> {
    const own = queryWords(query).slice(0, MAX_WORDS);
    const swapped = otherLayout(query);
    const words = [...own];
    for (const w of swapped ? queryWords(swapped) : []) if (!words.includes(w) && words.length < MAX_WORDS + 4) words.push(w);
    if (words.length === 0) return null;

    const hits = new Map<string, WordHits>();
    await Promise.all(words.map(async (w) => hits.set(w, await wordHits(w, signal))));

    // A long word of the query found nowhere, or only in a thread or two (such
    // as the one where the user asked about it), may be two words glued
    // together: keep a split only when both pieces are found.
    const glued = own.filter((w) => w.length >= 8 && hits.get(w)!.total <= 2);
    const pieceSplits = glued.map((w) => ({ word: w, splits: splits(w) }));
    const pieces = [...new Set(pieceSplits.flatMap((g) => g.splits.flat()))].filter((p) => !hits.has(p)).slice(0, MAX_PIECES);
    await Promise.all(pieces.map(async (p) => hits.set(p, await wordHits(p, signal))));
    const gluedReadings: string[] = [];
    const terms = words.filter((w) => hits.get(w)!.total > 0);
    for (const g of pieceSplits) {
      const good = g.splits.filter(([a, b]) => (hits.get(a)?.total ?? 0) > 0 && (hits.get(b)?.total ?? 0) > 0);
      for (const [a, b] of good) {
        gluedReadings.push(`${g.word} = ${a} + ${b}`);
        for (const p of [a, b]) if (!terms.includes(p)) terms.push(p);
      }
    }

    // Rarer words weigh more; a thread scores the sum of the words it holds.
    const weight = new Map(terms.map((t) => [t, Math.log(1 + cat.rows.length / (1 + hits.get(t)!.total))]));
    const scored = new Map<string, { score: number; words: string[] }>();
    for (const t of terms) {
      for (const id of hits.get(t)!.threads.keys()) {
        const s = scored.get(id) ?? { score: 0, words: [] };
        s.score += weight.get(t)!;
        s.words.push(t);
        scored.set(id, s);
      }
    }
    const indexOf = new Map(cat.rows.map((r, i) => [r.id, i]));
    const ranked = [...scored.entries()]
      .filter(([id]) => indexOf.has(id))
      .sort(([a, x], [b, y]) => y.score - x.score || cat.rows[indexOf.get(b)!]!.updatedAt - cat.rows[indexOf.get(a)!]!.updatedAt)
      .slice(0, MAX_CANDIDATES);

    const lines = ranked.map(([id, s]) => {
      const row = cat.rows[indexOf.get(id)!]!;
      // Snippets of the two rarest words the thread holds.
      const best = [...s.words].sort((a, b) => weight.get(b)! - weight.get(a)!).slice(0, 2);
      const snippets = [...new Set(best.map((w) => hits.get(w)!.threads.get(id) ?? "").filter(Boolean))];
      return [indexOf.get(id)! + 1, s.words.join(", "), day(row.updatedAt), snippets.join(" / ")].join("|");
    });
    const counts = [...words, ...pieces.filter((p) => terms.includes(p))].map((w) => {
      const total = hits.get(w)!.total;
      return `${w}: ${total === 0 ? "not found" : `${total}${total >= 100 ? "+" : ""} threads`}`;
    });
    const summary = [counts.join("; "), ...(gluedReadings.length ? [`Glued words read as: ${gluedReadings.join("; ")}`] : [])].join("\n");
    return { summary, lines };
  }

  function queryMessage(query: string, evidence: TextEvidence | null): string {
    const swapped = otherLayout(query);
    const parts = [`Query: ${query}`, ...(swapped ? [`Same keys in the other keyboard layout: ${swapped}`] : [])];
    if (evidence) {
      parts.push("", "Word search of the message text (bb matches the beginning of words):", evidence.summary);
      parts.push(
        ...(evidence.lines.length
          ? ["Threads holding those words, most and rarest words first (n|words found|last active|snippet):", ...evidence.lines]
          : ["No thread holds any of these words."]),
      );
    }
    parts.push("", `At most ${maxResults} numbers, or none.`);
    return parts.join("\n");
  }

  function parseNumbers(out: string, cat: Catalog): number[] {
    return [...new Set((out.match(/\d+/g) ?? []).map(Number))].filter((n) => n >= 1 && n <= cat.rows.length);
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

  async function askOpencode(cat: Catalog, prompt: string, signal: AbortSignal): Promise<number[]> {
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
        messages: [
          { role: "system", content: INSTRUCTIONS },
          { role: "user", content: cat.text },
          { role: "user", content: prompt },
        ],
        max_tokens: 120,
        stream: false,
        ...(opencodeModel.startsWith("deepseek") ? { thinking: { type: "disabled" } } : {}),
      }),
    });
    if (!res.ok) {
      const body = (await res.text().catch(() => "")).slice(0, 300);
      throw new HttpError(res.status, `OpenCode Go ${res.status}: ${body}`);
    }
    const data = (await res.json()) as { choices?: { message?: { content?: string | null } }[] };
    return parseNumbers(data.choices?.[0]?.message?.content ?? "", cat);
  }

  async function askCodex(cat: Catalog, prompt: string, signal: AbortSignal): Promise<number[]> {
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
          instructions: INSTRUCTIONS,
          input: [
            { role: "user", content: [{ type: "input_text", text: cat.text }] },
            { role: "user", content: [{ type: "input_text", text: prompt }] },
          ],
          reasoning: { effort: codexEffort },
          stream: true,
          store: false,
          prompt_cache_key: "bb-codex-search-catalog",
        }),
      });
      if (res.ok) return parseNumbers(await readOutputText(res), cat);
      const body = (await res.text().catch(() => "")).slice(0, 300);
      lastErr = new HttpError(res.status, `Codex ${res.status}: ${body}`);
      // Quota or auth trouble on this account: try the next one.
      if (![401, 403, 429].includes(res.status)) break;
    }
    throw lastErr ?? new Error("Codex request failed");
  }

  // ---- search with newest-wins and a small result cache ----------------

  const resultCache = new Map<string, { ids: string[]; at: number }>();
  let inFlight: AbortController | null = null;

  /** The model picks which threads match and ranks them; its order is kept. */
  function hydrate(cat: Catalog, ids: string[]): Hit[] {
    const byId = new Map(cat.rows.map((r) => [r.id, r]));
    return ids.flatMap((id) => {
      const r = byId.get(id);
      return r ? [{ id: r.id, title: r.title, project: r.project, archived: r.archived, updatedAt: r.updatedAt }] : [];
    });
  }

  async function search(rawQuery: string): Promise<SearchOutput> {
    const started = Date.now();
    const query = rawQuery.trim();
    const key = normalizeQuery(query);
    if (key.length < 2) return { query, hits: [], ms: 0, cached: false, source: providerLabel, error: null };

    const cat = await getCatalog();
    const hit = resultCache.get(key);
    if (hit && Date.now() - hit.at < RESULT_CACHE_TTL_MS) {
      return { query, hits: hydrate(cat, hit.ids), ms: Date.now() - started, cached: true, source: providerLabel, error: null };
    }

    inFlight?.abort();
    const controller = new AbortController();
    inFlight = controller;
    try {
      const prompt = queryMessage(query, await textEvidence(cat, query, controller.signal));
      const numbers =
        provider === "codex"
          ? await askCodex(cat, prompt, controller.signal)
          : await askOpencode(cat, prompt, controller.signal);
      const ids = numbers.slice(0, maxResults).map((n) => cat.rows[n - 1]!.id);
      resultCache.set(key, { ids, at: Date.now() });
      if (resultCache.size > RESULT_CACHE_MAX) resultCache.delete(resultCache.keys().next().value!);
      return { query, hits: hydrate(cat, ids), ms: Date.now() - started, cached: false, source: providerLabel, error: null };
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
    search: ({ query }) => search(query),
    warm: async () => ({ threads: (await getCatalog()).rows.length, source: providerLabel }),
  });

  bb.cli.register({
    name: "codex-search",
    summary: "Find threads by meaning with a fast Codex or OpenCode Go model",
    commands: [{ name: "search", summary: "Search threads by meaning", usage: "bb codex-search search <query> [--json]" }],
    async run(argv) {
      const json = argv.includes("--json");
      const words = argv.filter((a) => a !== "--json");
      if (words[0] === "search") words.shift();
      const query = words.join(" ").trim();
      if (query === "" || query === "--help" || query === "help") {
        return { exitCode: query === "" ? 1 : 0, stdout: "Usage: bb codex-search search <query> [--json]" };
      }
      const result = await search(query);
      if (json) return { exitCode: result.error ? 1 : 0, stdout: JSON.stringify(result) };
      if (result.error) return { exitCode: 1, stderr: result.error };
      const lines = result.hits.map(
        (h, i) => `${i + 1}. ${h.title}  [${h.id}${h.project ? ` · ${h.project}` : ""}${h.archived ? " · archived" : ""} · ${day(h.updatedAt)}]`,
      );
      return {
        exitCode: 0,
        stdout: [...(lines.length ? lines : ["No matching threads."]), `(${result.source}, ${result.ms} ms${result.cached ? ", cached" : ""})`].join("\n"),
      };
    },
  });

  // Build the catalog once at load so the first search does not wait for it.
  getCatalog().catch((err) => bb.log.warn(`initial catalog build failed: ${String(err)}`));

  bb.onDispose(() => {
    inFlight?.abort();
  });
}
