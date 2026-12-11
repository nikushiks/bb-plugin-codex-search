Find a thread when you remember what it was about but not what it was called.

## What you get

- An AI section above bb's own results in thread search (⌘K, then Threads). Type a vague description, a half-remembered topic, mixed languages, or words typed in the wrong keyboard layout. Word matches show almost at once (usually under a third of a second); a moment later the model's pick replaces them, best match first.
- Click a result to open it, ⌘-click to open it in a split, or press ⌥1–⌥9.
- `bb codex-search search <query>` does the same from a terminal, and a bundled skill tells agents when to use it.

## How it works

The plugin keeps a compact list of all threads: title, the first words of the first prompt, project and start date. Each query runs two passes. The instant pass uses bb's own word search over the message text plus the thread titles: every query word is searched whole and by its stem, a word typed glued to another is split in two, and a word found nowhere is tried in the other keyboard layout. Threads score by the rarest words they hold, title hits count three times. The model pass then gets the 30 best of these threads with a snippet each and picks the ones that fit, in its order. When no thread holds most of the query's words, the model gets the whole list instead and matches by meaning.

Pick the model in the plugin settings:

- **Codex** (default) uses the Codex account in bb's Account Pooler. No key needed. gpt-5.6-luna answers in about 2 seconds.
- **OpenCode Go** uses your OpenCode Go subscription. DeepSeek V4.1 Flash refines the word matches in about 1.5–2.5 seconds. Add an OpenCode API key in the settings, or let the plugin read the key the opencode CLI saved.

Repeated queries come from a cache for 10 minutes. Thread titles, first-prompt snippets and short snippets of the messages that matched are sent to the provider you pick.
