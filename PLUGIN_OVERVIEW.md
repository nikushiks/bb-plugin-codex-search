Find a thread when you remember what it was about but not what it was called.

## What you get

- An AI section above bb's own results in thread search (⌘K, then Threads). Type a vague description, a half-remembered topic, mixed languages, or words typed in the wrong keyboard layout. After a short pause it lists the threads that fit, best match first.
- Click a result to open it, ⌘-click to open it in a split, or press ⌥1–⌥9.
- `bb codex-search search <query>` does the same from a terminal, and a bundled skill tells agents when to use it.

## How it works

The plugin keeps a compact list of all threads: title, the first words of the first prompt, project and start date. For each query it also runs bb's own word search over the message text for every word of the query (cut to its stem, so other endings match, and split in two when two words were typed glued together) and ranks the threads that hold the rarest words. It sends the list, the query and those threads with a snippet each to a fast model, and shows the threads the model picks in its order. bb's own word search stays as it is, below.

Pick the model in the plugin settings:

- **Codex** (default) uses the Codex account in bb's Account Pooler. No key needed. gpt-5.6-luna answers in about 2 seconds.
- **OpenCode Go** uses your OpenCode Go subscription. DeepSeek V4.1 Flash answers in about 1 second once its cache is warm. Add an OpenCode API key in the settings, or let the plugin read the key the opencode CLI saved.

Repeated queries come from a cache for 10 minutes. Thread titles, first-prompt snippets and short snippets of the messages that matched are sent to the provider you pick.
