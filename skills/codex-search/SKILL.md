---
name: codex-search
description: Find a past bb thread by meaning with `bb codex-search search <query>`, when the user describes a thread vaguely, in other words than its title, or in the wrong keyboard layout. RU: найди тред, где мы делали.
---

# Codex Search

`bb codex-search search <query> [--quick] [--json]` asks a fast model (Codex or OpenCode
Go, whichever the plugin settings pick) which threads match the query. It
reads every thread's title, the first words of its first prompt, project and
start date, plus snippets of the messages where bb's word search finds the
query's words, so it finds a thread from a vague description even when the
title names something else. Results are best match first, at most 6, each
with its thread id. `--quick` skips the model and returns the word matches in
about a tenth of a second.

Use it before `bb thread search` when the words in the query may not be in
the title. Open a result with `bb thread open <id>`, or reference it as
`@thread:<id>`.

The same search runs in bb's thread search palette: an AI section appears
above bb's own results; ⌥1–⌥9 opens a result.
