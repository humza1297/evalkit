# Handoff

Last updated 2026-12-09. Read this together with `CLAUDE.md` (rules), `CHECKLIST.md` (progress, first unchecked item = next work) and `PLAN.md` (design).

## Where things stand

- **evalkit** builds evaluation suites from a client's documents and compares local models, RAG settings and client endpoints, producing a ranked HTML report. Repo: https://github.com/humza1297/evalkit (public, branch `main`, everything pushed, working tree clean at `81dd97c`).
- **Tests:** 95 passing (`.venv\Scripts\python -m pytest -q`).
- **Phases 0–3 are done.** Phases 4–5 (hosted provider presets, DeepEval/Ragas plugins, review UI, image/audio loaders) are on hold at the user's choice.
- **Next session's first job:** the user wants to try the `skillspector-main` plugin (`/skill-spector`). It is enabled on their claude.ai account but was added after the previous session started, so it never loaded there. If it still does not appear in a fresh session, its files are probably nested one folder too deep (GitHub `-main` zip) and need re-uploading. It showed no description in the plugin listing.

## Recent work (newest first)

| Commit | What |
|---|---|
| `81dd97c` | Published hard-example results: `examples/harborpoint-hard/results/` (RESULTS.md, report.html, summary.json, results.jsonl, run_meta.json; local paths made relative). Linked from README |
| `ed3601b` | Hard example latency budget 4 s → 1 s. Only thinking qwen3 moved (0.89 → 0.77); the others are all under 1 s |
| `971007e` | `run --no-cache`: ignores cached answers and judge scores but still writes. Needed for fresh latency, since cached answers keep their original latency |
| `81f4ff7` | Gate scorers (`gate: true`): below 1 makes the case score 0. `sanity` is a gate by default (`gate: false` = report only) |
| `da4093a` | Output health: `sanity` scorer (empty, gibberish, repetition, leaked_tokens, garbled_chars, wrong_script, truncated, length, format), "Output health" report table, fault-injection mocks (`mock/gibberish`, `loop`, `leaky`, `foreign`, `empty`, `down`, `flaky`), retry policy tested on a stub server |
| `9fb6d7c` | Presets use `127.0.0.1`, not `localhost`. On Windows, localhost tried IPv6 first and added 2 s to every request |
| `e0016af` | Reverted a pack-prompt rewording. Quoting the exact refusal sentence made models refuse "no" answers (gemma3 over-refusals 1 → 9) |

## Key results (hard example, fresh run 2026-12-09)

- **Best fit:** llama3.2:3b with hybrid retrieval: quality 0.96, p50 0.56 s, 2.6 GB.
- **Ties:** the top four setups are within one standard error of each other.
- **Thinking qwen3:** 8× slower (5.0 s), with 3 empty answers from hitting max_tokens. Use `qwen3:4b-instruct` instead; thinking cannot be turned off on Ollama's `qwen3:4b`.
- **BM25:** wins aggregation/table questions (1.00 vs 0.53 for prefixed embeddings). nomic prefixes did not help on this corpus.

Full write-up: `examples/harborpoint-hard/results/RESULTS.md`.

## Things that bite

- **Shell:** Windows with PowerShell 5.1.
  - Use `git commit -F <file>` for messages with quotes or curly characters.
  - Put Python in script files rather than `python -c` with escaped quotes.
- **Cached latency:** cached answers carry the latency measured when they were first generated. Use `--no-cache` for real latency numbers.
- **`--resume` retries failed answers.** To re-rank a finished run without changing it, edit `run_meta.json` budgets/weights and run `evalkit report RUN`. Don't use resume for that.
- **Rescoring:** changing judge prompts, refusal patterns or `QUALITY_RULES` (in `core/runner.py`) changes the scorer version, so `--resume` rescores. Judge calls whose prompt didn't change come from the cache.
- **Known judge limit:** llama3.1:8b marks the correct $9,000 minimum (case sup-02) as unfaithful when the superseded $7,500 is also in context.
- **Run folders are gitignored.** Publish results by copying them into a tracked `results/` folder with local paths made relative.

## Environment

- **Ollama 0.40.19** on an RTX 4070 Laptop (8 GB), with these models installed:
  - llama3.2:3b
  - qwen3:4b
  - qwen3:4b-instruct
  - gemma3:4b
  - llama3.1:8b (judge)
  - nomic-embed-text
- **Full hard-example run:** about 20 minutes:
  ```
  .venv\Scripts\python -m evalkit run examples/harborpoint-hard/evalkit.ollama.yaml --no-cache
  ```
- **Offline checks, no models needed:**
  ```
  .venv\Scripts\python -m evalkit run examples/realestate/evalkit.mock.yaml
  .venv\Scripts\python -m evalkit run examples/realestate/evalkit.faults.mock.yaml
  ```
- **Commits:** author "humza" with the account email (repo-local config). Push to `origin main` after each change; the user keeps GitHub in sync.

## Open items

- Optional: repeated latency measurement to reduce laptop GPU noise (thinking qwen3 measured 17.5 s vs 7.9 s p50 in two runs).
- Phase 4–5 items in CHECKLIST.md, on hold until the user asks.
