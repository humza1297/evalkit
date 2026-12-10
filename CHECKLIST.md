# Build Checklist

This file tracks progress so work survives session limits. Tick `[x]` only when an item is **on disk and its tests pass**.
**Resuming in a new session:** read `PLAN.md` and this file, then continue from the first unchecked item.
Conventions: package `evalkit/`, Python 3.11+ (dev box has 3.14), venv at `.venv/`, tests via `.venv\Scripts\python -m pytest -q`. Open every file with `encoding="utf-8"`.

**Last verified green at:** Phase 3 + final review fixes (58 tests passing). The final fixes: calibration joins on the response key so labels survive rescoring; resume retries failed responses and keeps hardware info; `refusal` scores only unanswerable cases, and the correctness rubric ranks "don't know" (2) above a wrong answer (1); a scorer-version hash flags scoring-code changes in diffs. Smoke run against real Ollama models done; repo at https://github.com/humza1297/evalkit. Full 4-model comparison done 2026-11-29 (58 tests passing). Hard example (26 docs, 53 cases) built and run 2026-11-30 (58 tests passing). Output health (sanity scorer, fault-injection mocks, retry tests) added 2026-12-09 (93 tests passing). Phases 4–5 are on hold (hosted keys / multimodal deferred by user)

## Phase 0: Scaffolding
- [x] `pyproject.toml` (core deps: pyyaml, numpy; extras `pdf`=pypdf, `docx`=python-docx; dev: pytest), `.gitignore` (.venv, runs, clients, cache)
- [x] `README.md` (usage guide)
- [x] `.venv` created, deps installed, `pip install -e .` succeeds
- [x] `CLAUDE.md` pointing future sessions at this checklist

## Phase 1a: Thin end-to-end path (mock only)
- [x] `core/types.py` (Case, Response, Score, Document, Chunk, CaseResult) + `core/registry.py` + `core/util.py`
- [x] `providers/base.py` + `providers/mock.py` + `core/env.py` (model-spec parsing, **confidentiality guard at provider resolution**, local derived from host, cached chat/embed that keep the original latency)
- [x] `targets/model.py` (bare model + prompt template)
- [x] `scorers/deterministic.py`: exact_match, contains, regex, json_valid, retrieval_hit, refusal (n/a or error gives `None`, never 0)
- [x] `core/config.py` (YAML, relative paths, validation, packs, budgets) + `core/cache.py` (sqlite; LLM-call cache keyed on full prompt + params)
- [x] `core/runner.py`: concurrency, incremental `results.jsonl`, resume keyed on target fingerprint + case hash + scorer config
- [x] `report/__init__.py` (aggregate) + `report/html.py` (mock runs labelled as mock). Ranking uses absolute latency/cost budgets, not min-max
- [x] `cli.py` + `__main__.py` (`run`, `report`)
- [x] e2e test: mock config gives results.jsonl + report.html

## Phase 1b: Widen
- [x] `loaders/`: txt/md, csv (row per doc), pdf (lazy), docx (lazy), plus `ingest(dir)` (PDF loader has no test yet)
- [x] `rag/chunking.py` + `rag/retrieval.py` (BM25, embedding, hybrid RRF)
- [x] `providers/openai_compat.py`: chat + embeddings + retries (Ollama, vLLM, LM Studio, hosted presets), pricing. Not yet tested against a live server
- [x] `targets/rag.py` (fingerprint includes corpus hash)
- [x] `targets/http.py` (request template + JSON path; guard checks the URL host; `local_hosts` allowlist)
- [x] judge scorers: answer_correctness, faithfulness, rubric (robust parsing incl. `<think>` blocks; malformed reply gives error, not 0)
- [x] `datasets/store.py` (JSONL, freeze to read-only `<name>.vN.jsonl`)
- [x] `datasets/generator.py` (fact, numeric, procedural, multi_doc, unanswerable; guard before reading docs; no caching so reruns vary)
- [x] `datasets/review.py` (injectable input fn; saves after each decision; tested with scripted answers)
- [x] Report: per-tag breakdown, p50/p95 latency, cost/1k, error rate, weighted ranking, worst cases, ± stderr
- [x] CLI: `ingest`, `build-dataset`, `review`, `freeze`, `check` (CLI e2e test covers build, review, check, run, report)
- [x] `examples/realestate/` fictional docs + `evalkit.mock.yaml` + `evalkit.ollama.yaml` (llama3.2:3b, qwen3:4b, gemma3:4b, judge llama3.1:8b, nomic-embed-text) + 18-case seed dataset
- [x] Offline demo `python -m evalkit run examples/realestate/evalkit.mock.yaml` works; report checked in browser
- [x] `check` lists missing models; the OpenAI-compatible client is verified against the live Ollama server (errors pass through)
### Pre-real-run fixes (from review)
- [x] Two-pass runner: generate grouped by target (untimed warm-up), then score. `responses.jsonl` is separate, so rescoring never regenerates
- [x] Composite: no latency/cost credit without a measurement; `min_quality` gate (default 0.5)
- [x] `contains` only applies with `must_contain` (alternatives allowed); seed dataset updated
- [x] `<think>` stripped from target outputs; empty after stripping = target error
- [x] Generator checks unanswerable questions against the whole corpus (BM25 `check_hits`, shown in review)
- [x] Embedding `query_prefix`/`doc_prefix` (nomic-embed-text needs `search_query: `/`search_document: `)
- [x] Refusal regex narrowed; report shows max prompt tokens (context truncation hint)
- [x] PLAN.md config example matches the real schema
- [x] Smoke run against Ollama (`evalkit.smoke.yaml`: llama3.2:3b + nomic-embed-text, 4 targets × 18 cases, 2026-11-17). Results:
  - 0 target errors and 0 judge parse errors. Real chat and embeddings work through the OpenAI-compatible client
  - hardware "measured (ollama ps)": 2.6 GB at Q4_K_M. Max prompt was 627 tokens against Ollama's 4096 context, so no truncation
  - refusal: all 3 unanswerable cases correctly declined; no false refusals on the 15 answerable cases
  - **3B judge is unreliable.** All 8 faithfulness scores below 0.75 were wrong (verbatim-correct answers called "invented"). Use llama3.1:8b or larger as judge and run `calibrate` before trusting rankings
  - prefix question **unresolved.** retrieval_hit is 1.0 for every target because the corpus is too small (5 docs, top_k 4) to discriminate. Needs a bigger corpus
  - latency noise: identical-config targets differed 2.5 s vs 4.7 s p50 on the laptop GPU. Consider repeated measurements before trusting latency gaps
- [x] Full comparison run (`evalkit.ollama.yaml`, run 20261129-215640, judge llama3.1:8b). Results:
  - quality: llama3.2-3b 0.98, qwen3-4b 0.98, llama3.2-3b-bm25 0.97, gemma3-4b 0.96 (±0.01). All within noise, because the 18-case dataset is **saturated** (too easy to separate models)
  - speed: qwen3-4b p50 5.5 s / p95 8.4 s against about 2.6 s for the others (thinking tokens: avg 796 tokens vs about 540), so it ranks last on composite
  - VRAM measured: llama3.2 2.6 GB, gemma3 2.9 GB, qwen3 3.2 GB. No errors, no truncation (max 672 prompt tokens)
  - qwen3: Ollama returns reasoning in a separate `reasoning` field, so `content` is clean (the `<think>` stripping stays as a fallback)
  - 8B judge: 1 questionable score out of 144 (penalized extra correct detail), against 8 wrong out of about 60 with the 3B judge
  - **Bugs found and fixed:** `is_refusal` missed curly apostrophes ("I don’t know", gemma3), which scored a correct refusal as 0; the correctness rubric now says extra correct details are fine; the scorer-code version is now part of the result key, so `--resume` rescores after scoring changes
- [x] Harder example dataset: `examples/harborpoint-hard/eval.jsonl`, 53 cases tagged superseded, exception, near_miss, distractor, table, aggregation, arithmetic, multi_doc, negation, long_doc, followup, tempting
- [x] Larger example corpus: 26 files (md, txt, 3 csv, docx handbook), 56 documents / 71 chunks at size 600
- [x] Hard-example run (`examples/harborpoint-hard/evalkit.ollama.yaml`, run 20261129-223859, judge llama3.1:8b, 78 min). Results after rescoring:
  - quality: llama-bm25 0.96, llama3.2-3b (hybrid) 0.96, llama-embed-noprefix 0.95, llama-embed-prefix 0.92, qwen3-4b 0.92, gemma3-4b 0.90 (±0.01–0.03). The spread is now 0.06, against 0.02 on the starter example
  - retrieval_hit now differs: 0.99 (bm25, hybrid) vs 0.96 (embedding). BM25 wins on this corpus: aggregation 1.0 vs 0.53 (prefix) / 0.76 (no prefix). The nomic prefix did **not** help here (0.92 vs 0.95, worse on superseded 0.71 vs 0.92), so the prefix question is answered for this corpus: no gain
  - where models fail: gemma3 on superseded (0.60, quoted the 2024 $7,500 minimum) and distractor (0.81, mixed up Northshore and another branch's Monday hours); qwen3 on superseded (0.64) and exception (0.75); llama3.2 over-cautious on table status (said "don't know" when the row said `pending`)
  - qwen3-4b: 2 empty answers (thinking used all 2048 tokens), p50 17.5 s / p95 88.7 s, avg 897 completion tokens, so it ranks last on composite. gemma3 is fastest (p50 3.1 s). Hybrid targets are slower than bm25 (5.2 s vs 3.7 s) because each query is embedded
  - **Fixed:** the faithfulness prompt now includes the question and says calculated values and claims matching any of several conflicting passages count as supported. This removed wrong 0s on short answers (tbl-01), arithmetic (ar-03, ar-04) and dual agency (sup-04). tbl-04 now accepts listing IDs as well as addresses
  - **Known judge limit:** llama3.1:8b still scores the correct $9,000 (sup-02) as unfaithful on all 5 targets that gave it, because the superseded $7,500 is in the context. Run `calibrate` or use a larger judge before trusting faithfulness on superseded cases
  - [x] qwen3 without thinking: `qwen3:4b` on Ollama 0.40 is the thinking-only 2507 build. `think: false` (native and OpenAI API), `reasoning_effort: none` and `/no_think` all still produce 500–950 reasoning tokens (`reasoning_effort: none` even leaks them into `content`). Added `qwen3-4b-instruct` (`ollama/qwen3:4b-instruct`, the non-thinking twin) instead. Result: quality 0.94 vs 0.92 with thinking, p50 2.6 s vs 17.5 s, 0 errors vs 2, composite 0.96 (2nd) vs 0.79 (last). Its misses: said 88 Summit Ridge is "still available" while quoting status `pending`, wrong staging threshold (num-06), wrong $1.8M commission (sup-03)
  - **Bug fixed:** qwen3-instruct answered unanswerable cases with "You don't know based on the provided documents", a literal echo of the rag pack prompt, and `is_refusal` scored those 5 correct refusals as 0. Added a pattern for the echo. The pack prompt wording ("say you don't know…") is kept, see the next item
  - [x] Prompt experiment, reverted: quoting the exact refusal sentence in the rag pack prompt (`reply: "I don't know based on the provided documents."`, run 20261209-163117) made models use it on questions whose answer is "no" (neg-03 "Do you manage commercial property?", neg-04, exc-05, fu-04). Over-refusals on answerable cases: gemma3 1 → 9, qwen3-instruct 0 → 2, llama setups +0 to +2. Quality fell for 6 of 7 targets (gemma3 0.90 → 0.80, llama3.2 0.96 → 0.91, qwen3 0.92 → 0.83); only qwen3-instruct rose (0.94 → 0.95). Both pack prompts are back to the original wording, so run 20261129-223859 remains the reference
- [x] **Latency bug fixed:** the ollama, vllm and lmstudio presets used `localhost`, which on Windows resolves to `::1` first. Ollama listens on IPv4 only, so every request (target, embedder, judge) waited ~2 s for the IPv6 attempt to fail (measured 2.0 s vs 0.03 s for a ping; evalkit chat call 0.10 s after the fix). This was the ~2.5 s latency floor, made embedding targets look slower (two requests per question), and cost about 30 min of the 78-min hard run. Presets now use `127.0.0.1`. Latencies in runs before this fix, and cached responses from them, are inflated: rerun without `--resume` for real numbers
- [x] Real latency after the localhost fix (`run --no-cache`, new flag: ignores cached answers and judge scores, still writes; run 20261209-193141). Whole run 20.4 min vs 78 min. p50 / p95: llama3.2 variants 0.5–0.6 s / 0.9 s (were 3.7–5.8 s), qwen3-4b-instruct 0.6 / 1.9 s, gemma3 0.7 / 1.1 s, thinking qwen3 4.8 / 23.6 s (was 17.5 / 90.4 s; 475 reasoning tokens per answer, 3 empty answers from running out of tokens). Embedding and keyword retrieval are now equally fast (the earlier gap was the double localhost delay). Quality matches the earlier run within ±0.01 except thinking qwen3 (0.90, one more empty answer). With every non-thinking setup far under the 4 s latency budget, the ranking is now set by quality: llama3.2-3b hybrid 1st (0.97 composite)
- [x] Hard-example latency budget lowered from 4 s to 1 s. Re-ranked run 20261209-193141 (metadata only, no regeneration): the six non-thinking setups (p50 0.54–0.72 s) still get full speed marks, so their order is unchanged and set by quality. Thinking qwen3 (p50 5.0 s) drops from composite 0.89 to 0.77. Budgets give full marks under the limit by design (users don't notice 0.5 vs 0.7 s); for speed to separate sub-second setups the budget would need to sit near 0.5 s
- [ ] Optional: repeat-N latency measurement to reduce laptop GPU noise (thinking qwen3 measured p50 17.5 s and 7.9 s in two runs)
- [x] Output health: `sanity` scorer (`evalkit/scorers/sanity.py`) flags empty, gibberish, repetition, leaked_tokens, garbled_chars, wrong_script, truncated, too_short/too_long and bad_format answers, with no model calls. Packs include it at weight 0 (diagnostic). Zero flags on all 1,480 stored real and mock answers. Report "Output health" table: errors by kind (`error_kind`) + flagged answers with example case ids. Run metadata now records each scorer's `type`
- [x] Fault injection: mock models `gibberish`, `loop`, `leaky`, `foreign`, `empty`, `down`, `flaky`, demo config `examples/realestate/evalkit.faults.mock.yaml`. Finding: the `leaky` model ranks 2nd on quality (0.61) because correctness scores ignore leaked template tokens; only `sanity` catches it
- [x] Provider retry policy made explicit and tested against a local stub server (`tests/test_sanity.py`): 1 + `retries` (default 2) attempts on 5xx/429/timeout/connection errors with `backoff` × 1, 2, 4 s (max 8 s); other 4xx fail at once; non-JSON replies fail clearly; errors say "after N attempts". No model fallback, by design
- [x] Gate scorers: any scorer with `gate: true` must score 1 or the case scores 0 (`case_quality` in core; generic, not sanity-specific). `sanity` is a gate by default (`gate: false` = report only). `QUALITY_RULES` is part of the scorer version, so `--resume` rescores. Hard-example ranking unchanged (no real answer flagged); in the fault demo `leaky` drops from 2nd (0.61) to 0.00

## Phase 2: Pipelines & selection
- [x] Hardware-fit column (`core/hardware.py`: measured via Ollama `/api/ps` right after each target's pass, else `/api/show` or name-based estimate; `budgets.vram_gb` flags "too big"). The live Ollama path is untested until models are pulled
- [x] Run diff vs previous run (`report/diff.py`; auto baseline = previous run of the same project; flags dataset/scorer changes; per-case regressions). `report --baseline/--no-diff`
- [x] `evalkit calibrate export|score`: CSV sample (judge scores hidden from labelers), within-1 / pass agreement / correlation / bias, verdict, shown in report
- [x] Retries/backoff (provider `retries`, 429/5xx) + timeouts (`providers.<name>.timeout`, http target `timeout`)
- [x] Fixed key collisions: duplicate-content cases and identical-config targets (regression test added)

## Phase 3: Chatbot pack
- [x] Multi-turn case format (`history` on Case); model/rag targets send history; RAG retrieval uses recent user turns (`retrieval_query: history|last`); http body supports `"{history}"`; `chatbot` pack
- [x] Persona simulation (dataset level): `followup` generation type with conversation history, `generator.personas` cycled across cases, shown in review. A live persona-vs-bot simulator is not built
- [x] Tone/policy scorers (`tone`, `policy` with `rules`, `must_not_contain` with `re:` regex); judges see the conversation
- [x] `examples/realestate/evalkit.chatbot.mock.yaml` + `chat.jsonl` run end to end

## Phase 4: Breadth
- [ ] DeepEval/Ragas optional scorer plugins
- [ ] Hosted provider presets verified
- [ ] Optional review UI

## Phase 5: Multimodal
- [ ] Image loaders (OCR / vision)
- [ ] Audio loaders (transcription)
