# Results: hard example (Harbor Point Realty)

Seven local setups were each asked 53 tricky questions about a fictional real-estate firm's 26 documents. This page records that run. Everything ran on one laptop GPU (RTX 4070 Laptop, 8 GB) through Ollama, and no data left the machine.

- **Run:** 2026-12-09, a fresh run with `--no-cache` so every answer and grade was regenerated. It took 20 minutes.
- **Judge:** `ollama/llama3.1:8b`.
- **Overall score:** 70% quality, 20% latency, 10% cost.
- **Latency budget:** 1 s at p50. A setup gets full speed marks within it.
- **Files here:**
  - [report.html](report.html): the full report. Download it and open it in a browser.
  - [summary.json](summary.json): the aggregated numbers.
  - [results.jsonl](results.jsonl): every answer with its scores and retrieved passages.
  - [run_meta.json](run_meta.json): the config and hardware.

## Leaderboard

All setups use 4 retrieved chunks of 600 characters.

| # | Setup | Model | Retrieval | Score | Quality | p50 | p95 | VRAM | Errors |
|---|---|---|---|---|---|---|---|---|---|
| 1 | llama3.2-3b | llama3.2:3b | hybrid (BM25 + embeddings, prefixed) | **0.97** | **0.96** ±0.01 | 0.56 s | 0.95 s | 2.6 GB | 0 |
| 2 | llama-embed-noprefix | llama3.2:3b | embeddings, no prefix | 0.96 | 0.95 ±0.01 | 0.58 s | 0.92 s | 2.6 GB | 0 |
| 3 | llama-bm25 | llama3.2:3b | BM25 keyword search | 0.96 | 0.95 ±0.02 | 0.54 s | 0.93 s | 2.6 GB | 0 |
| 4 | qwen3-4b-instruct | qwen3:4b-instruct | hybrid | 0.96 | 0.94 ±0.02 | 0.62 s | 2.10 s | 3.2 GB | 0 |
| 5 | llama-embed-prefix | llama3.2:3b | embeddings, `search_query:` / `search_document:` prefixes | 0.94 | 0.92 ±0.03 | 0.59 s | 0.92 s | 2.6 GB | 0 |
| 6 | gemma3-4b | gemma3:4b | hybrid | 0.93 | 0.90 ±0.03 | 0.72 s | 1.21 s | 2.9 GB | 0 |
| 7 | qwen3-4b | qwen3:4b (thinking) | hybrid | 0.77 | 0.90 ±0.03 | 5.00 s | 23.56 s | 3.2 GB | 3 empty |

Quality is the weighted mean of these checks:
- answer correctness (judge, weight 2)
- faithfulness to the retrieved text (judge, 1.5)
- required facts present (1)
- refusing unanswerable questions (1)
- forbidden text absent (0.5)

`sanity` is a gate: a broken answer scores 0. No answer in this run was flagged. ± is the standard error, so gaps smaller than that are noise.

## Where setups fail (quality by question type)

| Question type | llama3.2 hybrid | llama BM25 | llama embed (no prefix) | llama embed (prefix) | qwen3 instruct | gemma3 | qwen3 thinking |
|---|---|---|---|---|---|---|---|
| superseded (old vs current policy) | 0.89 | 0.78 | 0.92 | 0.71 | 0.92 | **0.60** | 0.64 |
| exception | 0.98 | 0.93 | 0.98 | 0.88 | 0.93 | 0.85 | 0.73 |
| distractor (look-alike branches) | 0.98 | 0.98 | 0.98 | 1.00 | 1.00 | **0.81** | 1.00 |
| table lookups | 0.89 | 0.88 | 0.85 | 0.83 | 0.78 | 0.94 | 0.81 |
| aggregation (filter across rows) | 0.83 | 1.00 | 0.76 | **0.53** | 0.73 | 1.00 | 1.00 |
| arithmetic | 0.92 | 0.92 | 0.92 | 0.92 | 1.00 | 0.81 | 0.97 |
| multi-document | 0.97 | 0.94 | 0.89 | 0.92 | 0.90 | 0.94 | **0.67** |
| negation / policy refusals | 1.00 | 1.00 | 1.00 | 0.81 | 1.00 | 0.96 | 1.00 |
| long document (DOCX handbook) | 0.96 | 0.96 | 0.96 | 0.96 | 1.00 | 1.00 | 0.96 |
| tempting unanswerable | 1.00 | 1.00 | 1.00 | 1.00 | 0.93 | 0.93 | 0.93 |

## Findings

1. **llama3.2:3b with hybrid retrieval is the best fit here.** It has the top quality (0.96), answers in under a second (0.56 s typical) and uses the least memory (2.6 GB). It is the only setup with no weak question type below 0.83.
2. **Turn off thinking for this kind of RAG.** Thinking qwen3 writes about 475 reasoning tokens per answer, which makes it 8× slower (5.0 s, worst case 26 s). Three times it ran out of its 2048-token limit and returned nothing, and it scored no better. The non-thinking `qwen3:4b-instruct` gets 0.94 in 0.62 s. With Ollama's `qwen3:4b`, thinking can't be switched off: `think: false`, `/no_think` and `reasoning_effort` all have no effect.
3. **Retrieval matters as much as the model on table questions.** BM25 handles "which listings in Bayview are under $600k" perfectly (aggregation 1.00), while prefixed embeddings manage 0.53. Hybrid search gets most of both.
4. **nomic's search prefixes did not help on this corpus.** Embeddings without prefixes scored 0.95, against 0.92 with them, and did better on superseded policies (0.92 vs 0.71).
5. **gemma3 confuses old and current policies, and similar-looking branches.** For example, it quotes the superseded $7,500 minimum commission, and says the Northshore branch is open on Mondays when it is closed.
6. **Latency was mostly a measurement bug, now fixed.** Earlier runs showed 2.6–5.8 s per answer. Of that, 2 s per request came from `localhost` trying IPv6 first on Windows, which is now fixed by using `127.0.0.1`. Real latency is 0.5–0.7 s, and the full run went from 78 minutes to 20.

| Setup | p50 before the fix | p50 now |
|---|---|---|
| llama3.2 hybrid | 5.2 s | 0.56 s |
| llama BM25 | 3.7 s | 0.54 s |
| gemma3 | 3.1 s | 0.72 s |
| qwen3 instruct | 2.6 s | 0.62 s |
| qwen3 thinking | 17.5 s | 5.00 s |

## Known limits

- **Judge error on superseded policies.** The 8B judge still scores the correct current $9,000 minimum as "unfaithful" when the superseded $7,500 also appears in the retrieved text. Run `evalkit calibrate` or use a larger judge before trusting faithfulness on those cases.
- **Single measurement.** Latency is from one run on a laptop GPU. An earlier run measured thinking qwen3 at 2× different speeds, so treat small latency gaps as noise.
- **Tied setups.** The top four setups are within one standard error of each other on quality, so the leaderboard order among them is not significant. The clear separations are the bottom three: llama with prefixed embeddings, gemma3 and thinking qwen3.
- **Fictional data.** The corpus and questions are fictional sample data built to be hard. A client's own documents will give different numbers.

## Reproduce

```bash
ollama pull llama3.2:3b qwen3:4b qwen3:4b-instruct gemma3:4b llama3.1:8b nomic-embed-text
.venv\Scripts\python -m evalkit run examples/harborpoint-hard/evalkit.ollama.yaml --no-cache
```
