# LLM Token Accounting and Cost Evaluation

How the sentence-generation comparison platform measures token consumption, compares **OpenAI GPT-4.1** and **Google Gemini 2.5-flash**, and supports cost-aware model selection.

**Scope:** The codebase implements **token metering, latency tracking, and statistical aggregation** — not automatic USD billing. Dollar cost is derived offline by multiplying recorded token counts by a provider price card. That keeps the pipeline provider-agnostic and avoids hard-coding rates that change over time.

---

## 1. What We Measure and Why


| Dimension          | Metrics                                                                     | Role in cost evaluation                                          |
| ------------------ | --------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| **Billable usage** | `input_tokens`, `output_tokens`, `thinking_tokens` (Gemini), `total_tokens` | Direct input to inference spend                                  |
| **Efficiency**     | Tokens per lesson, tokens per sentence                                      | Normalizes cost across variable `n_sentences` and summary length |
| **Operations**     | `latency_seconds`, rate-limit sleeps, retry backoff                         | Wall-clock batch cost; separate from token billing               |


**Turn** = one `generate_sentences()` call for one dataset row. In the default comparison mode, each lesson triggers **two turns** (Gemini + OpenAI in parallel), so evaluation cost is roughly the sum of both providers per index.

---

## 2. End-to-End Data Flow

```
dataset.csv row
    │
    ▼
ModelComparison.generate_parallel()          [app_comparison.py]
    ThreadPoolExecutor(max_workers=2)
      ├─ GeminiModel.generate_sentences()    ← user --prompt file
      └─ OpenAIModel.generate_sentences()    ← fixed prompts/main_prompt.txt
    │
    ▼
report_generation_status()                   [status_reporter.py]  — per-turn console
    │
    ▼
save_individual_results()
    gemini_result_{idx:03d}.json
    openai_result_{idx:03d}.json             — token_usage inside generation_result
    │
    ▼
_calculate_token_stats(results, 'gemini'|'openai')   — end-of-run means & totals
save_summary_to_file() → model_comparison_summary_{timestamp}.txt
json.dump → detailed_results_{timestamp}.json
    │
    ▼ (optional, offline)
llm_analysis.py                              — reload JSON folder, CSV export
```

**Key modules:** `src/models/gemini_model.py`, `src/models/openai_model.py`, `src/app_comparison.py`, `src/reporting/status_reporter.py`, `src/reporting/reporter.py`, `quantitative_compare/scripts/llm_analysis.py`

---

## 3. Token Extraction (Per Provider)

### 3.1 Google Gemini 2.5-flash

**Client selection** (`GeminiModel.__init__`):

- Prefers **Google GenAI SDK** (`google_genai.Client(vertexai=True, ...)`) when available — enables `thinking_config`.
- Falls back to **Vertex AI SDK** (`GenerativeModel("gemini-2.5-flash")`) if GenAI init fails.

**Generation config** (GenAI path):

- `thinking_config=ThinkingConfig(thinking_budget=1024)`
- `max_output_tokens=4096`, `temperature=0.9`, `top_p=0.8`
- `response_mime_type="application/json"`

**Token sources:**

1. **Primary:** `response.usage_metadata` after each call, mapped to a normalized dict:


| Our field         | API fields (fallback order)                                                                |
| ----------------- | ------------------------------------------------------------------------------------------ |
| `input_tokens`    | `prompt_token_count`, `promptTokenCount`                                                   |
| `output_tokens`   | `candidates_token_count`, `candidatesTokenCount`                                           |
| `thinking_tokens` | `thinking_token_count`, `thinkingTokenCount`, `thoughts_token_count`, `thoughtsTokenCount` |
| `total_tokens`    | `total_token_count`, `totalTokenCount`                                                     |


1. **Pre-call fallback:** If GenAI SDK is active, `genai_client.models.count_tokens(model, contents=prompt)` may run before generation. If post-call `input_tokens` is still `None`, the pre-count is used.

**Thinking tokens:** With `thinking_budget=1024`, Gemini can consume internal reasoning tokens that are tracked separately from visible JSON output. These count toward provider billing and can contribute to `MAX_TOKENS` failures when output budget is exhausted.

**Rate limiting:** `min_request_interval = 2.0` seconds between Gemini calls.

**Errors:** On failure, `_empty_token_usage()` returns all `None` fields, but partial `usage_metadata` may still exist on blocked/truncated responses (e.g. safety filter or `MAX_TOKENS`). `status_reporter.py` prints `total_tokens` on failures when available.

### 3.2 OpenAI GPT-4.1

**API call:** `client.chat.completions.create(model="gpt-4.1", max_tokens=4096, temperature=0.9, top_p=1)`

**Token source:** `response.usage`:

- `prompt_tokens` → `input_tokens`
- `completion_tokens` → `output_tokens`
- `total_tokens` → `total_tokens`

No thinking-token dimension. On `JSONDecodeError`, the code still copies `usage` from the response if present.

**Rate limiting:** `min_request_interval = 1.0` second between OpenAI calls.

**Retries (both models):** Up to 3 attempts with exponential backoff (`base_delay=5`, delay `5 * 2^attempt`) on quota/rate-limit errors. Retry attempts are not separately tagged in `token_usage`; the final returned dict reflects the last attempt.

### 3.3 Prompt construction and comparison asymmetry

Prompts are built in `create_prompt()` (`prompt_loader.py`) by replacing placeholders: `{n_sentences}`, `{max_words}`, `{topic}`, `{lesson_summary}`, `{cefr_level}`.


| Model  | Prompt template                                               | Notes              |
| ------ | ------------------------------------------------------------- | ------------------ |
| OpenAI | Always `prompts/main_prompt.txt` (ground truth)               | ~19.5 KB file size |
| Gemini | User-specified via `--prompt` (e.g. `gemini_improved_v4.txt`) | ~28.8 KB for V4    |


**Implication:** Higher Gemini `input_tokens` in side-by-side summaries reflect both the model and the longer engineered prompt — not a controlled A/B on identical prompts. For fair model-only cost comparison, use the same template or subtract measured template overhead.

---

## 4. Persistence Schema

Each lesson produces two JSON files under `sentences_gen_results/{prompt_name}_results/`:

```json
{
  "lesson_data": { "cefr_level": "C1", "topic": "...", "n_sentences": 14, ... },
  "generation_result": {
    "success": true,
    "sentences": ["..."],
    "model": "gemini",
    "latency_seconds": 6.25,
    "token_usage": {
      "input_tokens": 6261,
      "output_tokens": 182,
      "thinking_tokens": 876,
      "total_tokens": 7319
    }
  },
  "evaluations": { ... }
}
```

OpenAI results omit `thinking_tokens`. This schema is the **source of truth** for all downstream cost analysis.

### Resume behavior

`ModelComparison.run_evaluation()` scans for existing `gemini_result_*.json` + `openai_result_*.json` pairs and skips those indices. Reloaded results are merged into the final `results` list for aggregation.

- **Token totals** in `_calculate_token_stats()` include resumed + newly generated successful turns.
- **Latency stats** on the model instance (`latency_stats` via `update_latency_stats()`) only increment for API calls in the **current process** — after a resume, summary latency call counts may be lower than token sample counts.

---

## 5. Aggregation and Comparison

### 5.1 `_calculate_token_stats()` (`app_comparison.py`)

Called at end of `main()` for both models:

```python
# Only successful generations with non-empty token_usage
if model_result.get('success') and token_usage:
    token_data.append(token_usage)
```

For each dimension with non-`None` values, computes:

- `input_mean`, `input_total`
- `output_mean`, `output_total`
- `thinking_mean`, `thinking_total` — only if any `thinking_tokens > 0`
- `total_mean`, `total_total`

Passed to `save_summary_to_file()` along with `gemini_stats` / `openai_stats` from `get_latency_stats()`.

### 5.2 Summary file output (`reporter.py`)

`model_comparison_summary_*.txt` includes:

- Quality metrics (repetitiveness, structure) per model
- **Latency block:** calls, avg/min/max/total per model; speed ratio `openai_avg / gemini_avg`
- **Token block:** mean and total per dimension (as printed in production V4 run below)

`generate_comparison_csv()` exports quality metrics side-by-side but **does not include token columns** — use `llm_analysis.py` CSV for token-aware spreadsheets.

### 5.3 Offline analysis (`llm_analysis.py`)

`LLMAnalyzer.load_json_files()`:

- Loads all `*.json` except `detailed_results.json`
- **Skips** files where `generation_result.success` is false
- Extracts `input_tokens`, `output_tokens`, `thinking_tokens`, `total_tokens`, `latency_seconds` into a pandas DataFrame

`create_comparison_tables()`:

- Prints overall token and latency stats **by model** (mean ± std, min/max for latency, sums for tokens)
- Prints quality metrics **by CEFR level** — token/latency are intentionally **not** stratified by CEFR in this module (comment in code: "Overall - not broken down by CEFR")

`save_results()` writes detailed CSV and `{run}_summary.csv` for CEFR quality aggregates.

### 5.4 Per-turn console (`status_reporter.py`)

After each lesson pair:

```
✅ Gemini: Success (14 sentences) - 6.25s (avg: 6.50s) | Tokens: in=6261, out=182, thinking=876, total=7319
✅ OpenAI: Success (14 sentences) - 3.27s (avg: 5.80s) | Tokens: in=4350, out=171, total=4521
```

Failures surface `total_tokens` when present (useful for `MAX_TOKENS` debugging).

---

## 6. Deriving Dollar Cost (Offline)

The repository stops at token precision. Apply provider rates externally:

```
cost_per_turn =
    (input_tokens  × rate_input)
  + (output_tokens × rate_output)
  + (thinking_tokens × rate_thinking)    # Gemini only, per your contract

cost_per_sentence = cost_per_turn / len(sentences)     # when success
dual_model_cost(i) = cost_gemini(i) + cost_openai(i)
```

Use `total_tokens` as a sanity check against the sum of components when the provider guarantees additive metadata.

**Audit identity (when validating a run):**

```
Gemini:  total ≈ input + output + thinking
OpenAI:  total ≈ input + output
```

---

## 7. Production Run Results (V4, ~997 lessons)

From `sentences_gen_results/gemini_improved_v4_results/model_comparison_summary_1762934664.txt`:


| Metric                   | Gemini        | OpenAI        |
| ------------------------ | ------------- | ------------- |
| Successful generations   | 996 / 997     | 996 / 997     |
| Mean input tokens        | 6,254         | 4,441         |
| Mean output tokens       | 234           | 243           |
| Mean thinking tokens     | 891           | —             |
| Mean total tokens / turn | **7,379**     | **4,683**     |
| Run total tokens         | **7,349,903** | **4,664,596** |


**Interpretation:**

- Gemini uses **~57% more total tokens per successful turn** than OpenAI in this configuration.
- Thinking tokens: `887,450 / 7,349,903 ≈ 12.1%` of all Gemini tokens — invisible without explicit instrumentation.
- Input dominates both models: Gemini input ≈ 84.8% of total; OpenAI input ≈ 94.8% of total.
- Combined dual-model evaluation: **~12.0M tokens** for ~997 lessons.
- Mean output tokens are similar (~234 vs ~243); the gap is driven mainly by larger Gemini prompts and thinking tokens.

**Latency (same summary file):** Gemini 614 calls tracked in-session, avg 6.74s; OpenAI 614 calls, avg 6.06s. Call counts below 996 reflect resume/partial-session latency tracking, not missing token data.

---

## 8. Latency and Operational Cost

**Measurement:** `api_latency = time.time() - api_start_time` around each API call; stored as `latency_seconds` in JSON and accumulated in `latency_stats` on the model class.

**Additional wall-clock delays:**


| Layer             | Interval | Location                           |
| ----------------- | -------- | ---------------------------------- |
| Gemini rate limit | 2.0 s    | `GeminiModel.min_request_interval` |
| OpenAI rate limit | 1.0 s    | `OpenAIModel.min_request_interval` |
| Between lessons   | 1.0 s    | `run_evaluation()` after each pair |


For large batches (e.g. 1000 lessons), rate limiting adds substantial wall-clock time beyond API latency. `app_comparison.py` warns when `--samples > 20` and prompts for confirmation.

**Parallelism:** Gemini and OpenAI run concurrently per lesson (`ThreadPoolExecutor(max_workers=2)`), which reduces elapsed time but **does not reduce token cost** — both providers are billed every lesson.

---

## 9. Cost Optimization: Prompt Caching Experiment

Separate from the main pipeline: `cache_compare/app_gemini_cache.py`


| Mode         | Behavior                                                                                                     |
| ------------ | ------------------------------------------------------------------------------------------------------------ |
| **Baseline** | Full prompt sent each turn (same config as main `GeminiModel`)                                               |
| **Cached**   | Static template cached via `genai_client.caches.create()`; per-lesson variable XML passed as `contents` only |


Checks `usage_metadata.cached_content_token_count` on cache hits. Outputs `latency_compare.csv` (baseline vs cached latency per index). Does **not** write into main `sentences_gen_results` token summaries.

In-code note: cache benefit may be limited because lesson `topic` / `lesson_summary` differ each row; savings apply mainly to the repeated static instruction block.

---

## 10. Design Decisions


| Decision                                                  | Rationale (from implementation)                                                   |
| --------------------------------------------------------- | --------------------------------------------------------------------------------- |
| Provider `usage_metadata` / `usage` as source of truth    | Aligns with billing; no custom tokenizer to maintain                              |
| Separate `thinking_tokens` for Gemini                     | Required for accurate Gemini 2.5 cost; ~12% of tokens in V4 run                   |
| Persist tokens in every JSON file                         | Offline analysis without re-running inference                                     |
| Success-only summary aggregation                          | Keeps "cost per successful lesson" interpretable; failures still in per-file JSON |
| No hard-coded USD                                         | Price cards change; token counts are stable artifacts                             |
| Different prompts per model                               | Matches deployment intent (Gemini tuned vs OpenAI baseline), not pure benchmark   |
| `max_output_tokens=4096` both models                      | Reduces truncation waste and JSON parse failures                                  |
| Token stats overall, quality by CEFR in `llm_analysis.py` | Simpler cost overview; CEFR cost cuts available via exported CSV                  |


---

## 11. Limitations and Edge Cases


| Limitation                            | Detail                                                                 |
| ------------------------------------- | ---------------------------------------------------------------------- |
| No USD in code                        | Apply price card to JSON / `llm_analysis` CSV                          |
| Different prompts                     | Input token comparison is not model-only                               |
| Success-only `_calculate_token_stats` | Failed turns may still have consumed tokens — check individual JSON    |
| Resume vs latency                     | `latency_stats['calls']` may be < successful lesson count after resume |
| Retries not itemized                  | Multiple attempts on one index not broken out                          |
| `generate_comparison_csv`             | Quality only; no token columns                                         |
| `llm_analysis` skips failed JSON      | Failed-turn token waste not in analysis DataFrame                      |
| Cache experiment isolated             | Caching savings not in main cost rollup                                |


---

## 12. Reproduce

```bash
# Generate results + end-of-run token summary
python src/app_comparison.py \
  --samples 1000 \
  --prompt prompts/gemini_improved_v4.txt

# Inspect summary
# sentences_gen_results/gemini_improved_v4_results/model_comparison_summary_*.txt

# Offline token + quality analysis
cd quantitative_compare/scripts
python3 llm_analysis.py \
  --json-folder ../../sentences_gen_results/gemini_improved_v4_results \
  --output-dir ../results/run_v4_cost \
  --run-name v4_cost
```

---

## 13. Engineer Ownership

- Defined `token_usage` schema and integrated provider metadata with defensive field-name fallbacks
- Added Gemini `thinking_tokens` tracking and optional pre-call `count_tokens`
- Built `_calculate_token_stats()`, per-turn reporting (`status_reporter`), and summary persistence (`reporter.py`)
- Extended `llm_analysis.py` to aggregate tokens and latency alongside NLP quality metrics
- Ran production-scale (~997 lesson) dual-model batches; documented asymmetries for stakeholder interpretation
- Prototyped explicit prompt caching in `cache_compare/` for input-token reduction on Gemini

---

## Appendix: File Reference


| File                                           | Role                                                  |
| ---------------------------------------------- | ----------------------------------------------------- |
| `src/models/gemini_model.py`                   | Extract `usage_metadata`, thinking budget, rate limit |
| `src/models/openai_model.py`                   | Extract `response.usage`, rate limit                  |
| `src/app_comparison.py`                        | Orchestration, `_calculate_token_stats`, resume       |
| `src/reporting/status_reporter.py`             | Per-turn token/latency console                        |
| `src/reporting/reporter.py`                    | Summary `.txt` with token & latency blocks            |
| `quantitative_compare/scripts/llm_analysis.py` | Offline reload, CSV, console token tables             |
| `cache_compare/app_gemini_cache.py`            | Caching experiment (latency + cached token count)     |
| `sentences_gen_results/*/`                     | Per-turn JSON artifacts                               |


---

*Based on codebase review. Production figures from `gemini_improved_v4_results/model_comparison_summary_1762934664.txt` (generated 2025-11-12).*