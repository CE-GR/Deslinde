# Gemini in the agentic review workflow

The agent is optional. The judging command enables it in `auto` mode only when `GEMINI_API_KEY` is set. The local auditor works without credentials. When Gemini is enabled, the provider receives the selected claim, paper/supplement excerpts, table schemas, and, if requested by the agent, five sample rows. Calculations on the complete dataset run locally.

The Gemini pilot produced no additional fully verified claims. See [Models and sources](MODELS_AND_SOURCES.md).

## Configuration

The key is read from `GEMINI_API_KEY`; the model can be configured through `GEMINI_MODEL`. The key is never saved in source code, logs, reports, or serialized requests. `telemetria.json` attributes time, tokens, and estimated costs to each paper and flags errors with unknown usage. In Bash, set the key without recording it in shell history:

```bash
read -rsp 'Gemini API key: ' GEMINI_API_KEY; echo
export GEMINI_API_KEY
export GEMINI_MODEL=gemini-3-flash-preview
```

The `echo` adds a newline without printing the key. Remove the variable with `unset GEMINI_API_KEY` when finished.

```bash
python review.py \
  --input /path/to/collection \
  --output output/gemini-new \
  --retriever bm25 \
  --agent gemini \
  --agent-max-claims 3 \
  --agent-max-calls 12 \
  --agent-budget-usd 0.5
```

The advanced `deslinde_cli.py` entry point also supports `--agent-max-steps` and repeated `--agent-claim 'paper_id:number'` flags for fixed pilots. Without an explicit selection, the agent selects eligible unresolved claims up to the configured limit. This is not a review of every unresolved claim. With no key, the auditor records `skipped_missing_key` and finishes locally. `--no-llm` on the advanced entry point is incompatible with enabling Gemini.

Generation with `gemini-3-flash-preview` was tested during development. `gemini-3.1-pro-preview` returned HTTP 429 with zero quota. The program does not enable billing or silently substitute models. Using Pro requires quota for that model.

## Bounded tools

| Agent action | Actual execution |
|---|---|
| `search_local` | Search passages within the paper folder using BM25. |
| `read_source` | Read a fragment from a registered source identifier. |
| `inspect_table` | Return column names and five rows, explicitly labeled as a sample. |
| `calculate_range` | Validate the proposal and run the implemented grouped-sensitivity operator. |
| `review_binomial` | Check fields, citations, counts, and hypotheses; calculate a conditional P-value if valid. |
| `finish` | Record a proposed diagnosis and missing inputs. |

The agent sees each tool result before choosing its next step. It cannot execute arbitrary code, search the web, or edit files. Cited resources are kept in a separate queue; this agent does not download them.

## What can change a verdict

Only the range executor can change a whole-claim verdict, when its independent checks cover the entire original sentence. An additional unresolved clinical clause keeps the passage open. Code validates changes to numbers, sources, groups, and required inputs. Gemini's text, proposed hypotheses, and an admissible binomial contract do not independently certify a claim.

This agent reads structured and extracted text; it does not attach PDF images. It cannot implement arbitrary analyses proposed by Gemini. Its executable tools have a limited scope that requires specific validation before expansion.

## Records and costs

The report adds an agent-exploration section for each selected claim. `agente_gemini.json` summarizes the requested model, returned version, usage, limits, and verdict changes. `agente_gemini/*.json` preserves each proposal, request without authentication headers, consulted source, and executor result.

Costs are estimates based on recorded standard prices, including reasoning tokens. Actual billing is unknown because an account may use free quota or discounts. The local budget reserves maximum output size before a call; it does not configure a Google account spending limit. Production retries HTTP 408, 429, 500, 502, 503, and 504 up to twice, with exponential backoff and jitter capped at ten seconds per wait. Attempts count toward the global call limit. Exhausted retries and transport errors preserve the local review. Authentication errors are not retried. The low-level client defaults to zero retries; the production agent configures two.

[Generation API](https://ai.google.dev/api/generate-content), [structured output](https://ai.google.dev/gemini-api/docs/structured-output), and [pricing](https://ai.google.dev/gemini-api/docs/pricing) were consulted during development on December 8, 2026. The client uses Python's standard library and the auditor's dependencies; no additional SDK is required.
