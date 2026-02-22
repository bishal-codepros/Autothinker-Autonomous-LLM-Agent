# Qwen Autothinker — Revival Design
**Date:** 2026-02-22
**Status:** Approved

---

## Research Question

> Can a lightweight local LLM (running via Ollama) genuinely self-direct — deciding its own goals, using tools, and building persistent memory — without any human input after launch?

---

## What Failed Originally (May 2025)

1. **`qwen2.5:3b` too small** — 3B params can't reliably follow structured tool-call syntax
2. **Regex-based parsing too fragile** — free-form `SEARCH("query")` output breaks constantly
3. **Loop detection too aggressive** — `LOOP_HASH_PATIENCE = 2` fires on legitimate paraphrasing
4. **Hardcoded seed word** — `"Nuclear"` baked into `run_loop()`, not configurable
5. **Outdated, unoptimized code** — modules written quickly, not production-quality

---

## Approach: Clean Rewrite of Core Modules

Not a patch. Modules are rewritten cleanly where outdated. Architecture (3-tool loop + FAISS/SQLite memory) stays — it was the right design.

---

## Key Design Decisions

### 1. Structured JSON Output (replaces regex)
Use Ollama's native `format` parameter to enforce a JSON schema on every response:

```json
{
  "thought": "string — the model's reasoning",
  "action": "SEARCH | NOTE | RECALL | THINK",
  "argument": "string — tool input, or empty for THINK"
}
```

- `THINK` = no tool invoked, pure reasoning step
- Eliminates all regex fragility
- Works reliably on models as small as 7B

### 2. Default Model → `qwen2.5:7b`
- Stays true to the Qwen theme
- 7B has significantly better instruction-following than 3B
- Runs on most machines (8GB VRAM or CPU offload)
- Fully overridable via `--model` CLI arg

### 3. Configurable Seed via CLI
- `--seed "nuclear energy"` — agent starts from this topic
- `--seed ""` (default) — agent picks its own starting point
- Removes hardcoded `"Nuclear"` from `run_loop()`

### 4. Loop Detection Tuned
- `LOOP_HASH_PATIENCE`: 2 → 6
- Small models paraphrase; 2 was firing on legitimate variation
- 6 catches real semantic loops without false positives

### 5. Token Tracking via Ollama Response
- Remove `tiktoken` dependency entirely
- Use `eval_count` field from Ollama's response JSON for token tracking
- Simpler, more accurate for the actual model being used

### 6. Rich Console Output
- `rich` is already a dependency but unused — activate it
- Live panel: iteration count, last thought, last action, notes saved, token count
- Makes the experiment observable in real time

### 7. Resource Management
- `memory.close()` called in `finally` block in `cli.py`
- `RESPONSE_LOG_DIR` uses `os.path.join()` (was hardcoded Windows backslash)

### 8. System Prompt — Rewritten for JSON Mode
- Shorter, explicit JSON schema instructions
- Small models perform better with concise, unambiguous prompts
- Reflection trigger language updated to match new schema

---

## Architecture (Unchanged)

```
cli.py
  └── Controller (controller.py)
        ├── Ollama API — streaming, JSON format
        ├── tools.py — web_search(), save_note(), recall()
        └── memory.py — FAISS (semantic) + SQLite (raw notes)
```

---

## Files & Scope

| File | Action |
|---|---|
| `config.py` | Rewrite — new defaults, os.path.join paths, remove tiktoken |
| `controller.py` | Rewrite — JSON parsing, rich panel, Ollama token tracking |
| `cli.py` | Rewrite — add `--seed`, `--model`, proper resource cleanup |
| `logger_setup.py` | Clean up — remove dead code |
| `tools.py` | Untouched — correct as-is |
| `memory.py` | Untouched — correct as-is |
| `requirements.txt` | Remove `tiktoken`, verify all deps used |
| `pyproject.toml` | Add actual dependencies |

---

## Success Criteria

A successful run (`make run HOURS=1 SEED="nuclear energy"`) should:
1. Stream thoughts continuously in a readable rich console
2. Execute at least one `SEARCH` and one `NOTE` within 10 iterations
3. Show coherent, non-looping self-directed reasoning
4. Populate `memory/notes.sqlite` with rows
5. Write full LLM responses to `output/llm_responses/`
6. Gracefully handle `Ctrl+C` and close all resources

---

## Out of Scope

- Evaluation/scoring layer (future iteration)
- Multi-model comparison framework (future iteration)
- Web UI or dashboard
- Any cloud API fallback
