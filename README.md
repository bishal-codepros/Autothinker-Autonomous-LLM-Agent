# Qwen Autothinker

An autonomous AI agent that runs entirely on your local machine. Give it a topic and it will research, reason, and take notes on its own — no human input required once started.

It uses a local [Ollama](https://ollama.com/) model for inference and enforces structured JSON output so the agent reliably calls tools without regex hacks.

---

## How it works

The agent loops indefinitely, each iteration asking the model to return a JSON object:

```json
{
  "thought": "step-by-step reasoning",
  "action": "SEARCH | NOTE | RECALL | THINK",
  "argument": "tool input"
}
```

**Tools:**
| Tool | What it does |
|------|-------------|
| `SEARCH` | Web search via Tavily API |
| `NOTE` | Save text to FAISS + SQLite memory |
| `RECALL` | Retrieve relevant notes from memory |
| `THINK` | Reason without calling a tool |

Every N iterations the agent reflects on its progress and adjusts its plan. Repeated responses trigger a forced direction change.

---

## Requirements

- Python 3.13+
- [Ollama](https://ollama.com/) running locally
- A [Tavily](https://tavily.com/) API key (free tier works)

---

## Setup

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Pull the model**

```bash
ollama pull qwen2.5:7b
```

**3. Set your Tavily API key**

```bash
# Windows PowerShell
$env:TAVILY_API_KEY="your_key_here"

# macOS / Linux
export TAVILY_API_KEY="your_key_here"
```

---

## Running

```bash
python -m src.cli --seed "topic to explore" --hours 1
```

**All options:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--seed "topic"` | *(agent picks)* | Starting topic for the agent |
| `--hours 1.0` | `1.0` | How long to run |
| `--temp 0.7` | `0.7` | Model temperature — higher = more creative, lower = more focused |
| `--model qwen2.5:7b` | `qwen2.5:7b` | Any Ollama model name |
| `--fresh-memory` | off | Wipe all notes from memory before starting this run |
| `--clear-memory` | off | Wipe all notes from memory and exit immediately |

**Examples:**

```bash
# Run for 2 hours on quantum computing
python -m src.cli --seed "quantum computing" --hours 2

# Quick 5-minute test
python -m src.cli --seed "climate change" --hours 0.083

# Lower temperature for more focused reasoning
python -m src.cli --seed "machine learning" --temp 0.3 --hours 1

# Higher temperature for more creative exploration
python -m src.cli --seed "philosophy of mind" --temp 1.0 --hours 1

# Use a different model
python -m src.cli --seed "biology" --model llama3.2:3b --hours 1

# Start fresh on a new topic (clears all previous notes)
python -m src.cli --seed "renewable energy" --fresh-memory --hours 1

# Just clear memory without running
python -m src.cli --clear-memory
```

Stop at any time with `Ctrl+C` — the agent shuts down cleanly.

---

## Output

| Path | Contents |
|------|----------|
| `logs/run_YYYYMMDD.txt` | Per-iteration action log |
| `logs/error_YYYYMMDD.txt` | Errors only |
| `output/llm_responses/YYYYMMDD/llm_run_HHMMSS.md` | Raw LLM output per run |
| `memory/notes.sqlite` | Saved notes (persistent across runs) |
| `memory/faiss.index` | Vector index for semantic recall |

---

## Project structure

```
qwen_autothinker/
├── qwen_autothinker/
│   ├── config.py         # All settings: model, prompts, JSON schema, paths
│   ├── controller.py     # Main agent loop, tool dispatch, loop detection
│   ├── cli.py            # Argument parsing and entry point
│   ├── tools.py          # SEARCH, NOTE, RECALL implementations
│   ├── memory.py         # FAISS + SQLite memory backend
│   └── logger_setup.py   # Logging configuration
├── tests/
│   ├── test_controller.py  # JSON parsing, loop detection, context trimming
│   └── test_tools.py       # Web search tool tests
├── requirements.txt
└── pyproject.toml
```

---

## Running tests

```bash
pytest
```
