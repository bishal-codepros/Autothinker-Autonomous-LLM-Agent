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
python -m qwen_autothinker --seed "topic to explore" --hours 1
```

**All options:**

```
--hours   How long to run (default: 1.0)
--temp    Model temperature (default: 0.7)
--model   Ollama model name (default: qwen2.5:7b)
--seed    Starting topic — if omitted, the agent picks its own
```

**Examples:**

```bash
# Run for 2 hours on quantum computing
python -m qwen_autothinker --seed "quantum computing" --hours 2

# Quick 5-minute test
python -m qwen_autothinker --seed "climate change" --hours 0.083

# Let the agent decide its own topic
python -m qwen_autothinker --hours 1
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
