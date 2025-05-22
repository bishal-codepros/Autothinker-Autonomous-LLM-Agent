Below is a **copy-paste-ready “super-prompt”** you can drop straight into Cursor’s *Task* box.
It tells the agent exactly what to scaffold: project layout, key Python modules, tool specs, memory backend, and run commands — all tuned for **Ollama + Qwen-2-7B-Chat (3 B)** on a single machine.

---

```text
# Cursor Task: Build an end-to-end autonomous-thinking agent
# ==========================================================
## 0. Summary
Create a Python application named **qwen_autothinker** that runs the local
Ollama model *qwen2.5:3b* in a self-prompting loop.
The agent starts from zero user input, decides its own goals, may call three
in-prompt tools, stores long-term notes locally, and logs every generated token
for later inspection.

## 1. High-level architecture
1. **controller.py** – main loop:
   - assemble prompt → call Ollama generate-stream API
   - parse tool commands SEARCH(), NOTE(), RECALL()
   - dispatch tools → feed *Observation* back into next loop
   - inject reflection every 50 cycles
2. **tools.py**
   - `web_search(query:str)->str`  (uses DuckDuckGo HTML + readability)
   - `save_note(text:str)->None`
   - `recall(query:str, k:int=5)->list[str]`
3. **memory.py**
   - FAISS vector index (sentence-transformers `all-MiniLM-L6-v2`)
   - raw note storage in **notes.sqlite** (id, text, ts, embedding BLOB)
4. **config.py**
   - constants, API urls, temperature, reflection_period
5. **logger_setup.py**
   - rotating file handler `logs/run_YYYYMMDD.txt`
   - each streamed chunk flushed immediately
6. **cli.py**
   - `python -m qwen_autothinker --hours 24 --temp 0.7`
7. **tests/** – pytest covering tool calls & memory read/write
8. **README.md** – quick-start, environment vars, safety notes
9. **requirements.txt**
```

faiss-cpu
sentence-transformers
duckduckgo-search>=4.0
rich
tqdm
requests

```
10. **Makefile** shortcuts: `make run`, `make lint`, `make test`

## 2. Prompt & tool syntax (hard-code into controller)
```

\[System]
You are Qwen, an autonomous AI. No human will converse with you.
Available tools (call exactly):

SEARCH("<query>")
NOTE("<text to store permanently>")
RECALL("<search phrase>")

Rules:

* Think step-by-step in plain text.
* Decide your own goals.
* Log all thoughts.
* Every 50 cycles summarise progress (reflection) and adjust plan.
* Avoid illegal, hateful, or disallowed content.

````

## 3. Ollama generate call
```python
resp = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "qwen2.5:3b",
        "prompt": prompt,
        "stream": True,
        "options": {"temperature": TEMPERATURE}
    },
    stream=True, timeout=3600
)
````

Write each `chunk["response"]` to both:

* console (`rich.print`)
* open log file (flush=True)

## 4. Parsing logic (regex)

* `SEARCH\("([^"]+)"\)`
* `NOTE\("([^"]+)"\)`
* `RECALL\("([^"]+)"\)`

Lines before the first tool tag are **thoughts**; keep them in dialogue.

## 5. Reflection trigger

```python
if iteration % REFLECTION_PERIOD == 0:
    dialogue.append({"role": "system",
                     "content": "## REFLECT on your progress so far."})
```

Store reflection via NOTE automatically.

## 6. Memory backend

* On every `NOTE`, embed → insert into SQLite and FAISS.
* On `RECALL`, embed query → FAISS top-k ids → fetch raw text.

Schema:

```sql
CREATE TABLE notes(
    id INTEGER PRIMARY KEY,
    ts DATETIME DEFAULT CURRENT_TIMESTAMP,
    text TEXT,
    embed BLOB
);
```

## 7. Safety & liveness

* Loop-hash: SHA256 of last assistant chunk; if same 8× in a row ⇒ force reflection.
* Context window: keep last 2 000 tokens; older dialogue summarized by
  `sentence_transformers.summarize()` (or simple ‘extractive’ top-n sentences).

## 8. Run scripts

```bash
make install    # pip install -r requirements.txt
make run HOURS=6 TEMP=0.65
```

Data folders created automatically:

```
logs/
memory/faiss.index
memory/notes.sqlite
```

## 9. Deliverables for this task

* Complete codebase as above
* Verified 1-hour pilot run log (`sample_log.txt`, \~5 MB)
* README with reproducibility checklist

## 10. Definition of done

Running `make run HOURS=1`:

* Streams thoughts continuously
* Executes at least one SEARCH and one NOTE
* `memory/notes.sqlite` gains rows
* `logs/run_*.txt` contains every token (including tool tags)

# End of specification

```

**Instructions to Cursor user:**
1. Paste everything above into the Cursor task input.
2. Click *Generate Project* (Cursor will scaffold code, tests, and docs).
3. After generation, open a terminal in the created repository and run `make install && make run HOURS=1`.
4. Inspect `logs/` and `memory/` to verify correct operation, then extend run time as desired.

This prompt supplies Cursor with all concrete requirements, file layout, APIs, and success criteria needed to deliver a working end-to-end autonomous-thinking agent.
```
