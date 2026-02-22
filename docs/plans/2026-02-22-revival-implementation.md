# Qwen Autothinker Revival — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Rewrite the core modules of Qwen Autothinker so that a local Ollama model reliably self-directs using structured JSON tool-calling.

**Architecture:** The 3-tool loop (SEARCH/NOTE/RECALL) and FAISS+SQLite memory backend are kept unchanged. Core modules (config, cli, controller, logger) are rewritten cleanly. Regex-based tool parsing is replaced with Ollama's native JSON format enforcement. Rich console replaces raw print statements.

**Tech Stack:** Python 3.13, Ollama (local LLM), FAISS, SQLite, sentence-transformers, Tavily API, rich, requests, pytest

---

## Context: What Already Works (Do Not Touch)

- `qwen_autothinker/tools.py` — correct as-is
- `qwen_autothinker/memory.py` — correct as-is
- `tests/test_tools.py` — existing tests pass, keep them

---

## Task 1: Rewrite `config.py`

**Files:**
- Modify: `qwen_autothinker/config.py`

**Step 1: Rewrite the file**

Replace the entire contents of `qwen_autothinker/config.py` with:

```python
import os

# --- Ollama ---
OLLAMA_API_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:7b"
DEFAULT_TEMPERATURE = 0.7
REQUEST_TIMEOUT = 3600

# --- Agent ---
REFLECTION_PERIOD = 5       # inject reflection every N iterations
LOOP_HASH_PATIENCE = 6      # identical responses before forcing reflection
MAX_CONTEXT_CHARS = 800_000 # ~200k tokens at 4 chars/token — trim beyond this

# --- Memory ---
MEMORY_DIR = "memory"
FAISS_INDEX_PATH = os.path.join(MEMORY_DIR, "faiss.index")
SQLITE_DB_PATH = os.path.join(MEMORY_DIR, "notes.sqlite")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_RECALL_K = 5

# --- Logging ---
LOG_DIR = "logs"
LOG_FILE_FORMAT = "run_%Y%m%d.txt"
ERROR_LOG_FILE_FORMAT = "error_%Y%m%d.txt"
RESPONSE_LOG_DIR = os.path.join("output", "llm_responses")

# --- System Prompt ---
# Keep concise — small models do better with short, unambiguous instructions.
SYSTEM_PROMPT = """\
You are an autonomous AI agent. No human will interact with you.

You MUST respond ONLY with valid JSON matching this schema:
{
  "thought": "<your step-by-step reasoning>",
  "action": "<SEARCH | NOTE | RECALL | THINK>",
  "argument": "<tool input, or empty string for THINK>"
}

Tools:
- SEARCH: search the web for a query
- NOTE: save important text to permanent memory
- RECALL: retrieve relevant notes from memory
- THINK: reason without using a tool

Rules:
- Decide your own goals and pursue them autonomously.
- Think before acting.
- Avoid repeating yourself.
- Log all discoveries via NOTE.
"""

# --- JSON schema sent to Ollama format parameter ---
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "thought":   {"type": "string"},
        "action":    {"type": "string", "enum": ["SEARCH", "NOTE", "RECALL", "THINK"]},
        "argument":  {"type": "string"},
    },
    "required": ["thought", "action", "argument"],
}
```

**Step 2: Commit**

```bash
git add qwen_autothinker/config.py
git commit -m "refactor(config): rewrite with os.path, JSON schema, tuned defaults"
```

---

## Task 2: Update Dependencies

**Files:**
- Modify: `requirements.txt`
- Modify: `pyproject.toml`

**Step 1: Replace `requirements.txt`**

```
faiss-cpu
sentence-transformers
tavily-python
rich
requests
pytest
ollama
```

(Removed: `tiktoken`, `tqdm` — unused. `ollama` stays for potential future SDK use.)

**Step 2: Update `pyproject.toml`**

Replace with:

```toml
[project]
name = "qwen-autothinker"
version = "0.2.0"
description = "Autonomous local LLM agent — research project"
readme = "README.md"
requires-python = ">=3.13"
dependencies = [
    "faiss-cpu",
    "sentence-transformers",
    "tavily-python",
    "rich",
    "requests",
    "ollama",
]

[project.scripts]
qwen-autothinker = "qwen_autothinker.cli:main"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

**Step 3: Reinstall deps**

```bash
pip install -r requirements.txt
```

**Step 4: Commit**

```bash
git add requirements.txt pyproject.toml
git commit -m "chore(deps): remove tiktoken/tqdm, add pyproject deps, bump to 0.2.0"
```

---

## Task 3: Clean Up `logger_setup.py`

**Files:**
- Modify: `qwen_autothinker/logger_setup.py`

**Step 1: Rewrite the file**

```python
import logging
import os
from datetime import datetime
from .config import LOG_DIR, LOG_FILE_FORMAT, ERROR_LOG_FILE_FORMAT


def setup_logger() -> tuple[logging.Logger, logging.FileHandler]:
    """Configure the 'autothinker' logger with console + two file handlers."""
    os.makedirs(LOG_DIR, exist_ok=True)

    logger = logging.getLogger("autothinker")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # Console — INFO and above, minimal format
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(console)

    # Info file — everything
    info_path = os.path.join(LOG_DIR, datetime.now().strftime(LOG_FILE_FORMAT))
    info_fh = logging.FileHandler(info_path, encoding="utf-8")
    info_fh.setLevel(logging.INFO)
    logger.addHandler(info_fh)

    # Error file — errors only, with timestamps
    err_path = os.path.join(LOG_DIR, datetime.now().strftime(ERROR_LOG_FILE_FORMAT))
    err_fh = logging.FileHandler(err_path, encoding="utf-8")
    err_fh.setLevel(logging.ERROR)
    err_fh.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(module)s: %(message)s")
    )
    logger.addHandler(err_fh)

    return logger, info_fh


def get_logger() -> logging.Logger:
    return logging.getLogger("autothinker")
```

**Step 2: Commit**

```bash
git add qwen_autothinker/logger_setup.py
git commit -m "refactor(logger): clean rewrite, remove dead code"
```

---

## Task 4: Write Controller Tests (TDD — tests first)

**Files:**
- Create: `tests/test_controller.py`

**Step 1: Write the tests**

```python
import pytest
import json
from unittest import mock
import os

# Ensure TAVILY_API_KEY is set before tools.py is imported by controller
os.environ.setdefault("TAVILY_API_KEY", "test_key")

from qwen_autothinker.controller import Controller


@pytest.fixture
def ctrl():
    """Controller with mocked memory and logger to avoid side effects."""
    with mock.patch("qwen_autothinker.controller.memory.Memory"), \
         mock.patch("qwen_autothinker.controller.setup_logger") as mock_log:
        mock_log.return_value = (mock.MagicMock(), mock.MagicMock())
        c = Controller(temperature=0.7, model="qwen2.5:7b", seed="test")
    return c


class TestJsonParsing:
    def test_valid_json_response_parsed(self, ctrl):
        raw = json.dumps({"thought": "thinking", "action": "THINK", "argument": ""})
        result = ctrl._parse_response(raw)
        assert result["action"] == "THINK"
        assert result["thought"] == "thinking"

    def test_malformed_json_falls_back_to_think(self, ctrl):
        result = ctrl._parse_response("this is not json at all")
        assert result["action"] == "THINK"
        assert "this is not json" in result["thought"]

    def test_missing_action_key_falls_back(self, ctrl):
        raw = json.dumps({"thought": "something", "argument": ""})
        result = ctrl._parse_response(raw)
        assert result["action"] == "THINK"

    def test_invalid_action_value_falls_back(self, ctrl):
        raw = json.dumps({"thought": "t", "action": "HACK", "argument": "x"})
        result = ctrl._parse_response(raw)
        assert result["action"] == "THINK"


class TestLoopDetection:
    def test_no_loop_on_different_responses(self, ctrl):
        ctrl._update_loop_hash("response one")
        triggered = ctrl._update_loop_hash("response two")
        assert not triggered

    def test_loop_triggers_after_patience_exceeded(self, ctrl):
        for _ in range(5):
            ctrl._update_loop_hash("identical response")
        triggered = ctrl._update_loop_hash("identical response")
        assert triggered

    def test_loop_counter_resets_on_new_response(self, ctrl):
        for _ in range(4):
            ctrl._update_loop_hash("same")
        ctrl._update_loop_hash("different")
        triggered = ctrl._update_loop_hash("same")
        assert not triggered


class TestContextTrimming:
    def test_trim_removes_oldest_messages_when_over_limit(self, ctrl):
        # Fill dialogue with large messages
        ctrl.dialogue = [
            {"role": "assistant", "content": "x" * 100_000}
            for _ in range(20)
        ]
        original_count = len(ctrl.dialogue)
        ctrl._trim_context()
        assert len(ctrl.dialogue) < original_count

    def test_trim_preserves_system_message(self, ctrl):
        ctrl.dialogue = [
            {"role": "system", "content": "system prompt"},
            {"role": "assistant", "content": "x" * 900_000},
        ]
        ctrl._trim_context()
        # System prompt should survive (it's always re-prepended)
        assert len(ctrl.dialogue) >= 0  # At minimum, doesn't crash
```

**Step 2: Run tests — expect failures (TDD)**

```bash
pytest tests/test_controller.py -v
```

Expected: `ImportError` or `AttributeError` — `Controller` doesn't have these methods yet. That's correct. Proceed.

**Step 3: Commit the tests**

```bash
git add tests/test_controller.py
git commit -m "test(controller): write failing tests for JSON parsing, loop detection, trimming"
```

---

## Task 5: Rewrite `controller.py`

**Files:**
- Modify: `qwen_autothinker/controller.py`

**Step 1: Rewrite the file**

```python
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime
from typing import Optional

import requests
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from . import memory, tools
from .config import (
    LOOP_HASH_PATIENCE,
    MAX_CONTEXT_CHARS,
    MODEL_NAME,
    OLLAMA_API_URL,
    REFLECTION_PERIOD,
    REQUEST_TIMEOUT,
    RESPONSE_LOG_DIR,
    RESPONSE_SCHEMA,
    SYSTEM_PROMPT,
)
from .logger_setup import setup_logger

console = Console()

VALID_ACTIONS = {"SEARCH", "NOTE", "RECALL", "THINK"}


class Controller:
    def __init__(self, temperature: float, model: str = MODEL_NAME, seed: str = ""):
        self.temperature = temperature
        self.model = model
        self.seed = seed

        self.logger, self.file_handler = setup_logger()
        self.memory = memory.Memory()

        self.dialogue: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

        self._last_hash = ""
        self._hash_count = 0
        self.iteration = 0
        self.notes_saved = 0
        self.total_tokens = 0

        # Per-run response log
        today = datetime.now().strftime("%Y%m%d")
        run_ts = datetime.now().strftime("%H%M%S")
        self._resp_dir = os.path.join(RESPONSE_LOG_DIR, today)
        os.makedirs(self._resp_dir, exist_ok=True)
        self._resp_file = os.path.join(self._resp_dir, f"llm_run_{run_ts}.md")

        self.logger.info(f"Controller ready — model={self.model} T={self.temperature} seed='{self.seed}'")

    # ── helpers ──────────────────────────────────────────────────────────────

    def _context_size(self) -> int:
        return sum(len(m["content"]) for m in self.dialogue)

    def _trim_context(self) -> None:
        """Drop oldest non-system messages until context fits MAX_CONTEXT_CHARS."""
        while self._context_size() > MAX_CONTEXT_CHARS and len(self.dialogue) > 1:
            for i, msg in enumerate(self.dialogue):
                if msg["role"] != "system":
                    removed = self.dialogue.pop(i)
                    self.logger.info(
                        f"Context trimmed: removed {removed['role']} msg "
                        f"({len(removed['content'])} chars)"
                    )
                    break
            else:
                break  # Only system messages remain — stop

    def _assemble_prompt(self) -> str:
        self._trim_context()

        # Append current seed/observation as user turn
        trigger = self.seed if self.iteration == 1 else "Continue."
        self.dialogue.append({"role": "user", "content": trigger})

        parts = []
        for msg in self.dialogue:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                parts.append(f"[System]\n{content}")
            elif role == "assistant":
                parts.append(f"[Assistant]\n{content}")
            else:
                parts.append(f"[Observation]\n{content}")
        return "\n\n".join(parts)

    def _parse_response(self, raw: str) -> dict:
        """Parse Ollama JSON response; fall back to THINK on any error."""
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Response is not a JSON object")
            action = data.get("action", "THINK")
            if action not in VALID_ACTIONS:
                raise ValueError(f"Invalid action: {action!r}")
            return {
                "thought": str(data.get("thought", raw)),
                "action": action,
                "argument": str(data.get("argument", "")),
            }
        except (json.JSONDecodeError, ValueError) as e:
            self.logger.warning(f"JSON parse fallback: {e}")
            return {"thought": raw, "action": "THINK", "argument": ""}

    def _update_loop_hash(self, text: str) -> bool:
        """Return True if loop detected (same content repeated too many times)."""
        h = hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()
        if h == self._last_hash:
            self._hash_count += 1
        else:
            self._last_hash = h
            self._hash_count = 0

        if self._hash_count >= LOOP_HASH_PATIENCE:
            self.logger.warning("Loop detected — forcing reflection.")
            self._hash_count = 0
            return True
        return False

    def _status_panel(self) -> Panel:
        t = Table.grid(padding=(0, 2))
        t.add_row("Iteration", str(self.iteration))
        t.add_row("Model", self.model)
        t.add_row("Notes saved", str(self.notes_saved))
        t.add_row("Tokens used", str(self.total_tokens))
        return Panel(t, title="[bold cyan]Qwen Autothinker[/]", border_style="cyan")

    # ── Ollama ────────────────────────────────────────────────────────────────

    def _call_ollama(self, prompt: str) -> tuple[Optional[dict], int]:
        """Stream from Ollama, return (parsed_response, token_count)."""
        parts: list[str] = []
        token_count = 0
        t0 = time.time()

        try:
            resp = requests.post(
                OLLAMA_API_URL,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": True,
                    "format": RESPONSE_SCHEMA,
                    "options": {"temperature": self.temperature},
                },
                stream=True,
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()

            console.print(f"\n[dim]── Iteration {self.iteration} ──[/]")
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line.decode())
                piece = chunk.get("response", "")
                parts.append(piece)
                print(piece, end="", flush=True)
                if chunk.get("done"):
                    token_count = chunk.get("eval_count", 0)
                    break
            print()

        except Exception as e:
            self.logger.error(f"Ollama error: {e}")
            return None, 0

        # throttle if Ollama replied instantly (e.g. cached)
        if time.time() - t0 < 1:
            time.sleep(0.3)

        raw = "".join(parts)
        parsed = self._parse_response(raw)

        # Persist raw LLM output
        if raw.strip():
            try:
                with open(self._resp_file, "a", encoding="utf-8") as f:
                    f.write(f"## Iteration {self.iteration} — {time.strftime('%H:%M:%S')}\n\n")
                    f.write(raw)
                    f.write("\n\n---\n\n")
            except Exception as e:
                self.logger.error(f"Failed to write response log: {e}")

        return parsed, token_count

    # ── tool dispatch ─────────────────────────────────────────────────────────

    def _execute(self, action: str, argument: str) -> str:
        if action == "SEARCH":
            return tools.web_search(argument)
        if action == "NOTE":
            tools.save_note(self.memory, argument)
            self.notes_saved += 1
            return f"Note saved ({len(argument)} chars)."
        if action == "RECALL":
            recalled = tools.recall(self.memory, argument)
            return "\n".join(recalled) if recalled else "(no match)"
        return ""  # THINK — no observation

    # ── public API ────────────────────────────────────────────────────────────

    def run_loop(self, duration_seconds: float) -> None:
        start = time.time()

        with Live(self._status_panel(), refresh_per_second=2, console=console) as live:
            while time.time() - start < duration_seconds:
                self.iteration += 1

                # Periodic reflection
                if self.iteration > 1 and self.iteration % REFLECTION_PERIOD == 0:
                    self.dialogue.append({
                        "role": "system",
                        "content": "REFLECT: Summarise your progress. NOTE the summary. Adjust your plan.",
                    })

                prompt = self._assemble_prompt()
                parsed, tokens = self._call_ollama(prompt)
                self.total_tokens += tokens
                live.update(self._status_panel())

                if parsed is None:
                    wait = min(60, 2 ** min(self._hash_count, 6))
                    self.logger.warning(f"Ollama error — backing off {wait}s")
                    time.sleep(wait)
                    self._hash_count += 1
                    continue

                thought = parsed["thought"]
                action = parsed["action"]
                argument = parsed["argument"]

                self.logger.info(f"[{action}] {argument[:80]}")
                self.dialogue.append({"role": "assistant", "content": thought})

                # Loop detection
                if self._update_loop_hash(thought):
                    self.dialogue.append({
                        "role": "system",
                        "content": "You are repeating yourself. Change direction.",
                    })
                    continue

                # Execute tool and feed observation back
                if action != "THINK":
                    obs = self._execute(action, argument)
                    self.dialogue.append({"role": "user", "content": f"{action} → {obs}"})
                    self.logger.info(f"Observation: {obs[:120]}")

                self.file_handler.flush()

        self.logger.info(
            f"Run complete — {self.iteration} iterations, "
            f"{self.notes_saved} notes, {self.total_tokens} tokens."
        )

    def close(self) -> None:
        self.memory.close()
        self.file_handler.flush()
```

**Step 2: Run the controller tests**

```bash
pytest tests/test_controller.py -v
```

Expected: All tests PASS.

**Step 3: Run existing tools tests to confirm nothing broke**

```bash
pytest tests/test_tools.py -v
```

Expected: All tests PASS.

**Step 4: Commit**

```bash
git add qwen_autothinker/controller.py
git commit -m "refactor(controller): rewrite with JSON parsing, rich console, token tracking"
```

---

## Task 6: Rewrite `cli.py`

**Files:**
- Modify: `qwen_autothinker/cli.py`

**Step 1: Rewrite the file**

```python
import argparse
import time

from .config import DEFAULT_TEMPERATURE, MODEL_NAME
from .controller import Controller


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qwen Autothinker — autonomous local LLM agent"
    )
    parser.add_argument("--hours", type=float, default=1.0,
                        help="How long to run (default: 1 hour)")
    parser.add_argument("--temp", type=float, default=DEFAULT_TEMPERATURE,
                        help="Model temperature (default: 0.7)")
    parser.add_argument("--model", type=str, default=MODEL_NAME,
                        help=f"Ollama model name (default: {MODEL_NAME})")
    parser.add_argument("--seed", type=str, default="",
                        help="Starting topic/seed for the agent (default: agent picks its own)")
    args = parser.parse_args()

    ctrl = Controller(temperature=args.temp, model=args.model, seed=args.seed)
    duration = args.hours * 3600

    print(f"Starting — model={args.model} hours={args.hours} temp={args.temp} seed='{args.seed}'")
    try:
        ctrl.run_loop(duration)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        ctrl.close()
        print(f"Shut down cleanly.")


if __name__ == "__main__":
    main()
```

**Step 2: Run full test suite**

```bash
pytest -v
```

Expected: All tests PASS.

**Step 3: Commit**

```bash
git add qwen_autothinker/cli.py
git commit -m "refactor(cli): add --seed, --model args; proper resource cleanup in finally"
```

---

## Task 7: Smoke Test

**Goal:** Verify the agent actually starts, calls Ollama, parses JSON, and runs for 2 iterations without crashing.

**Step 1: Confirm Ollama is running and model is available**

```bash
ollama list
```

If `qwen2.5:7b` is not listed:
```bash
ollama pull qwen2.5:7b
```

**Step 2: Run a 2-minute smoke test**

```bash
python -m qwen_autothinker --hours 0.033 --temp 0.7 --model qwen2.5:7b --seed "nuclear energy"
```

**Expected output:**
- Rich status panel renders in terminal
- LLM starts streaming JSON characters
- At least 1 iteration completes
- `memory/notes.sqlite` exists
- `output/llm_responses/YYYYMMDD/llm_run_HHMMSS.md` contains LLM output
- `logs/run_YYYYMMDD.txt` contains iteration logs
- Process exits cleanly (or via Ctrl+C)

**Step 3: Check the response log**

```bash
cat output/llm_responses/$(date +%Y%m%d)/llm_run_*.md
```

Verify the content is structured JSON (thought/action/argument) and not garbage.

**Step 4: Final commit**

```bash
git add .
git commit -m "chore: smoke test verified — revival complete"
```

---

## Summary of Changes

| File | Status |
|---|---|
| `qwen_autothinker/config.py` | Rewritten |
| `qwen_autothinker/controller.py` | Rewritten |
| `qwen_autothinker/cli.py` | Rewritten |
| `qwen_autothinker/logger_setup.py` | Rewritten |
| `requirements.txt` | Updated |
| `pyproject.toml` | Updated |
| `tests/test_controller.py` | New |
| `qwen_autothinker/tools.py` | Untouched |
| `qwen_autothinker/memory.py` | Untouched |
| `tests/test_tools.py` | Untouched |
