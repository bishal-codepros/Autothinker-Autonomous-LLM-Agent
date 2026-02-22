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
    MAX_CONSECUTIVE_THINKS,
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
        self._consecutive_thinks = 0
        self.iteration = 0
        self.notes_saved = 0
        self.total_tokens = 0

        # Per-run response log
        run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(RESPONSE_LOG_DIR, exist_ok=True)
        self._resp_file = os.path.join(RESPONSE_LOG_DIR, f"llm_run_{run_ts}.md")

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

        # On first iteration inject seed as a system directive, not a user message
        if self.iteration == 1 and self.seed:
            self.dialogue.append({
                "role": "system",
                "content": (
                    f"Your research topic for this session is: {self.seed!r}. "
                    "Begin by searching for information about this topic. "
                    "There is no user — pursue this topic autonomously."
                ),
            })
        else:
            self.dialogue.append({"role": "user", "content": "Continue."})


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
            self._hash_count = 1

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

            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line.decode())
                piece = chunk.get("response", "")
                parts.append(piece)
                if chunk.get("done"):
                    token_count = chunk.get("eval_count", 0)
                    break

            raw = "".join(parts)
            if raw.strip():
                console.print(f"\n[dim]── Iteration {self.iteration} ──[/]")
                console.print(raw)

        except Exception as e:
            self.logger.error(f"Ollama error: {e}")
            return None, 0

        # throttle if Ollama replied instantly (e.g. cached)
        if time.time() - t0 < 1:
            time.sleep(0.3)

        parsed = self._parse_response(raw)

        # Persist raw LLM output
        if raw.strip():
            self._append_resp_log(f"## Iteration {self.iteration} — {time.strftime('%H:%M:%S')}\n\n{raw}\n\n---\n\n")

        return parsed, token_count

    def _append_resp_log(self, text: str) -> None:
        try:
            with open(self._resp_file, "a", encoding="utf-8") as f:
                f.write(text)
        except Exception as e:
            self.logger.error(f"Failed to write response log: {e}")

    # ── tool dispatch ─────────────────────────────────────────────────────────

    def _execute(self, action: str, argument: str) -> str:
        if action == "SEARCH":
            return tools.web_search(argument)
        if action == "NOTE":
            tools.save_note(self.memory, argument)
            self.notes_saved += 1
            return f"Note saved ({len(argument)} chars)."
        if action == "RECALL":
            if not argument.strip():
                return "RECALL requires a non-empty query. Retry with a specific topic."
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

                # Track consecutive THINKs and force action if stuck
                if action == "THINK":
                    self._consecutive_thinks += 1
                    if self._consecutive_thinks >= MAX_CONSECUTIVE_THINKS:
                        self.logger.warning(
                            f"THINK loop ({self._consecutive_thinks}x) — forcing action."
                        )
                        self.dialogue.append({
                            "role": "system",
                            "content": (
                                "You have been THINKING too long without acting. "
                                "You MUST immediately use SEARCH, NOTE, or RECALL."
                            ),
                        })
                        self._consecutive_thinks = 0
                else:
                    self._consecutive_thinks = 0

                # Execute tool and feed observation back
                if action != "THINK":
                    obs = self._execute(action, argument)
                    self.dialogue.append({"role": "user", "content": f"{action} → {obs}"})
                    self.logger.info(f"Observation: {obs[:120]}")
                    console.print(f"[bold green]{action}[/] → {obs}")
                    self._append_resp_log(f"**{action}** → `{argument}`\n\n{obs}\n\n")

                self.file_handler.flush()

        self.logger.info(
            f"Run complete — {self.iteration} iterations, "
            f"{self.notes_saved} notes, {self.total_tokens} tokens."
        )

    def close(self) -> None:
        self.memory.close()
        self.file_handler.flush()
