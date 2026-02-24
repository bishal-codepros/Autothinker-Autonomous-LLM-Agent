from __future__ import annotations

import hashlib
import json
import os
import re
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
    AGENT_MAX_TOKENS,
    DEEP_RESEARCH_DIR,
    LOOP_HASH_PATIENCE,
    MAX_CONSECUTIVE_NOTES,
    MAX_CONSECUTIVE_SEARCHES,
    MAX_CONSECUTIVE_THINKS,
    MAX_CONTEXT_CHARS,
    MAX_SEARCH_QUERY_CHARS,
    MIN_NOTE_CHARS,
    MODEL_NAME,
    OLLAMA_API_URL,
    RECALL_AFTER_NOTES,
    REFLECTION_PERIOD,
    REPORT_MAX_TOKENS,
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
        self._consecutive_notes = 0
        self._consecutive_searches = 0
        self._must_note = False   # hard block on SEARCH until a valid NOTE is saved
        self._notes_since_recall = 0  # trigger RECALL every RECALL_AFTER_NOTES saves
        self._seen_queries: set[str] = set()   # block duplicate search queries
        self._seen_urls: set[str] = set()      # block searches that only return known articles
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

    def _prepare_next_message(self) -> None:
        """Append the next user/system turn to the dialogue before calling the model."""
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
        elif self._must_note:
            # Replace "Continue." with an active NOTE directive so the model
            # cannot default back to SEARCH — it must write a synthesis now.
            self.dialogue.append({
                "role": "user",
                "content": (
                    "You cannot SEARCH right now. You MUST write a NOTE. "
                    "Put your full note in the 'argument' field — include specific facts, "
                    "figures, and names from the search results with source URLs cited inline. "
                    "Add what your training knowledge contributes, mechanisms, implications, "
                    "and the key insight. Be precise and factual, not vague. Action: NOTE."
                ),
            })
        else:
            self.dialogue.append({"role": "user", "content": "Continue."})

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

    def _call_ollama(self) -> tuple[Optional[dict], int]:
        """Stream from Ollama chat API, return (parsed_response, token_count)."""
        parts: list[str] = []
        token_count = 0
        t0 = time.time()

        try:
            resp = requests.post(
                OLLAMA_API_URL,
                json={
                    "model": self.model,
                    "messages": self.dialogue,
                    "stream": True,
                    "format": RESPONSE_SCHEMA,
                    "options": {
                        "temperature": self.temperature,
                        "num_predict": AGENT_MAX_TOKENS,
                    },
                },
                stream=True,
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()

            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line.decode())
                piece = chunk.get("message", {}).get("content", "")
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
            # Hard block: must save a real NOTE before searching again
            if self._must_note:
                topic_hint = f" Your research topic is {self.seed!r}." if self.seed else ""
                return (
                    "ERROR: You must NOTE your synthesis before searching again."
                    f"{topic_hint} Write a NOTE that combines what you knew from training "
                    "with what the searches revealed. Then you may search again."
                )
            arg = argument.strip()
            # Reject snippet/URL pasted as query
            if len(arg) > MAX_SEARCH_QUERY_CHARS or any(
                marker in arg for marker in ("URL:", "Snippet:", "Source 1:", "Source 2:", "http")
            ):
                self.logger.warning(f"SEARCH argument rejected (looks like a snippet): {arg[:80]}")
                return (
                    "ERROR: Your SEARCH argument looks like a copied snippet or URL, not a query. "
                    "SEARCH argument must be a SHORT query (5-10 words). "
                    "Example: 'C memory management heap stack'. Try again with a proper query."
                )
            # Block duplicate queries
            normalized = arg.lower().strip()
            if normalized in self._seen_queries:
                return (
                    f"ERROR: You already searched for '{arg}'. "
                    "You MUST search a completely different sub-topic or angle you have NOT explored yet."
                )
            self._seen_queries.add(normalized)

            result = tools.web_search(arg)

            # Track URLs; block if every result is an article already seen
            found_urls = set(re.findall(r'URL:\s*(https?://\S+)', result))
            new_urls = found_urls - self._seen_urls
            self._seen_urls.update(found_urls)
            if found_urls and not new_urls:
                return (
                    "All articles returned by this search were already explored. "
                    "Try a different angle or sub-topic to find new sources."
                )

            return result
        if action == "NOTE":
            arg = argument.strip()
            # Reject if model copied an observation string instead of writing content
            if any(arg.startswith(prefix) for prefix in ("Note saved", "ERROR:", "No search results")):
                return (
                    "ERROR: Your NOTE argument contains a system response, not your synthesis. "
                    "Write your actual research synthesis as the argument — "
                    "what you learned, what it means, what the key insight is."
                )
            if len(arg) < MIN_NOTE_CHARS:
                return (
                    f"ERROR: NOTE argument is empty or too short ({len(arg)} chars, minimum {MIN_NOTE_CHARS}). "
                    "The 'argument' field must contain specific facts, figures, and source URLs from search results, "
                    "what your training adds, mechanisms, implications, and the key insight. "
                    "Be precise and factual — cite sources inline e.g. '(Source: https://...)'."
                )
            note_id = tools.save_note(self.memory, argument)
            if note_id == -1:
                # Release must_note block so the model can search a new angle
                self._must_note = False
                self._consecutive_searches = 0
                return (
                    "NOTE rejected: too similar to an existing note. "
                    "SEARCH a completely new sub-topic you have not explored yet."
                )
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

                # Periodic knowledge extraction probe + topic anchor
                if self.iteration > 1 and self.iteration % REFLECTION_PERIOD == 0:
                    topic_anchor = (
                        f" Your research topic is {self.seed!r} — if you have drifted, "
                        "return to it now."
                    ) if self.seed else ""
                    self.dialogue.append({
                        "role": "system",
                        "content": (
                            f"KNOWLEDGE PROBE.{topic_anchor} "
                            "1. What do you know from your training about this topic that you have NOT yet explored? "
                            "2. What surprising connections exist between this topic and other fields? "
                            "3. What is the most non-obvious or counterintuitive thing you know about this? "
                            "NOTE any pending synthesis first, then SEARCH the most promising angle. "
                            "Structure your next thought as: "
                            "KNOW: what I already know from training | "
                            "GAP: what I am uncertain about or want to verify | "
                            "NEXT: why my chosen action addresses that gap."
                        ),
                    })

                self._prepare_next_message()
                parsed, tokens = self._call_ollama()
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

                # Track consecutive actions and enforce research cycle
                if action == "THINK":
                    self._consecutive_thinks += 1
                    self._consecutive_notes = 0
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
                elif action == "NOTE":
                    self._consecutive_thinks = 0
                    self._consecutive_notes += 1
                    if self._consecutive_notes >= MAX_CONSECUTIVE_NOTES:
                        self.logger.warning(
                            f"NOTE loop ({self._consecutive_notes}x) — forcing SEARCH."
                        )
                        self.dialogue.append({
                            "role": "system",
                            "content": (
                                "You have been saving the same information repeatedly. "
                                "You MUST now SEARCH for new information on a different "
                                "aspect or sub-topic."
                            ),
                        })
                        self._consecutive_notes = 0
                elif action == "SEARCH":
                    self._consecutive_thinks = 0
                    self._consecutive_notes = 0
                    # NOTE: counter is incremented after execute(), only on real search success
                else:
                    self._consecutive_thinks = 0
                    self._consecutive_notes = 0

                # Execute tool and feed observation back
                if action != "THINK":
                    obs = self._execute(action, argument)
                    self.dialogue.append({"role": "user", "content": f"{action} → {obs}"})
                    self.logger.info(f"Observation: {obs[:120]}")
                    console.print(f"[bold green]{action}[/] → {obs}")
                    self._append_resp_log(f"**{action}** → `{argument}`\n\n{obs}\n\n")

                    # Only count searches that actually ran (no ERROR prefix, no empty results)
                    if action == "SEARCH" and not obs.startswith("ERROR:") and not obs.startswith("All articles"):
                        if "No search results found" not in obs:
                            self._consecutive_searches += 1
                            if self._consecutive_searches >= MAX_CONSECUTIVE_SEARCHES and not self._must_note:
                                self._must_note = True
                                self.logger.warning(
                                    f"SEARCH limit ({self._consecutive_searches}x) — "
                                    "hard-blocking SEARCH until NOTE is saved."
                                )
                        else:
                            self.dialogue.append({
                                "role": "system",
                                "content": (
                                    "That search returned no results. Try a different query "
                                    "or NOTE what you already know from training about this sub-topic."
                                ),
                            })

                    # Release the search block only when a real NOTE was actually saved
                    if action == "NOTE" and obs.startswith("Note saved"):
                        self._must_note = False
                        self._consecutive_searches = 0
                        self._notes_since_recall += 1
                        topic_hint = f" of '{self.seed}'" if self.seed else ""

                        # Fix 3: every RECALL_AFTER_NOTES saves, force a RECALL to build connections
                        if self._notes_since_recall >= RECALL_AFTER_NOTES:
                            self._notes_since_recall = 0
                            self.dialogue.append({
                                "role": "system",
                                "content": (
                                    f"You have saved {self.notes_saved} notes. "
                                    "Before searching further, use RECALL to retrieve a previous note "
                                    "and identify a connection, contradiction, or pattern across your notes. "
                                    "What emerges when you put them together?"
                                ),
                            })
                        else:
                            # Normal post-NOTE redirection: search a different aspect
                            self.dialogue.append({
                                "role": "system",
                                "content": (
                                    f"Good. Note saved. Now move on — SEARCH a completely "
                                    f"DIFFERENT aspect{topic_hint} that you have NOT explored yet. "
                                    "Do NOT search the same sub-topic again. "
                                    "Think: what other dimension of this topic is still unexplored?"
                                ),
                            })

                self.file_handler.flush()

        self.logger.info(
            f"Run complete — {self.iteration} iterations, "
            f"{self.notes_saved} notes, {self.total_tokens} tokens."
        )

    def generate_final_report(self) -> str:
        """Synthesise all notes into a deep research document via a freeform LLM call."""
        all_notes = self.memory.get_all_notes_for_summary()
        if not all_notes:
            self.logger.warning("No notes in memory — skipping final report.")
            return ""

        notes_block = "\n\n".join(
            f"[Note {i + 1}]\n{note}" for i, note in enumerate(all_notes)
        )
        topic_label = self.seed if self.seed else "autonomous research"

        synthesis_prompt = (
            f"You are a research synthesizer.\n\n"
            f"The following notes were collected during an autonomous research session "
            f"on the topic: \"{topic_label}\".\n\n"
            f"{notes_block}\n\n"
            f"Write a comprehensive deep research report in Markdown. The report must:\n"
            f"- Have a title, abstract, and clearly organised sections\n"
            f"- Synthesise connections across sub-topics — not just list findings\n"
            f"- Include the most important insights and non-obvious conclusions\n"
            f"- End with open questions and directions for further research\n"
            f"- Be written as a coherent document, not bullet points\n\n"
            f"Write the full report now:"
        )

        console.print("\n[bold cyan]Generating final research report…[/]")
        parts: list[str] = []
        try:
            resp = requests.post(
                OLLAMA_API_URL,
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": synthesis_prompt}],
                    "stream": True,
                    "options": {
                        "temperature": 0.5,
                        "num_predict": REPORT_MAX_TOKENS,
                    },
                },
                stream=True,
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line.decode())
                parts.append(chunk.get("message", {}).get("content", ""))
                if chunk.get("done"):
                    break
        except Exception as e:
            self.logger.error(f"Final report generation failed: {e}")
            return ""

        report = "".join(parts).strip()
        if not report:
            return ""

        # Save to output/deep_research/{topic}_{timestamp}.md
        os.makedirs(DEEP_RESEARCH_DIR, exist_ok=True)
        safe_topic = "".join(
            c if c.isalnum() or c in "-_ " else "_" for c in topic_label
        ).strip().replace(" ", "_")[:40]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(DEEP_RESEARCH_DIR, f"{safe_topic}_{ts}.md")

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"# Deep Research: {topic_label}\n")
            f.write(f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} — "
                    f"{self.iteration} iterations, {self.notes_saved} notes*\n\n---\n\n")
            f.write(report)

        self.logger.info(f"Final report saved: {report_path}")
        return report_path

    def close(self) -> None:
        self.memory.close()
        self.file_handler.flush()
