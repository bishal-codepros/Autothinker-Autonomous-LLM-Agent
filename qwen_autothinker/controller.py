import time, re, json, hashlib, requests, tiktoken
from typing import Tuple, List

from . import tools, memory
from .config import (
    SYSTEM_PROMPT, OLLAMA_API_URL, MODEL_NAME,
    REFLECTION_PERIOD, LOOP_HASH_PATIENCE,
    MAX_DIALOGUE_TOKENS, REQUEST_TIMEOUT
)
from .logger_setup import setup_logger


TOOL_REGEX = re.compile(r'(SEARCH|NOTE|RECALL)\("([^"]+)"\)')

class Controller:
    def __init__(self, temperature: float):
        self.temperature = temperature
        self.logger, self.file_handler = setup_logger()
        self.memory = memory.Memory()
        self.dialogue = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "assistant",
             "content": "I am an autonomous AI. I will decide my own goals and begin working."}
        ]
        self.last_assistant_hash = ""
        self.loop_hash_count = 0
        self.iteration = 0
        self.logger.info(f"Controller initialised (T={self.temperature})")

    # ---------- helper utilities ------------------------------------------------

    def _token_len(self, text: str) -> int:
        # Using "cl100k_base" as a fallback tokenizer for qwen2.5:3b with tiktoken
        # as encoding_for_model does not directly support it.
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))

    def _trim_context(self):
        # Ensure dialogue is a list of dicts as expected by json.dumps for accurate char count proxy
        # This method needs to be called by _assemble_prompt before dialogue is fully formatted into prompt_str
        # The original call was: while self._token_len(json.dumps(self.dialogue)) > MAX_DIALOGUE_TOKENS:
        # This implies the whole dialogue (structured) is tokenized.
        # Let's ensure self.dialogue is what we expect here for json.dumps

        # Reconstruct a temporary prompt string for token counting, similar to _assemble_prompt logic
        # to get a more representative token count of what would be sent.
        temp_prompt_for_counting = SYSTEM_PROMPT + "\n"
        for msg in self.dialogue:
            if msg["role"] == "assistant":
                temp_prompt_for_counting += f"Assistant thought/action:\n{msg['content']}\n"
            elif msg["role"] == "user":
                temp_prompt_for_counting += f"Observation:\n{msg['content']}\n"
            elif msg["role"] == "system":
                 temp_prompt_for_counting += f"System instruction:\n{msg['content']}\n"

        while self._token_len(temp_prompt_for_counting) > MAX_DIALOGUE_TOKENS and len(self.dialogue) > 0:
            if len(self.dialogue) == 0: # Should not happen if loop condition includes len(self.dialogue) > 0
                break
            removed_msg = self.dialogue.pop(0) # Remove the oldest message
            self.logger.info(f"Context trimmed: Removed oldest message ({removed_msg['role']}): {removed_msg['content'][:50]}...")

            # Recalculate temp_prompt_for_counting after removal for next check
            temp_prompt_for_counting = SYSTEM_PROMPT + "\n"
            for msg in self.dialogue:
                if msg["role"] == "assistant":
                    temp_prompt_for_counting += f"Assistant thought/action:\n{msg['content']}\n"
                elif msg["role"] == "user":
                    temp_prompt_for_counting += f"Observation:\n{msg['content']}\n"
                elif msg["role"] == "system":
                     temp_prompt_for_counting += f"System instruction:\n{msg['content']}\n"

            if not self.dialogue: # Break if dialogue becomes empty
                break
        self.file_handler.flush() # Ensure log is written

    def _assemble_prompt(self) -> str:
        self._trim_context()
        prompt_parts = []
        for m in self.dialogue:
            if m["role"] == "assistant":
                prompt_parts.append(f"Assistant thought/action:\n{m['content']}")
            elif m["role"] == "user":
                prompt_parts.append(f"Observation:\n{m['content']}")
            else:  # system
                prompt_parts.append(f"System instruction:\n{m['content']}")
        prompt = "\n".join(prompt_parts)
        self.logger.info(f"Assembled prompt (tail 400 chars): …{prompt[-400:]}")
        return prompt

    # ---------- Ollama ----------------------------------------------------------

    def _call_ollama(self, prompt_str: str) -> str:
        url = OLLAMA_API_URL or "http://localhost:11434/api/generate"
        full_resp, t0 = "", time.time()
        try:
            resp = requests.post(
                url,
                json={"model": MODEL_NAME,
                      "prompt": prompt_str,
                      "stream": True,
                      "options": {"temperature": self.temperature}},
                stream=True, timeout=REQUEST_TIMEOUT
            )
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line.decode())
                piece = chunk.get("response", "")
                full_resp += piece
                print(piece, end='', flush=True)
                self.logger.info(piece)
                if chunk.get("done"):
                    break
            print()  # newline after stream
            self.logger.info("Ollama stream finished.")
            # throttle if Ollama replied instantly
            if time.time() - t0 < 1:
                time.sleep(0.3)
            return full_resp
        except Exception as e:
            self.logger.error(f"Ollama error: {e}")
            return f"Error: {e}"

    # ---------- tool parsing & execution ----------------------------------------

    def _parse_and_execute_tools(self, text: str) -> Tuple[bool, str, str]:
        """
        Returns (tool_executed, thoughts, observations)
        """
        matches: List[re.Match] = list(TOOL_REGEX.finditer(text))
        if not matches:
            return False, text.strip(), ""

        first_tool_start = matches[0].start()
        thoughts = text[:first_tool_start].strip()
        if thoughts:
            self.logger.info(f"Assistant thoughts: {thoughts[:80]}…")

        observations = []
        for m in matches:
            tool, arg = m.group(1), m.group(2)
            self.logger.info(f"Executing {tool}('{arg[:80]}…')")
            if tool == "SEARCH":
                obs = tools.web_search(arg)
            elif tool == "NOTE":
                tools.save_note(self.memory, arg)
                obs = f"Note saved ({len(arg)} chars)."
            else:  # RECALL
                recalled = tools.recall(self.memory, arg)
                obs = "\n".join(recalled) if recalled else "(no match)"
            observations.append(f"{tool} → {obs}")
        return True, thoughts, "\n".join(observations)

    # ---------- looping safeguards ---------------------------------------------

    def _handle_loop_hash(self, thoughts: str) -> bool:
        norm = " ".join(thoughts.lower().split())  # collapse whitespace
        h = hashlib.sha256(norm.encode()).hexdigest()
        if h == self.last_assistant_hash:
            self.loop_hash_count += 1
        else:
            self.loop_hash_count = 0
            self.last_assistant_hash = h

        if self.loop_hash_count >= LOOP_HASH_PATIENCE:
            self.logger.warning("Possible infinite loop detected; forcing reflection.")
            self.dialogue.append({
                "role": "system",
                "content": "## REFLECT: you just repeated yourself. Summarise progress and adjust your plan."
            })
            self.loop_hash_count = 0
            return True
        return False

    # ---------- public API ------------------------------------------------------

    def run_loop(self, duration_seconds: float):
        start = time.time()
        while time.time() - start < duration_seconds:
            self.iteration += 1
            self.logger.info(f"— Iteration {self.iteration} —")

            # schedule reflection
            if self.iteration % REFLECTION_PERIOD == 0:
                self.dialogue.append({
                    "role": "system",
                    "content": "## REFLECT on your progress so far. Summarise achievements, NOTE the summary, and adjust plan."
                })

            prompt = self._assemble_prompt()
            assistant_raw = self._call_ollama(prompt)

            # network or decoding error → skip, exponential back-off
            if assistant_raw.startswith("Error:"):
                wait = min(60, 2 ** self.loop_hash_count)
                self.logger.warning(f"Skipping iteration, back-off {wait}s")
                time.sleep(wait)
                self.loop_hash_count += 1
                continue

            executed, thoughts, obs = self._parse_and_execute_tools(assistant_raw)

            # loop-detection & reflection
            if self._handle_loop_hash(thoughts):
                continue

            # keep *clean* assistant thoughts only
            self.dialogue.append({"role": "assistant", "content": thoughts})

            if executed:
                self.dialogue.append({"role": "user", "content": obs})
                self.logger.info(f"Observation added ({len(obs)} chars)")

            self.file_handler.flush()

        self.logger.info("Run loop finished (time budget exhausted).")
        self.file_handler.flush()


if __name__ == "__main__":
    print("Controller patched; run via `python -m qwen_autothinker …`")
