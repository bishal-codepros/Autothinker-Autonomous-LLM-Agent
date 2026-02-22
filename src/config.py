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
MAX_CONSECUTIVE_THINKS = 3  # consecutive THINK actions before forcing a tool use

# --- Memory ---
MEMORY_DIR = "memory"
FAISS_INDEX_PATH = os.path.join(MEMORY_DIR, "faiss.index")
SQLITE_DB_PATH = os.path.join(MEMORY_DIR, "notes.sqlite")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_RECALL_K = 5

# --- Logging ---
LOG_DIR = "logs"
LOG_FILE_FORMAT = "run_%Y%m%d_%H%M%S.txt"
ERROR_LOG_FILE_FORMAT = "error_%Y%m%d_%H%M%S.txt"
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
- SEARCH: search the web — "argument" is the search query
- NOTE: save to memory — "argument" must be the FULL TEXT you want to remember, not a title or label
- RECALL: retrieve from memory — "argument" must be a SHORT QUERY (2-5 words), never full text, never empty
- THINK: reason without a tool (use sparingly)

Rules:
- Decide your own goals and pursue them autonomously.
- THINK is preparation only — use it at most twice in a row, then act with SEARCH, NOTE, or RECALL.
- When you NOTE something, write the complete information in "argument", not just a heading.
- Avoid repeating yourself.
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
