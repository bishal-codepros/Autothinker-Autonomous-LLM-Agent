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
