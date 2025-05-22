# config.py

# Ollama API settings
OLLAMA_API_URL = "http://localhost:11434/api/generate" # Reverted to original URL
MODEL_NAME = "qwen2.5:3b" # Or your specific qwen model, e.g., qwen2:7b-chat
DEFAULT_TEMPERATURE = 0.7
REQUEST_TIMEOUT = 3600  # 1 hour

# Agent settings
REFLECTION_PERIOD = 50  # cycles
LOOP_HASH_PATIENCE = 8 # How many times the same response can be generated before forcing reflection
MAX_DIALOGUE_TOKENS = 2000 # Max tokens to keep in active dialogue

# Memory settings
MEMORY_DIR = "memory"
FAISS_INDEX_PATH = f"{MEMORY_DIR}/faiss.index"
SQLITE_DB_PATH = f"{MEMORY_DIR}/notes.sqlite"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_RECALL_K = 5

# Logging settings
LOG_DIR = "output"
LOG_FILE_FORMAT = "run_%Y%m%d.txt"

# Tool specific settings
# (None needed for now, but could add DuckDuckGo region, etc.)

# Prompt - Do not change lightly, this is the core personality and instruction set
SYSTEM_PROMPT = """
[System]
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
"""