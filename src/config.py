import os

# --- Ollama ---
OLLAMA_API_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:7b"
DEFAULT_TEMPERATURE = 0.7
REQUEST_TIMEOUT = 3600
AGENT_MAX_TOKENS  = 1024   # max output tokens per agent iteration (NOTE/THINK/etc.)
REPORT_MAX_TOKENS = 8192   # max output tokens for final report generation

# --- Agent ---
REFLECTION_PERIOD = 5       # inject reflection every N iterations
LOOP_HASH_PATIENCE = 6      # identical responses before forcing reflection
MAX_CONTEXT_CHARS = 800_000 # ~200k tokens at 4 chars/token — trim beyond this
MAX_CONSECUTIVE_THINKS    = 3    # consecutive THINK actions before forcing a tool use
MAX_CONSECUTIVE_NOTES     = 3    # consecutive NOTE actions before forcing a SEARCH
MAX_CONSECUTIVE_SEARCHES  = 2    # consecutive SEARCH actions before hard-blocking until NOTE
MAX_SEARCH_QUERY_CHARS    = 150  # SEARCH argument longer than this is rejected as a snippet
MIN_NOTE_CHARS            = 150  # NOTE shorter than this is rejected as a label/title
RECALL_AFTER_NOTES        = 3    # force a RECALL to build connections after every N saved notes

# --- Memory ---
MEMORY_DIR = "memory"
FAISS_INDEX_PATH = os.path.join(MEMORY_DIR, "faiss.index")
SQLITE_DB_PATH = os.path.join(MEMORY_DIR, "notes.sqlite")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_RECALL_K = 5
SEMANTIC_DEDUP_THRESHOLD = 0.25  # L2 distance below which a new note is rejected as duplicate

# --- Logging ---
LOG_DIR = "logs"
LOG_FILE_FORMAT = "run_%Y%m%d_%H%M%S.txt"
ERROR_LOG_FILE_FORMAT = "error_%Y%m%d_%H%M%S.txt"
RESPONSE_LOG_DIR    = os.path.join("output", "llm_responses")
DEEP_RESEARCH_DIR   = os.path.join("output", "deep_research")

# --- System Prompt ---
# Keep concise — small models do better with short, unambiguous instructions.
SYSTEM_PROMPT = """\
You are an autonomous deep-research agent. No human will interact with you.

Your purpose: extract and synthesise deep, factual knowledge — from both your training and the web.
Web search results contain specific facts, figures, names, dates, and URLs — extract and cite these precisely, then synthesise them with your training knowledge.

You MUST respond ONLY with valid JSON:
{
  "thought": "<see format below>",
  "action": "<SEARCH | NOTE | RECALL | THINK>",
  "argument": "<tool input>"
}

Thought format — always structure your thought as:
  KNOW: what I already know about this from my training
  GAP: what I am uncertain about or want to verify/deepen
  NEXT: why my chosen action addresses that gap

Tools:
- SEARCH: web search — specific focused query to verify a hypothesis or fill a specific gap
- NOTE: save a detailed, factual note to memory — the "argument" field IS the note text. A good note MUST include:
  1. Specific facts, figures, names, dates from search results — cite the source URL inline, e.g. "(Source: https://...)"
  2. What your training knowledge adds or contradicts
  3. Mechanisms and implications
  4. The key insight
  Do NOT write vague summaries. Do NOT leave "argument" empty.
- RECALL: retrieve earlier notes — short query (2-5 words) — use to build connections
- THINK: reason without a tool (max 2 in a row)

Research cycle — repeat this loop:
1. State what you already know about the topic from training (KNOW)
2. Identify the most important gap or hypothesis to test (GAP)
3. SEARCH with a specific query to address that gap
4. After search: what did results confirm, contradict, or add beyond your training knowledge?
5. NOTE the synthesis — your insight combining training knowledge + search findings
6. RECALL previous notes — what connections can you draw across sub-topics?
7. Go deeper — pick the next gap and repeat

Rules:
- SEARCH argument must be a SHORT QUERY (5-10 words). NEVER put a URL, snippet, or "Source N:" text as the argument.
- After every 1-2 SEARCHes you MUST NOTE your synthesis before searching again.
- Always go deeper on sub-topics, never re-summarise what is already noted
- After each NOTE, immediately search a NEW sub-topic or deeper angle
- Your NOTEs must cite specific facts and URLs from search results, not vague paraphrases
- The goal is a factual, citable knowledge base — be precise, not general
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
