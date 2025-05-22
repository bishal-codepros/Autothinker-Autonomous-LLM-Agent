# Qwen Autothinker Agent

**Qwen Autothinker** is an experimental autonomous AI agent designed to operate independently, leveraging the power of local LLMs through Ollama (specifically `qwen2.5:3b` or similar Qwen models). The agent can perform web searches, take notes, and recall information from its memory to pursue self-determined goals or explore topics.

## Main Idea

The core concept is to create a simple yet functional autonomous loop where an AI can:
1.  **Think Step-by-Step:** Generate thoughts and a plan of action.
2.  **Utilize Tools:** Employ a `SEARCH` tool (powered by Tavily) to find information online, a `NOTE` tool to store pertinent information in a persistent vector and SQLite database, and a `RECALL` tool to retrieve relevant notes.
3.  **Self-Correct and Reflect:** Periodically reflect on its progress, adjust its plans, and attempt to avoid repetitive loops.
4.  **Local First:** Primarily designed to run with locally hosted models via Ollama, making it accessible and private.

This project serves as a basic framework for exploring autonomous agent behavior, tool use, and simple memory management.

## Quick Start

1.  **Clone the Repository (if you haven't already).**

2.  **Create and activate a virtual environment (recommended):**
    ```bash
    python -m venv .venv
    # On Windows
    .\.venv\Scripts\activate
    # On macOS/Linux
    # source .venv/bin/activate
    ```

3.  **Install dependencies:**
    Ensure your `requirements.txt` includes `tavily-python`. If not, add it.
    ```bash
    # Using the virtual environment's pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    # Or if your system pip is correctly pathed for the venv:
    # pip install -r requirements.txt
    ```

4.  **Set up Environment Variables:**
    *   **Tavily API Key:** The agent uses Tavily for its `SEARCH` tool. You need to obtain an API key from [Tavily](https://tavily.com/) and set it as an environment variable named `TAVILY_API_KEY`.
        ```bash
        # On Windows (PowerShell - for the current session)
        $env:TAVILY_API_KEY="YOUR_TAVILY_API_KEY"
        # Or set it permanently through system environment variable settings.
        ```

5.  **Ensure Ollama is running and the model is pulled:**
    The agent is configured by default to use `qwen2.5:3b`.
    ```bash
    ollama pull qwen2.5:3b
    # If Ollama is running on a different URL, update OLLAMA_API_URL in qwen_autothinker/config.py
    ```

6.  **Run the agent:**
    ```bash
    # Using the virtual environment's Python
    .\.venv\Scripts\python.exe -m qwen_autothinker --hours 1 --temp 0.7
    # Or if your system python is correctly pathed for the venv:
    # python -m qwen_autothinker --hours 1 --temp 0.7
    ```
    You can adjust `--hours` (duration the agent runs) and `--temp` (model temperature) as needed. Logs will be saved to the `output/` directory.

## Project Structure

```
qwen_autothinker/
├── qwen_autothinker/     # Main application package
│   ├── __init__.py
│   ├── __main__.py       # Allows running the package as a module
│   ├── controller.py     # Main control loop and agent logic
│   ├── tools.py          # SEARCH (Tavily), NOTE, RECALL tools
│   ├── memory.py         # FAISS and SQLite interaction for long-term memory
│   ├── config.py         # Configuration constants (model, prompts, API settings)
│   ├── logger_setup.py   # Logging configuration
│   └── cli.py            # Command-line interface parsing
├── tests/                # Pytest tests
│   ├── __init__.py
│   └── test_tools.py     # Tests for tool functions (e.g., web_search)
├── output/               # Runtime logs (auto-created)
├── memory/               # Memory files (auto-created: faiss.index, notes.sqlite)
├── .gitignore
├── Makefile              # Optional: for make users (install, run, test, lint)
├── project_prompt.md     # Original detailed project specification
├── pyproject.toml        # Project metadata, can include pytest config
├── README.md             # This file
├── requirements.txt      # Python dependencies
└── uv.lock               # uv lock file (if using uv for package management)
```

## Safety & Operational Notes

*   **Autonomous Operation:** The agent operates without direct human intervention. Monitor its output and behavior, especially during extended runs.
*   **Internet Access:** The `SEARCH` tool (Tavily) allows the agent to access the internet. Be mindful of the queries it generates.
*   **Local Data:** Notes and memory are stored in the `memory/` directory. Log files are stored in the `output/` directory. If processing sensitive information, ensure these directories are secured.
*   **Model Behavior:** The `qwen2.5:3b` model, like any LLM, can sometimes produce unexpected, biased, or undesirable content. Regularly review agent logs (`output/` directory).
*   **API Keys:** Protect your `TAVILY_API_KEY`. Do not commit it directly into the codebase.

## Reproducibility Checklist

To reproduce a run or verify operation:

1.  Use the same Ollama model version (e.g., `qwen2.5:3b`).
2.  Ensure identical Python version and installed package versions (from a pinned `requirements.txt`).
3.  Use the same `TAVILY_API_KEY` (though the specific search results might vary over time).
4.  Set the same `--hours` and `--temp` parameters for the run command.
5.  The initial state of `memory/faiss.index` and `memory/notes.sqlite` will significantly influence behavior if not starting fresh. For reproducible runs from scratch, ensure these are deleted or empty.
6.  Check `output/run_YYYYMMDD.txt` (or similar, based on `LOG_FILE_FORMAT` in `config.py`) for the complete sequence of thoughts, actions, and observations.
7.  Verify `memory/notes.sqlite` is being populated as expected.
8.  Confirm tool calls (SEARCH, NOTE, RECALL) in the logs appear functional.

## Contributing

Contributions are welcome! Whether it's improving the agent's logic, adding new tools, refining the memory system, or enhancing the documentation, please feel free to fork the repository, make your changes, and submit a pull request.

When contributing, please try to:
*   Follow the existing coding style.
*   Add tests for new features or bug fixes.
*   Update documentation if your changes affect usage or a core component.
*   Describe your changes clearly in the pull request.

## Feedback

Your feedback is valuable! If you encounter any issues, have suggestions for improvement, or want to share your experiences with the agent, please open an issue on the GitHub repository (if applicable) or reach out through appropriate channels.

Let's make Qwen Autothinker better together!