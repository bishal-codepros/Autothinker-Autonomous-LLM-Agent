import os # Added for Tavily API Key, though TavilyClient might get it directly
from tavily import TavilyClient # Added Tavily
# from duckduckgo_search import DDGS # Commented out or removed DDGS
# No local Memory instantiation here, it will be passed by the controller
# Initialize Tavily Client with API key from environment variables
api_key = os.getenv('TAVILY_API_KEY')
if not api_key:
    raise ValueError("TAVILY_API_KEY environment variable is not set")
tavily_client = TavilyClient(api_key=api_key)

def web_search(query: str) -> str:
    """Performs a web search using Tavily and returns a combined string of results."""
    results_text = []
    try:
        # Use tavily_client.search method. It returns a dictionary.
        # Refer to Tavily documentation for the exact structure and available fields.
        # common usage: response = tavily_client.search(query=query, search_depth="advanced", max_results=5)
        response = tavily_client.search(query=query, search_depth="basic", max_results=5)

        # Check if 'results' key exists and has content
        if response and 'results' in response and response['results']:
            for i, result in enumerate(response['results']):
                # Fields in Tavily results are typically 'title', 'url', 'content'
                title = result.get('title', '') or ""
                url = result.get('url', '') or ""
                content = result.get('content', '') or ""
                results_text.append(f"Source {i+1}: {title}\nURL: {url}\nSnippet: {content}\n---")
        else:
            results_text.append("No search results found or error in response format.")
            if response and 'error' in response:
                 results_text.append(f"Tavily API Error: {response['error']}")

    except Exception as e:
        error_message = f"Error during Tavily web search: {str(e)}"
        print(error_message)
        return error_message
    return "\n".join(results_text)

def save_note(memory_module, text: str) -> None:
    """Saves a note to the memory backend. Returns None as per project_prompt.md spec."""
    try:
        memory_module.save_note(text) # Assuming memory_module has a save_note method
        # No return value (None)
    except Exception as e:
        # How to signal failure if return is None? Logging is one way.
        # The controller currently doesn't check for errors from save_note directly.
        print(f"Error in tools.save_note: {str(e)}") # Or use a proper logger
        # Optionally, re-raise to make the controller aware, though this changes flow.
        # raise e

def recall(memory_module, query: str, k: int = 5) -> list[str]:
    """Recalls notes from memory based on a query. Returns list[str] as per project_prompt.md spec."""
    try:
        recalled_texts = memory_module.recall(query, k=k) # Pass k to memory_module.recall
        return recalled_texts if recalled_texts else []
    except Exception as e:
        print(f"Error in tools.recall: {str(e)}") # Or use a proper logger
        # Return list[str], so error can be a string in the list
        return [f"Error recalling notes: {str(e)}"]

# Removed close_memory() as memory lifecycle is managed by Controller via its own instance.