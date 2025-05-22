import pytest
from unittest import mock
import os

# Adjust the import path based on your project structure.
# If qwen_autothinker is directly in thePYTHONPATH or you run pytest from the project root:
from qwen_autothinker import tools

# If you need to add the project root to sys.path for imports to work during tests:
# import sys
# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# from qwen_autothinker import tools

@pytest.fixture(scope="module", autouse=True)
def set_tavily_api_key_for_tests():
    """Ensure Tavily API key is set for tests, or mock its retrieval if not needed for mocked calls."""
    # The tools.py now directly tries to get TAVILY_API_KEY on import/load.
    # For testing with mocks, we might not need a real key if TavilyClient itself is mocked.
    # However, tools.py as written will raise ValueError if it's not set.
    # So, for tests to even import tools.py successfully, it must be set.
    original_key = os.environ.get("TAVILY_API_KEY")
    if not original_key:
        os.environ["TAVILY_API_KEY"] = "test_key_for_pytest"
    yield
    if not original_key: # If it was not set before, unset it.
        del os.environ["TAVILY_API_KEY"]
    elif original_key: # If it was set, restore it.
        os.environ["TAVILY_API_KEY"] = original_key

class TestWebSearch:

    @mock.patch('qwen_autothinker.tools.tavily_client') # Patch where it's used
    def test_web_search_success(self, mock_tavily_client):
        """Test web_search with a successful API call and valid results."""
        mock_response = {
            'results': [
                {'title': 'Test Title 1', 'url': 'http://example.com/1', 'content': 'Test content 1'},
                {'title': 'Test Title 2', 'url': 'http://example.com/2', 'content': 'Test content 2'}
            ]
        }
        mock_tavily_client.search.return_value = mock_response

        query = "test query"
        expected_output = (
            "Source 1: Test Title 1\nURL: http://example.com/1\nSnippet: Test content 1\n---"
            "\nSource 2: Test Title 2\nURL: http://example.com/2\nSnippet: Test content 2\n---"
        )

        actual_output = tools.web_search(query)

        assert actual_output == expected_output
        mock_tavily_client.search.assert_called_once_with(query=query, search_depth="basic", max_results=5)

    @mock.patch('qwen_autothinker.tools.tavily_client')
    def test_web_search_no_results(self, mock_tavily_client):
        """Test web_search when the API returns no results."""
        mock_response = {
            'results': []
        }
        mock_tavily_client.search.return_value = mock_response

        query = "query with no results"
        expected_output = "No search results found or error in response format."

        actual_output = tools.web_search(query)

        assert actual_output == expected_output
        mock_tavily_client.search.assert_called_once_with(query=query, search_depth="basic", max_results=5)

    @mock.patch('qwen_autothinker.tools.tavily_client')
    def test_web_search_api_error_in_response(self, mock_tavily_client):
        """Test web_search when the API returns an error message in the response."""
        mock_response = {
            'error': 'API Key Invalid'
            # 'results' might be missing or empty
        }
        mock_tavily_client.search.return_value = mock_response

        query = "test query api error"
        # Based on current tools.py, it appends the Tavily error to the "no results" message.
        expected_output = "No search results found or error in response format.\nTavily API Error: API Key Invalid"

        actual_output = tools.web_search(query)

        assert actual_output == expected_output
        mock_tavily_client.search.assert_called_once_with(query=query, search_depth="basic", max_results=5)

    @mock.patch('qwen_autothinker.tools.tavily_client')
    def test_web_search_exception_during_call(self, mock_tavily_client):
        """Test web_search when the Tavily client's search method raises an exception."""
        mock_tavily_client.search.side_effect = Exception("Network Error")

        query = "test query exception"
        expected_output = "Error during Tavily web search: Network Error"

        actual_output = tools.web_search(query)

        assert actual_output == expected_output
        mock_tavily_client.search.assert_called_once_with(query=query, search_depth="basic", max_results=5)

# To run these tests, navigate to the project root in your terminal and run: pytest
# Ensure pytest is installed: pip install pytest
# If you have an __init__.py in the tests folder, it might help with module discovery for pytest.