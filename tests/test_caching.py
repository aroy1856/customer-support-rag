"""Unit tests for UI caching logic."""

import unittest
from unittest.mock import MagicMock
import sys

# Create a mock for streamlit
mock_st = MagicMock()

# Configure cache_data to be a transparent decorator
def mock_cache_data(**kwargs):
    def decorator(func):
        return func
    return decorator

mock_st.cache_data.side_effect = mock_cache_data

# Patch sys.modules to inject the mock
sys.modules["streamlit"] = mock_st

# Now import the module under test
# This import must happen AFTER sys.modules is patched
from src.ui.caching import get_cached_answer

class TestCaching(unittest.TestCase):
    def setUp(self):
        self.mock_answer_gen = MagicMock()
        self.query = "Test query"
        self.top_k = 3
        self.include_sources = True

    def test_get_cached_answer_calls_generator(self):
        """Test that the cached function calls the generator correctly."""
        # Setup expected return value
        expected_result = {"answer": "Test answer", "retrieved_chunks": []}
        self.mock_answer_gen.generate_answer.return_value = expected_result

        # Call the function
        # Since we mocked the decorator to be transparent, this calls the actual function logic
        result = get_cached_answer(
            self.mock_answer_gen,
            self.query,
            self.top_k,
            self.include_sources
        )

        # Verify result
        self.assertEqual(result, expected_result)

        # Verify generator was called with correct arguments
        # explicit log_interaction=False should be passed
        self.mock_answer_gen.generate_answer.assert_called_once_with(
            query=self.query,
            top_k=self.top_k,
            include_sources=self.include_sources,
            log_interaction=False
        )

    def test_decorator_application(self):
        """Verify that st.cache_data was accessed with correct parameters."""
        # We check if our side_effect was triggered with the expected arguments
        # cache_data is called at module import time

        # Since we assigned side_effect, we can check call_args_list on the mock object
        # Note: mock_st.cache_data is the mock object that has side_effect assigned.
        # Calling it triggers the side_effect but also records the call.

        calls = mock_st.cache_data.call_args_list
        found = False
        for call in calls:
            if call.kwargs.get('show_spinner') is False:
                found = True
                break
        self.assertTrue(found, "st.cache_data should be called with show_spinner=False")

if __name__ == '__main__':
    unittest.main()
