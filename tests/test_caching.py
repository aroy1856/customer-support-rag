import unittest
from unittest.mock import MagicMock, patch
import sys

# Mock streamlit module to avoid running in a real Streamlit context
mock_st = MagicMock()
# Mock cache_data as a decorator that just returns the function
# It needs to handle @st.cache_data(show_spinner=False) -> wrapper -> decorator -> function
def mock_cache_data(*args, **kwargs):
    def decorator(func):
        return func
    return decorator

mock_st.cache_data = mock_cache_data
sys.modules['streamlit'] = mock_st

# Now import the module to be tested
# We need to ensure it's not already imported
if 'src.ui.caching' in sys.modules:
    del sys.modules['src.ui.caching']

from src.ui.caching import get_cached_answer

class TestCaching(unittest.TestCase):
    def test_get_cached_answer_calls_generate_answer(self):
        """Verify that get_cached_answer delegates correctly with log_interaction=False."""
        # Mock AnswerGenerator
        mock_gen = MagicMock()
        expected_result = {
            "answer": "test answer",
            "retrieved_chunks": [],
            "sources": []
        }
        mock_gen.generate_answer.return_value = expected_result

        query = "test query"
        top_k = 3
        include_sources = True

        # Call the function
        result = get_cached_answer(mock_gen, query, top_k, include_sources)

        # Verify result
        self.assertEqual(result, expected_result)

        # Verify it calls generate_answer with correct arguments
        mock_gen.generate_answer.assert_called_once_with(
            query=query,
            top_k=top_k,
            include_sources=include_sources,
            log_interaction=False
        )

if __name__ == '__main__':
    unittest.main()
