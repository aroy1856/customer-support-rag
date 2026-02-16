import unittest
from unittest.mock import MagicMock, patch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Mock streamlit before importing src.ui.caching
# We need to mock it because we don't want to run actual Streamlit
mock_st = MagicMock()
def mock_cache_data(*args, **kwargs):
    def decorator(func):
        return func
    return decorator
mock_st.cache_data = mock_cache_data
sys.modules['streamlit'] = mock_st

from src.generation.answer_generator import AnswerGenerator
from src.ui.caching import get_cached_answer

class TestCaching(unittest.TestCase):
    def test_get_cached_answer_calls_generator(self):
        """Test that get_cached_answer correctly delegates to generate_answer."""
        # Mock AnswerGenerator
        mock_gen = MagicMock(spec=AnswerGenerator)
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

        # Verify result is passed through
        self.assertEqual(result, expected_result)

        # Verify generate_answer was called with correct arguments
        # explicit check for log_interaction=False
        mock_gen.generate_answer.assert_called_once_with(
            query=query,
            top_k=top_k,
            include_sources=include_sources,
            log_interaction=False
        )

if __name__ == '__main__':
    unittest.main()
