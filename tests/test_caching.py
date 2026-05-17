import unittest
from unittest.mock import MagicMock
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Mock streamlit BEFORE importing the module
mock_st = MagicMock()
# Mock cache_data to return a decorator that just returns the function
mock_st.cache_data = lambda **kwargs: lambda func: func
sys.modules["streamlit"] = mock_st

from src.ui.caching import get_cached_answer

class TestRAGCaching(unittest.TestCase):
    def test_caching_pattern(self):
        """Verify that caching pattern works as expected."""
        # Mock the answer generator
        mock_answer_gen = MagicMock()
        mock_answer_gen.generate_answer.return_value = {
            "answer": "test answer",
            "retrieved_chunks": [{"content": "chunk1", "metadata": {"source": "doc1"}}],
            "sources": ["doc1"]
        }

        # Call the function (which is now imported)
        query = "test query"
        top_k = 3
        include_sources = True

        result = get_cached_answer(mock_answer_gen, query, top_k, include_sources)

        # Verify generate_answer was called with log_interaction=False
        mock_answer_gen.generate_answer.assert_called_once_with(
            query=query,
            top_k=top_k,
            include_sources=include_sources,
            log_interaction=False
        )

        # Verify result is passed through
        self.assertEqual(result["answer"], "test answer")

if __name__ == '__main__':
    unittest.main()
