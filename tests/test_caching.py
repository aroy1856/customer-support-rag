"""Tests for caching functionality."""

import unittest
from unittest.mock import MagicMock
import sys
from pathlib import Path

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent.parent))

# We need to mock streamlit before importing src.ui.caching
# because decorators are applied at import time.
from unittest.mock import patch

# Create a mock for streamlit that acts as a pass-through for cache_data
mock_st = MagicMock()
def mock_cache_data(*args, **kwargs):
    def decorator(func):
        return func
    return decorator
mock_st.cache_data = mock_cache_data

# Patch streamlit in sys.modules
with patch.dict(sys.modules, {'streamlit': mock_st}):
    from src.ui.caching import get_cached_answer


class TestCaching(unittest.TestCase):
    """Test cases for caching utilities."""

    def test_get_cached_answer_calls_generate_answer_without_logging(self):
        """Test that get_cached_answer calls generate_answer with log_interaction=False."""
        # Mock AnswerGenerator
        mock_gen = MagicMock()
        mock_gen.generate_answer.return_value = {"answer": "test", "retrieved_chunks": []}

        # Call function
        result = get_cached_answer(
            _answer_gen=mock_gen,
            query="test query",
            top_k=3,
            include_sources=True
        )

        # Verify generate_answer was called with correct args
        mock_gen.generate_answer.assert_called_once_with(
            query="test query",
            top_k=3,
            include_sources=True,
            log_interaction=False
        )

        self.assertEqual(result, {"answer": "test", "retrieved_chunks": []})
