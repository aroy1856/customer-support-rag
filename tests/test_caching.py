import unittest
from unittest.mock import MagicMock, patch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Mock streamlit before importing the app
# We need to mock it completely because importing streamlit_app will execute st.set_page_config
mock_st = MagicMock()
sys.modules["streamlit"] = mock_st

# Setup mock for cache_data to return the function unmodified
def mock_cache_data(show_spinner=False):
    def decorator(func):
        return func
    return decorator

# Assign the mock decorator to st.cache_data and st.cache_resource
mock_st.cache_data = mock_cache_data
mock_st.cache_resource = mock_cache_data

# Now import the function to test
# We use try-except to handle potential import errors if dependencies are missing,
# but since we fixed pytest.ini and installed deps, it should work.
try:
    from src.ui.streamlit_app import generate_answer_cached
except ImportError as e:
    print(f"Failed to import generate_answer_cached: {e}")
    raise

class TestCaching(unittest.TestCase):
    def test_generate_answer_cached_calls_generator(self):
        """Test that the cached wrapper calls the generator correctly."""
        # Mock AnswerGenerator instance
        mock_gen = MagicMock()
        mock_gen.generate_answer.return_value = {"answer": "test"}

        query = "test query"
        top_k = 3
        include_sources = True

        # Call the cached function
        result = generate_answer_cached(mock_gen, query, top_k, include_sources)

        # Verify result
        self.assertEqual(result, {"answer": "test"})

        # Verify generate_answer was called with correct arguments
        # Crucially, log_interaction should be False
        mock_gen.generate_answer.assert_called_once_with(
            query=query,
            top_k=top_k,
            include_sources=include_sources,
            log_interaction=False
        )
        print("\nVerified: generate_answer_cached calls generate_answer with log_interaction=False")

if __name__ == "__main__":
    unittest.main()
