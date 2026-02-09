
import unittest
from unittest.mock import MagicMock, patch
import sys

# Mock streamlit
st_mock = MagicMock()

# Define a mock for cache_data that marks the function
def mock_cache_data(**kwargs):
    def decorator(func):
        func._is_cached = True
        func._cache_kwargs = kwargs
        return func
    return decorator

st_mock.cache_data = mock_cache_data
sys.modules["streamlit"] = st_mock

# Mock other dependencies that might cause issues on import
sys.modules["src.generation.answer_generator"] = MagicMock()
sys.modules["src.utils.config"] = MagicMock()
sys.modules["src.utils.logger"] = MagicMock()

# Now import the module under test
# We need to use importlib to load it because we mocked dependencies
import importlib.util
spec = importlib.util.spec_from_file_location("streamlit_app", "src/ui/streamlit_app.py")
streamlit_app = importlib.util.module_from_spec(spec)
sys.modules["src.ui.streamlit_app"] = streamlit_app
spec.loader.exec_module(streamlit_app)

class TestCaching(unittest.TestCase):
    def test_generate_answer_cached_is_cached(self):
        # Check if the function is decorated
        self.assertTrue(getattr(streamlit_app.generate_answer_cached, "_is_cached", False))

        # Check arguments to cache_data
        kwargs = getattr(streamlit_app.generate_answer_cached, "_cache_kwargs", {})
        self.assertEqual(kwargs.get("show_spinner"), False)

    def test_generate_answer_cached_logic(self):
        # Mock AnswerGenerator instance
        mock_ag = MagicMock()
        mock_ag.generate_answer.return_value = {"answer": "cached answer"}

        # Call the function
        result = streamlit_app.generate_answer_cached(mock_ag, "query", 3, True)

        # Verify it called generate_answer with log_interaction=False
        mock_ag.generate_answer.assert_called_once_with(
            query="query",
            top_k=3,
            include_sources=True,
            log_interaction=False
        )
        self.assertEqual(result, {"answer": "cached answer"})

if __name__ == "__main__":
    unittest.main()
