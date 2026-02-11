import sys
from unittest.mock import MagicMock, patch
import pytest

def test_get_cached_answer_calls_generate_correctly():
    """
    Verify that get_cached_answer calls generate_answer with the correct parameters,
    specifically ensuring log_interaction=False.
    """
    # Mock streamlit module
    mock_st = MagicMock()

    # Mock st.cache_data to be a transparent decorator
    def cache_data_mock(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    mock_st.cache_data = cache_data_mock

    # Apply the mock to sys.modules for the duration of the test
    with patch.dict(sys.modules, {'streamlit': mock_st}):
        # We must import the module inside the patch context or reload it
        # to ensure it uses the mocked streamlit
        if 'src.ui.caching' in sys.modules:
            del sys.modules['src.ui.caching']

        from src.ui.caching import get_cached_answer

        # Prepare test data
        mock_answer_gen = MagicMock()
        expected_result = {
            'answer': "This is a cached answer",
            'retrieved_chunks': [],
            'sources': []
        }
        mock_answer_gen.generate_answer.return_value = expected_result

        query = "What is the speed of light?"
        top_k = 5
        include_sources = False

        # Act
        result = get_cached_answer(
            _answer_gen=mock_answer_gen,
            query=query,
            top_k=top_k,
            include_sources=include_sources
        )

        # Assert
        assert result == expected_result

        # Verify generate_answer was called with expected arguments
        # explicit check for log_interaction=False
        mock_answer_gen.generate_answer.assert_called_once_with(
            query=query,
            top_k=top_k,
            include_sources=include_sources,
            log_interaction=False
        )
