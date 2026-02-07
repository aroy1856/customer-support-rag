import sys
from unittest.mock import MagicMock, patch
import pytest

# Mock streamlit
mock_st = MagicMock()
sys.modules['streamlit'] = mock_st

# Configure cache_data mock to act as a decorator
def cache_data_mock(*args, **kwargs):
    def decorator(func):
        func._is_cached = True
        func._cache_args = args
        func._cache_kwargs = kwargs
        return func
    return decorator

mock_st.cache_data = cache_data_mock
mock_st.cache_resource = cache_data_mock

from src.ui import streamlit_app

def test_get_cached_answer_is_cached():
    """Test that get_cached_answer is decorated with st.cache_data."""

    assert hasattr(streamlit_app, 'get_cached_answer')
    func = streamlit_app.get_cached_answer

    # Check if our mock decorator marked it
    assert getattr(func, '_is_cached', False), "Function should be decorated with @st.cache_data"

    # Check arguments
    kwargs = getattr(func, '_cache_kwargs', {})
    assert kwargs.get('show_spinner') is False, "Should have show_spinner=False"

def test_get_cached_answer_calls_generate_answer():
    """Test that the wrapper calls the underlying method correctly."""

    mock_gen = MagicMock()
    mock_gen.generate_answer.return_value = "cached_result"

    query = "test query"
    top_k = 5
    include_sources = True

    # Call the function
    result = streamlit_app.get_cached_answer(
        _answer_gen=mock_gen,
        query=query,
        top_k=top_k,
        include_sources=include_sources
    )

    # Verify call
    mock_gen.generate_answer.assert_called_once_with(
        query=query,
        top_k=top_k,
        include_sources=include_sources
    )
    assert result == "cached_result"
