import sys
from unittest.mock import MagicMock

# Mock streamlit before importing src.ui.caching
# This ensures we don't need a running Streamlit server and can verify the logic
mock_st = MagicMock()

# Make cache_data a transparent decorator factory
def mock_cache_data(*args, **kwargs):
    def decorator(func):
        return func
    return decorator

mock_st.cache_data = mock_cache_data
sys.modules["streamlit"] = mock_st

# Now import the module to be tested
from src.ui.caching import get_cached_answer

def test_get_cached_answer_calls_generator():
    """Test that get_cached_answer correctly delegates to the generator."""
    # Arrange
    mock_gen = MagicMock()
    expected_result = {
        "answer": "This is a test answer",
        "retrieved_chunks": [],
        "sources": []
    }
    mock_gen.generate_answer.return_value = expected_result

    query = "test query"
    top_k = 5
    include_sources = True

    # Act
    result = get_cached_answer(
        _answer_gen=mock_gen,
        query=query,
        top_k=top_k,
        include_sources=include_sources
    )

    # Assert
    assert result == expected_result

    # Verify generate_answer was called with correct arguments
    # Crucially, log_interaction must be False
    mock_gen.generate_answer.assert_called_once_with(
        query=query,
        top_k=top_k,
        include_sources=include_sources,
        log_interaction=False
    )

def test_get_cached_answer_excludes_generator_from_hashing():
    """
    This test verifies the function signature (by inspection or property)
    to ensure the first argument is prefixed with _.
    In Streamlit, arguments starting with _ are not hashed.
    """
    import inspect
    sig = inspect.signature(get_cached_answer)
    parameters = list(sig.parameters.keys())

    # The first argument should be _answer_gen
    assert parameters[0] == "_answer_gen", "First argument must be prefixed with _ to avoid hashing unhashable objects"
