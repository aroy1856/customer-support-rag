"""Caching utilities for the Streamlit UI."""

import streamlit as st
from typing import Dict, Any

@st.cache_data(show_spinner=False)
def get_cached_answer(
    _answer_gen,
    query: str,
    top_k: int,
    include_sources: bool
) -> Dict[str, Any]:
    """
    Get a cached answer for a query.

    The _answer_gen argument is prefixed with _ to prevent Streamlit from hashing it.
    The cache key will depend only on query, top_k, and include_sources.

    Args:
        _answer_gen: The AnswerGenerator instance (not hashed)
        query: User's question
        top_k: Number of documents to retrieve
        include_sources: Whether to include source references

    Returns:
        Dictionary with 'answer', 'retrieved_chunks', and 'sources' keys
    """
    # We disable internal logging because we want to handle logging
    # externally after retrieving the answer (whether from cache or fresh)
    return _answer_gen.generate_answer(
        query=query,
        top_k=top_k,
        include_sources=include_sources,
        log_interaction=False
    )
