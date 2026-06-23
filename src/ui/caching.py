"""Caching utilities for the Streamlit application."""

import streamlit as st

@st.cache_data(show_spinner=False)
def get_cached_answer(_answer_gen, query, top_k, include_sources):
    """
    Get a cached answer for a query.

    Args:
        _answer_gen: AnswerGenerator instance (excluded from hashing)
        query: User's question
        top_k: Number of documents to retrieve
        include_sources: Whether to include source references in response

    Returns:
        Dictionary with 'answer', 'retrieved_chunks', and 'sources' keys
    """
    return _answer_gen.generate_answer(
        query=query,
        top_k=top_k,
        include_sources=include_sources,
        log_interaction=False  # We handle logging separately to ensure all interactions are logged
    )
