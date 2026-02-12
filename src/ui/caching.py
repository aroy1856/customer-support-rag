"""Caching utilities for the Streamlit UI."""

import streamlit as st
from typing import Dict, Any

# Cached function to generate answer
# Using _answer_gen to exclude from hashing (it contains unhashable objects)
@st.cache_data(show_spinner=False)
def get_cached_answer(
    _answer_gen,
    query: str,
    top_k: int = None,
    include_sources: bool = True
) -> Dict[str, Any]:
    """
    Generate an answer using the answer generator, cached by Streamlit.

    Args:
        _answer_gen: The AnswerGenerator instance (excluded from hashing)
        query: User's question
        top_k: Number of documents to retrieve
        include_sources: Whether to include source references

    Returns:
        Dictionary with 'answer', 'retrieved_chunks', 'sources' keys
    """
    # We disable internal logging in generate_answer to avoid side effects
    # The interaction will be logged manually in the main app
    return _answer_gen.generate_answer(
        query=query,
        top_k=top_k,
        include_sources=include_sources,
        log_interaction=False
    )
