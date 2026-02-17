"""Caching utilities for Streamlit UI."""

import streamlit as st
from typing import Dict, Any, List

from src.generation.answer_generator import AnswerGenerator


@st.cache_data(show_spinner=False)
def get_cached_answer(
    _answer_gen: AnswerGenerator,
    query: str,
    top_k: int,
    include_sources: bool
) -> Dict[str, Any]:
    """
    Get a cached answer for a query.

    The AnswerGenerator instance is excluded from hashing (via _ prefix)
    because it contains unhashable objects (like httpx.Client).
    Caching depends only on query, top_k, and include_sources.

    Args:
        _answer_gen: AnswerGenerator instance (not hashed)
        query: User query
        top_k: Number of documents to retrieve
        include_sources: Whether to include sources

    Returns:
        The generated answer dictionary
    """
    return _answer_gen.generate_answer(
        query=query,
        top_k=top_k,
        include_sources=include_sources,
        log_interaction=False  # Don't log inside cached function
    )
