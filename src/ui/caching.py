"""Caching utilities for Streamlit application."""

import streamlit as st
from typing import Dict, Any
from src.generation.answer_generator import AnswerGenerator

@st.cache_data(show_spinner=False)
def get_cached_answer(
    _answer_gen: AnswerGenerator,
    query: str,
    top_k: int,
    include_sources: bool
) -> Dict[str, Any]:
    """
    Generate an answer using the provided answer generator, with caching.

    Args:
        _answer_gen: AnswerGenerator instance (excluded from hashing)
        query: User's question
        top_k: Number of documents to retrieve
        include_sources: Whether to include sources in the response

    Returns:
        Dictionary with 'answer', 'retrieved_chunks', 'sources', 'query'
    """
    # Call generate_answer but skip internal logging since we'll do it manually
    # to separate side effects from pure function execution for caching
    return _answer_gen.generate_answer(
        query=query,
        top_k=top_k,
        include_sources=include_sources,
        log_interaction=False
    )
