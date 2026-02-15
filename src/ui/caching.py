"""Caching utilities for the Streamlit UI."""

import streamlit as st

@st.cache_data(show_spinner=False)
def get_cached_answer(_answer_gen, query, top_k, include_sources):
    """
    Cached wrapper for AnswerGenerator.generate_answer.

    Args:
        _answer_gen: AnswerGenerator instance (unhashed to avoid issues)
        query: User's question
        top_k: Number of documents to retrieve
        include_sources: Whether to include source references

    Returns:
        Result dictionary from generate_answer
    """
    return _answer_gen.generate_answer(
        query=query,
        top_k=top_k,
        include_sources=include_sources,
        log_interaction=False  # Avoid logging side effects during cache population
    )
