"""Caching utilities for Streamlit UI."""

import streamlit as st
from typing import Dict, Any

@st.cache_data(show_spinner=False)
def get_cached_answer(_answer_gen, query: str, top_k: int, include_sources: bool) -> Dict[str, Any]:
    """
    Cache the answer generation to avoid re-running expensive RAG pipeline
    for identical queries.

    Args:
        _answer_gen: AnswerGenerator instance (excluded from hash)
        query: User's question
        top_k: Number of documents
        include_sources: Boolean flag

    Returns:
        Dict with answer and metadata
    """
    return _answer_gen.generate_answer(
        query=query,
        top_k=top_k,
        include_sources=include_sources,
        log_interaction=False  # We handle logging outside
    )
