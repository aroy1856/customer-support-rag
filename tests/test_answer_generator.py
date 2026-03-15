import pytest
from src.generation.answer_generator import AnswerGenerator
from unittest.mock import MagicMock
from src.utils.config import Config

def test_cache_hits_and_misses():
    ag = AnswerGenerator(api_key="dummy")

    ag.retriever = MagicMock()
    ag.retriever.retrieve.return_value = [{"content": "Dummy doc", "metadata": {"source": "test.txt"}}]
    ag.retriever.format_retrieved_chunks.return_value = "Formatted content"

    ag.llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Mocked answer"
    ag.llm.invoke.return_value = mock_response

    # Call 1 - cache miss
    res1 = ag.generate_answer("How are you?", log_interaction=False)
    assert res1["query"] == "How are you?"
    assert ("How are you?", Config.TOP_K, True) in ag._cache

    # Call 2 - cache hit
    res2 = ag.generate_answer("How are you?", log_interaction=False)
    assert res2["query"] == "How are you?"

    # Ensure it's not the exact same dict to prevent external mutations
    assert res1 is not res2
    assert res1 == res2

    # Modify res1 and verify res2 is unaffected
    res1["retrieved_chunks"].append({"hacked": True})
    assert len(res2["retrieved_chunks"]) == 1
    assert "hacked" not in res2["retrieved_chunks"][0]

    # Call 3 - new query, cache miss
    res3 = ag.generate_answer("What is this?", log_interaction=False)
    assert res3["query"] == "What is this?"
    assert ("What is this?", Config.TOP_K, True) in ag._cache
