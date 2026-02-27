
import pytest
from src.data_preparation.chunker import DocumentChunker

def test_chunker_initialization():
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)
    assert chunker.chunk_size == 100
    assert chunker.chunk_overlap == 20

def test_chunk_text_simple():
    chunker = DocumentChunker(chunk_size=10, chunk_overlap=0)
    text = "Word " * 20
    chunks = chunker.chunk_text(text)

    # Check that we have chunks
    assert len(chunks) > 0

    # Check that chunks are not exceeding limits (approx)
    for chunk in chunks:
        token_count = chunker.count_tokens(chunk['content'])
        # Allow some flexibility as tiktoken encoding is not always 1-1 with words
        assert token_count <= 15 # Tolerance

def test_chunk_text_overlap():
    chunker = DocumentChunker(chunk_size=10, chunk_overlap=5)
    text = "One two three four five six seven eight nine ten."
    chunks = chunker.chunk_text(text)

    # With overlap, we expect some repetition
    assert len(chunks) >= 1

    if len(chunks) > 1:
        # Check overlap
        first_chunk = chunks[0]['content']
        second_chunk = chunks[1]['content']
        # There should be common words
        assert any(word in second_chunk for word in first_chunk.split())

def test_chunk_metadata():
    chunker = DocumentChunker()
    text = "Hello world."
    source = "test_doc.txt"
    chunks = chunker.chunk_text(text, source=source)

    assert chunks[0]['metadata']['source'] == source
    assert chunks[0]['metadata']['chunk_id'] == 0
    assert 'token_count' in chunks[0]['metadata']
