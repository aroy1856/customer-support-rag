import pytest
from src.data_preparation.chunker import DocumentChunker

def test_chunk_text_optimization():
    chunker = DocumentChunker(chunk_size=50, chunk_overlap=10)
    text = "This is a sentence. " * 30  # Should be split
    chunks = chunker.chunk_text(text)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk['metadata']['token_count'] <= chunker.chunk_size * 1.2
