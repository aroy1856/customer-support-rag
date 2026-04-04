import pytest
from src.data_preparation.chunker import DocumentChunker

def test_chunker():
    chunker = DocumentChunker(chunk_size=50, chunk_overlap=10)
    text = "This is a sentence. " * 15 # Will be around 60-70 tokens
    chunks = chunker.chunk_text(text)

    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk['metadata']['token_count'] <= 50 + 10 # with some tolerance

    # Test the chunk count logic using our exact modification
    sentence = "This is a short sentence. "
    text2 = sentence * 30 # this will go beyond 50*1.2=60 tokens
    chunks2 = chunker.chunk_text(text2)
    assert len(chunks2) > 1

if __name__ == "__main__":
    test_chunker()
    print("Chunker specific test passed!")
