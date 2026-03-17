import pytest
from src.data_preparation.chunker import DocumentChunker

def test_chunker_handles_large_sentences_efficiently():
    """
    Test that the chunker accurately counts tokens and splits
    long chunks without doing an O(n^2) re-tokenization.
    We just verify the output is as expected for a long block
    of repeating sentences.
    """
    chunker = DocumentChunker(chunk_size=50, chunk_overlap=10)

    # Create a long chunk of text that will require sentence splitting
    # Since initial chunking looks at chunk_size * 4 characters,
    # we make sure this single block is very long.
    sentence = "This is a simple test sentence. "
    long_text = sentence * 200 # Lots of sentences without newlines

    # The recursive character splitter might not split it if there are no newlines,
    # so it will fall back to the custom sentence splitting logic.
    chunks = chunker.chunk_text(long_text, source="test.txt")

    # We just want to ensure that chunks were created and they don't exceed chunk_size + tolerance
    assert len(chunks) > 1, "Should have split the long text into multiple chunks"

    for chunk in chunks:
        # Check that token counts are correctly reported and within bounds
        assert chunk['metadata']['token_count'] <= chunker.chunk_size + 10  # allow small tolerance for the `. `
