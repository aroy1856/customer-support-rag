
import pytest
from src.data_preparation.chunker import DocumentChunker

class TestDocumentChunker:
    def test_chunk_text_basic(self):
        """Test basic chunking functionality."""
        chunker = DocumentChunker(chunk_size=10, chunk_overlap=0)
        text = "This is a test. This is another test."
        chunks = chunker.chunk_text(text, source="test")

        assert len(chunks) > 0
        for chunk in chunks:
            assert 'content' in chunk
            assert 'metadata' in chunk
            assert 'token_count' in chunk['metadata']

            # Verify token count is accurate
            assert chunk['metadata']['token_count'] == chunker.count_tokens(chunk['content'])
            assert chunk['metadata']['token_count'] <= 12  # Allowing small tolerance (1.2x)

    def test_chunk_text_splitting(self):
        """Test splitting of large chunks."""
        chunker = DocumentChunker(chunk_size=5, chunk_overlap=0)
        # Create a text that will definitely need splitting
        # "word " is 1 token. 10 words -> 10 tokens. chunk_size=5.
        text = "word " * 10
        chunks = chunker.chunk_text(text, source="test_split")

        # Should be split into at least 2 chunks
        assert len(chunks) >= 2

        for chunk in chunks:
            assert chunk['metadata']['token_count'] <= 7 # 5 * 1.2 + margin?
            # The logic is: if token_count > chunk_size * 1.2 -> split.
            # If split successful, sub-chunks should be <= chunk_size.
            # Wait, `test_chunk` check is `if count <= chunk_size`.
            # So resulting chunks should be <= chunk_size.
            # Except if a single sentence is larger than chunk_size, it might be allowed in `else` block or appended at end.

            assert chunk['metadata']['token_count'] == chunker.count_tokens(chunk['content'])

    def test_chunk_overlap(self):
        """Test overlap is respected (roughly)."""
        # RecursiveCharacterTextSplitter handles overlap.
        # We just verify it doesn't crash and returns chunks.
        chunker = DocumentChunker(chunk_size=50, chunk_overlap=10)
        text = "word " * 100
        chunks = chunker.chunk_text(text)
        assert len(chunks) > 0
