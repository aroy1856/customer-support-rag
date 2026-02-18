
import pytest
from src.data_preparation.chunker import DocumentChunker

class TestDocumentChunker:

    @pytest.fixture
    def chunker(self):
        """Initialize chunker with small chunk size for testing."""
        # Use small chunk size to trigger splitting easily
        return DocumentChunker(chunk_size=10, chunk_overlap=2)

    def test_initialization(self, chunker):
        """Test that chunker initializes correctly."""
        assert chunker.chunk_size == 10
        assert chunker.chunk_overlap == 2
        assert chunker.encoder is not None

    def test_count_tokens(self, chunker):
        """Test token counting."""
        text = "Hello world"
        count = chunker.count_tokens(text)
        assert count > 0
        assert isinstance(count, int)

    def test_chunk_text_simple(self, chunker):
        """Test chunking simple text that fits."""
        text = "Short text."
        chunks = chunker.chunk_text(text, source="test")

        assert len(chunks) == 1
        assert chunks[0]['content'] == "Short text."
        assert chunks[0]['metadata']['source'] == "test"
        assert chunks[0]['metadata']['token_count'] > 0

    def test_chunk_text_splitting(self, chunker):
        """Test chunking text that requires splitting."""
        # Create text that is definitely longer than 10 tokens
        text = "This is a sentence. " * 10

        chunks = chunker.chunk_text(text, source="test")

        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk['metadata']['token_count'] <= chunker.chunk_size + 5 # Allow small tolerance
            assert chunk['content']

    def test_chunk_document(self, chunker):
        """Test chunking a document dict."""
        doc = {
            'filename': 'test.txt',
            'content': 'Some content here.',
            'path': '/tmp/test.txt'
        }
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 0
        assert chunks[0]['metadata']['source'] == 'test.txt'

    def test_validate_chunks(self, chunker):
        """Test validation logic."""
        chunks = [
            {
                'content': 'test',
                'metadata': {'token_count': 5, 'chunk_id': 0}
            },
            {
                'content': 'test2',
                'metadata': {'token_count': 21, 'chunk_id': 1} # Exceeds limit 10 + 10 = 20
            }
        ]
        stats = chunker.validate_chunks(chunks)
        assert stats['total_chunks'] == 2
        assert stats['valid_chunks'] == 1
        assert stats['invalid_chunks'] == 1
