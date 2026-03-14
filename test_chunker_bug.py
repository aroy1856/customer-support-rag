from src.data_preparation.chunker import DocumentChunker
chunker = DocumentChunker(chunk_size=500, chunk_overlap=150)
print("Initial splitter chunk size:", chunker.text_splitter._chunk_size)
print("Initial splitter overlap:", chunker.text_splitter._chunk_overlap)
