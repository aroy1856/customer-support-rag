from src.data_preparation.chunker import DocumentChunker
import time

chunker = DocumentChunker()
text = "This is a test. " * 500

start = time.time()
for _ in range(100):
    chunker.chunk_text(text)
end = time.time()
print(f"Time taken: {end - start:.4f} seconds")
