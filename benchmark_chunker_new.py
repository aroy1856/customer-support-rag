import time
import tiktoken
from src.data_preparation.chunker import DocumentChunker

def generate_large_text(num_sentences=1000):
    sentence = "A short. "
    return sentence * num_sentences

text = generate_large_text(50000)

chunker = DocumentChunker(chunk_size=500, chunk_overlap=150)

start = time.time()
chunks = chunker.chunk_text(text, "test")
end = time.time()
print(f"Original chunker took: {end - start:.4f} seconds, produced {len(chunks)} chunks")
