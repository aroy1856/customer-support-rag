import time
import tiktoken
from src.data_preparation.chunker import DocumentChunker

def generate_large_text(num_sentences=1000):
    sentence = "This is a sample sentence to test the chunker's performance. "
    return sentence * num_sentences

text = generate_large_text(5000)

chunker = DocumentChunker(chunk_size=500, chunk_overlap=150)

# Benchmark original
start = time.time()
chunks = chunker.chunk_text(text, "test")
end = time.time()
print(f"Original chunker took: {end - start:.4f} seconds, produced {len(chunks)} chunks")
