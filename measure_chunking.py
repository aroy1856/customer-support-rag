
import time
import logging
from src.data_preparation.chunker import DocumentChunker

# Disable logging
logging.getLogger("src.data_preparation.chunker").setLevel(logging.ERROR)

def benchmark_chunking():
    # Previous implementation used default encoding which is cl100k_base
    chunker = DocumentChunker(chunk_size=500, chunk_overlap=0)

    # Create a synthetic text with many short sentences
    sentence = "This is a short sentence for testing performance."
    # 100,000 sentences -> ~5MB of text
    text = (sentence + " ") * 100000

    print(f"Text length: {len(text)} chars")

    start_time = time.time()
    chunks = chunker.chunk_text(text)
    end_time = time.time()

    print(f"Time taken: {end_time - start_time:.4f} seconds")
    print(f"Number of chunks: {len(chunks)}")

if __name__ == "__main__":
    benchmark_chunking()
