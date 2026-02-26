
import time
import logging
from src.retrieval.retriever import DocumentRetriever
from src.utils.config import Config

# Configure logging to show info
logging.basicConfig(level=logging.INFO)

def benchmark_retriever():
    print("Initializing retriever...")
    try:
        retriever = DocumentRetriever()
    except Exception as e:
        print(f"Failed to initialize retriever: {e}")
        return

    query = "What is the Fair Usage Policy?"

    print("\n--- First Call (Cold Cache) ---")
    start_time = time.time()
    results1 = retriever.retrieve(query)
    end_time = time.time()
    duration1 = end_time - start_time
    print(f"First call took: {duration1:.4f} seconds")

    print("\n--- Second Call (Warm Cache?) ---")
    start_time = time.time()
    results2 = retriever.retrieve(query)
    end_time = time.time()
    duration2 = end_time - start_time
    print(f"Second call took: {duration2:.4f} seconds")

    print(f"\nSpeedup: {duration1 / duration2:.2f}x")

if __name__ == "__main__":
    benchmark_retriever()
