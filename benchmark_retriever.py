import time
from src.retrieval.retriever import DocumentRetriever

retriever = DocumentRetriever()

start = time.time()
for _ in range(10):
    try:
        retriever.retrieve("What is the fair usage policy?", top_k=5)
    except Exception as e:
        print(f"Error: {e}")
        break
end = time.time()
print(f"Retriever took: {end - start:.4f} seconds")
