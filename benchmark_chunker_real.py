import time
from src.data_preparation.document_loader import DocumentLoader
from src.data_preparation.chunker import DocumentChunker
from src.data_preparation.text_cleaner import TextCleaner

loader = DocumentLoader()
docs = loader.load_all_documents()

cleaner = TextCleaner()
cleaned_docs = [cleaner.clean_document(doc) for doc in docs]

chunker = DocumentChunker()

start = time.time()
chunks = chunker.chunk_documents(cleaned_docs)
end = time.time()
print(f"Time to chunk real docs: {end - start:.4f}s")
