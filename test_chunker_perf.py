import time
import tiktoken
from src.data_preparation.chunker import DocumentChunker

def generate_large_text(num_sentences=1000):
    sentence = "This is a short sentence. "
    return sentence * num_sentences

text = generate_large_text(1000)

class FastDocumentChunker(DocumentChunker):
    def chunk_text(self, text: str, source: str = ""):
        initial_chunks = self.text_splitter.split_text(text)
        refined_chunks = []
        for i, chunk_text in enumerate(initial_chunks):
            token_count = self.count_tokens(chunk_text)

            if token_count > self.chunk_size * 1.2:
                sentences = chunk_text.split('. ')
                current_chunk = ""
                current_chunk_tokens = 0

                for sentence in sentences:
                    if not sentence:
                        continue
                    sentence_with_dot = sentence + ". "
                    sentence_tokens = self.count_tokens(sentence_with_dot)

                    if current_chunk_tokens + sentence_tokens <= self.chunk_size:
                        current_chunk += sentence_with_dot
                        current_chunk_tokens += sentence_tokens
                    else:
                        if current_chunk:
                            refined_chunks.append(current_chunk.strip())
                        current_chunk = sentence_with_dot
                        current_chunk_tokens = sentence_tokens

                if current_chunk:
                    refined_chunks.append(current_chunk.strip())
            else:
                refined_chunks.append(chunk_text)

        chunks = []
        for i, chunk_text in enumerate(refined_chunks):
            chunk_dict = {
                'content': chunk_text,
                'metadata': {
                    'source': source,
                    'chunk_id': i,
                    'token_count': self.count_tokens(chunk_text),
                    'char_count': len(chunk_text)
                }
            }
            chunks.append(chunk_dict)

        return chunks

slow_chunker = DocumentChunker(chunk_size=500, chunk_overlap=150)
fast_chunker = FastDocumentChunker(chunk_size=500, chunk_overlap=150)

# Make initial text splitter return one huge chunk to force refinement
slow_chunker.text_splitter._chunk_size = 100000
fast_chunker.text_splitter._chunk_size = 100000

start = time.time()
slow_chunks = slow_chunker.chunk_text(text, "test")
slow_time = time.time() - start

start = time.time()
fast_chunks = fast_chunker.chunk_text(text, "test")
fast_time = time.time() - start

print(f"Slow took: {slow_time:.4f}s")
print(f"Fast took: {fast_time:.4f}s")
