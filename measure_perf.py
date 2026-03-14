import time
import tiktoken
from src.data_preparation.chunker import DocumentChunker

chunker = DocumentChunker(chunk_size=500, chunk_overlap=150)

def generate_large_text(num_sentences=1000):
    sentence = "This is a sample sentence to test the chunker's performance. "
    return sentence * num_sentences

text = generate_large_text(50000)

start = time.time()
chunks = chunker.chunk_text(text, "test")
end = time.time()
print(f"Original chunker took: {end - start:.4f} seconds, produced {len(chunks)} chunks")

def chunk_text_optimized(self, text: str, source: str = "") -> list:
    initial_chunks = self.text_splitter.split_text(text)

    refined_chunks = []
    for i, chunk_text in enumerate(initial_chunks):
        token_count = self.count_tokens(chunk_text)

        if token_count > self.chunk_size * 1.2:  # 20% tolerance
            sentences = chunk_text.split('. ')
            current_chunk = ""
            # Optimization: track tokens directly instead of recounting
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

chunker.chunk_text = chunk_text_optimized.__get__(chunker)

start = time.time()
chunks = chunker.chunk_text(text, "test")
end = time.time()
print(f"Optimized chunker took: {end - start:.4f} seconds, produced {len(chunks)} chunks")
