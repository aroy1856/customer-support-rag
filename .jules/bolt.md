## 2024-03-14 - O(N²) String Re-encoding in Chunker

**Learning:** When chunking text incrementally and validating token lengths, repeatedly appending strings to a `current_chunk` and running `tiktoken.encode` (e.g., `count_tokens(current_chunk + next_sentence)`) causes an $O(N^2)$ algorithmic bottleneck as the chunk grows.

**Action:** Accumulate sentence token counts incrementally instead (`current_chunk_tokens += next_sentence_tokens`). Tokenization with `cl100k_base` is roughly additive over sentence boundaries (like `". "`). This shifts the validation step from $O(N^2)$ re-encoding over growing strings to a simple $O(N)$ integer addition tracking over sentences.
