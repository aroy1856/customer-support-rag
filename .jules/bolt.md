## 2024-03-04 - Caching Token Counts Avoids O(n^2) Scaling
**Learning:** In text splitting tasks (like `DocumentChunker`), repeatedly recalculating the token count of an increasingly long string (`self.count_tokens(test_chunk)`) creates an $O(n^2)$ bottleneck relative to the number of sentences in a large chunk.
**Action:** Always maintain a running sum of `current_tokens` by counting the tokens of the *new addition* only. This changes the operation to $O(n)$ time complexity, greatly improving chunking speed.
