## 2025-03-08 - O(N^2) Token Counting Bottleneck
**Learning:** Recalculating tokens on an incrementally growing string (e.g., `test_chunk = current_chunk + sentence; count_tokens(test_chunk)`) leads to O(N^2) complexity and creates a massive performance bottleneck during document chunking.
**Action:** Always track token counts iteratively by summing the tokens of new segments (`current_tokens += count_tokens(sentence)`), and cache the token count alongside the chunk text so we don't recalculate it later when building chunk dictionaries.
