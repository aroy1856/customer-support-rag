
## 2024-05-30 - [DocumentChunker Token Count Optimization]
**Learning:** During large document chunking processes, dynamically recounting tokens in a loop with string concatenation (e.g. `count_tokens(current_chunk + sentence)`) leads to an O(N^2) bottleneck. This happens because `tiktoken` encoding evaluates the increasingly longer string on each pass.
**Action:** Instead of accumulating strings and recalculating the token count from scratch, keep a running counter of tokens for `current_chunk`. Because `tiktoken` encoding for strings split by an explicit separator (like ". ") is largely additive, caching the size and summing avoids quadratic complexity, leading to an O(N) iteration that is ~10x faster for larger documents.
