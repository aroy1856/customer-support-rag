## 2024-04-04 - O(N^2) Token Counting Bottleneck
**Learning:** In the `DocumentChunker` (and similar NLP text chunkers), appending string fragments in a loop and calling `tiktoken` to encode the entire current chunk repeatedly causes O(N^2) token counting complexity.
**Action:** Always use additive, running token counts instead of completely re-tokenizing the growing chunk payload.
