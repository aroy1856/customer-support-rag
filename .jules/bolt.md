## 2024-05-05 - O(n^2) Token Counting in Chunker Fallback
**Learning:** The document chunker (`src/data_preparation/chunker.py`) had a performance bottleneck in its fallback logic for chunks that exceed the token limit. It was re-evaluating the token count of the entire accumulated string for every added sentence, resulting in an O(n^2) complexity with an expensive `count_tokens` operation.
**Action:** Always maintain a running total of token counts when building up string chunks incrementally instead of re-encoding the entire accumulated string.
