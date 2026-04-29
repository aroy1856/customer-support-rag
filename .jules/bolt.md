## 2024-05-18 - Tokenizer Loop Performance
**Learning:** Found O(N²) performance bottleneck in data preparation text chunking where token counts were iteratively re-computed inside a sentence-appending loop.
**Action:** Replaced iterative full-string token counts with O(N) approach using a running total of sentence token counts. Keep an eye out for string concatenation + recalculation patterns in loops.
