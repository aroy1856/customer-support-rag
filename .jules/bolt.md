## 2024-05-15 - Token Counting Performance in Chunking
**Learning:** Recalculating token counts on growing strings inside loops leads to O(N^2) complexity, significantly degrading document processing speed. Subword tokenizers (like tiktoken's BPE) allow approximating the total tokens by maintaining a running sum of sentence tokens.
**Action:** Always prefer maintaining running totals for token counts or string lengths in chunking algorithms instead of repeatedly invoking external length/token functions on accumulated data.
