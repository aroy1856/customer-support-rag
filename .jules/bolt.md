## 2026-03-01 - O(N^2) Tokenization Bottleneck in Document Chunking
**Learning:** Found an O(N^2) bottleneck when chunking sentences to a maximum token limit by continually running `count_tokens` on an ever-growing string. Tokenizing a 500-sentence string took ~2.2 seconds whereas keeping a running sum of `sentence_tokens` takes ~0.03 seconds.
**Action:** Always maintain a running total of tokens or lengths instead of repeatedly re-evaluating progressively growing strings in chunking algorithms.
