## 2024-05-15 - Redundant Chunk Token Counting
**Learning:** In `src/data_preparation/chunker.py`, `chunk_text()` calls `self.count_tokens(chunk_text)` multiple times when constructing chunk objects, which can be computationally expensive as `count_tokens` performs a `len(self.encoder.encode(text))` operation.
**Action:** We can optimize `chunk_text` to store the output of `count_tokens` and reuse it.
