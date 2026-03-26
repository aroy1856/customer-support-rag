## 2024-05-18 - [Fix Pytest Ini Config]
**Learning:** Pytest ini has invalid comments in the arrays which need to be removed for it to execute correctly.
**Action:** Always fix issues that block running tests first.
## 2024-05-18 - [Token Counting Bottleneck]
**Learning:** `count_tokens` was being called repeatedly (often O(n²) style) inside the chunking loop, especially when finding limits by incrementally concatenating strings.
**Action:** Always pre-calculate and track token counts (or string lengths) dynamically during chunk aggregation instead of re-evaluating the entire string.
