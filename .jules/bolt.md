## 2024-05-18 - Token counting in loops
**Learning:** Found a common performance pitfall where token counting (which is relatively expensive due to string encoding) was done inside a loop appending to a string. This resulted in O(n²) complexity for tokenization as the string grew.
**Action:** When chunking text by appending segments, always maintain a running total of the token count instead of recounting the entire accumulated string. This drops complexity to O(n).
