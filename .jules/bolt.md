
## 2024-03-05 - Optimize Sentence Splitting Token Count
**Learning:** In the text splitting loop, taking the token count of the combined sentence string inside the while/for loop scales to O(N^2), causing huge slowdowns for heavily concatenated long texts.
**Action:** Always count tokens of individual segments, and keep a running total. Only run exact token recount when adding final chunks.
