## 2026-04-20 - O(N^2) token counting in text chunker
**Learning:** Repeatedly counting tokens on a growing string in a loop leads to O(N^2) performance degradation during chunking.
**Action:** Use a running tally of tokens and only compute exact combined tokens near the size boundary.
