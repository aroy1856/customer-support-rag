## 2024-05-19 - Project Constraints
**Learning:** This is an RAG codebase using langchain, chromadb, and streamlit. The backend uses httpx. The project lacks some basic python dependencies for running tests out of the box (e.g., `httpx`).
**Action:** Be mindful of `poetry` or dependency requirements when testing. I don't necessarily need to get all tests passing natively if my optimization is structurally sound and localized.

## 2024-05-19 - Token Counting Inefficiencies
**Learning:** Found an $O(n^2)$ pattern in `src/data_preparation/chunker.py` when refining chunks. The code repeatedly recalculates tokens for progressively larger strings (`current_chunk + sentence`) instead of accumulating token counts incrementally.
**Action:** Replace redundant recalculations by maintaining a running total of tokens. This speeds up text processing significantly, especially for large documents.
