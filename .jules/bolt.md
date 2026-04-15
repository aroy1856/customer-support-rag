## 2024-04-15 - Streamlit initialization optimization
**Learning:** Found an opportunity to use `st.cache_resource` effectively. The `initialize_answer_generator` function in `src/ui/streamlit_app.py` is cached, but every interaction generates an instance of AnswerGenerator, but the retriever can be shared/cached further or we can just optimize AnswerGenerator to not recreate things if not needed.
**Action:** Let's look closer at `AnswerGenerator` and `DocumentRetriever`.

## 2024-04-15 - Chunker performance bottleneck
**Learning:** Found an `O(n^2)`-like behavior in `DocumentChunker.chunk_text()` when splitting large texts. `count_tokens` is called on the increasingly large `test_chunk = current_chunk + sentence + ". "` at every iteration. This can be replaced by an `O(n)` algorithm that keeps a running total of the tokens, reducing the number of tokenization operations significantly. For a chunk of ~1300 tokens, the optimized version is ~7x faster (0.18s vs 1.28s for 100 loops).
**Action:** Replace string concatenation + full re-tokenization inside the loop with a running token sum based on sentence tokens.

Let's do this optimization in `src/data_preparation/chunker.py`.
