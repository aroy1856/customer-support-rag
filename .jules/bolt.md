[{"learning": "The tests are failing due to missing OPENAI_API_KEY", "action": "We are looking for performance opportunities, let us check stream lit ui"}]

## 2024-04-25 - Caching prompt templates in AnswerGenerator
**Learning:** `PromptTemplates.format_rag_prompt` format is called for every `generate_answer`, and `PromptTemplates.SYSTEM_PROMPT` is accessed as a class attribute every time. `AnswerGenerator` also creates `SystemMessage(content=PromptTemplates.SYSTEM_PROMPT)` repeatedly for every generation.
**Action:** We can create a `self.system_message = SystemMessage(content=PromptTemplates.SYSTEM_PROMPT)` in `AnswerGenerator.__init__` to avoid creating it for every answer generation. This is a very small optimization, perhaps we can find something better.

## 2024-04-25 - Redundant count_tokens in chunk_text
**Learning:** In `chunk_text` function in `src/data_preparation/chunker.py`, `self.count_tokens(chunk_text)` is called twice for the refined chunk if the chunk is below the token size (once when checking if size > 1.2 * limit, and once again when adding metadata).
**Action:** We can cache the token_count, but this function only runs once during initialization so not critical. Let's find a performance optimization on a hot path.

## 2024-04-25 - Redundant initialization in Streamlit App
**Learning:** `streamlit_app.py` has `try: answer_gen = initialize_answer_generator()` in the "System Info" section on line 150, and then right after outside the sidebar block on line 161, it calls `answer_gen = initialize_answer_generator()` again. Even though it is cached, calling it twice is redundant and can be easily fixed by just moving `answer_gen = initialize_answer_generator()` to the top of `main()`.
**Action:** Let's optimize this initialization to avoid repetitive function calls.

## 2024-04-25 - Regex compile optimization is negligible
**Learning:** `re` module internally caches compiled regexes up to a certain limit (default 512). That's why the explicit compilation in `__init__` did not provide any significant speedup (0.2816s vs 0.2815s).
**Action:** Look for other algorithmic or data structure optimizations instead of micro-optimizing regex compilation.

## 2024-04-25 - Redundant computation of get_document_stats
**Learning:** `get_document_stats` calculates `total_chars` and `total_words` separately by iterating over the list twice. Iterating over the list once and accumulating the values is faster. Also, we can use memoization on answer_generator and similar but those are cache hits.
**Action:** Can we optimize `format_source_references` or `AnswerGenerator` since these are on the hot path (per generation)? `AnswerGenerator.generate_answer` does `sources = list(set([chunk['metadata']['source'] for chunk in retrieved_chunks]))`, but `complete_answer` already includes `PromptTemplates.format_complete_response` which formats sources. It's basically doing `set` and list comprehension twice. Wait, `AnswerGenerator.generate_answer` creates a `result` dictionary with `sources` which is a `list`. `PromptTemplates.format_source_references` also does a `for loop` to extract sources. We can avoid this double work or at least make it cleaner. But it's small.

## 2024-04-25 - Redundant extraction of sources
**Learning:** `AnswerGenerator.generate_answer` calculates `sources = list(set([chunk['metadata']['source'] for chunk in retrieved_chunks]))`, but `complete_answer` includes `PromptTemplates.format_complete_response` which formats sources using `PromptTemplates.format_source_references`, computing the unique sources AGAIN with a list `sources = []` and `seen_sources = set()`. This means we are iterating over `retrieved_chunks` and maintaining uniqueness manually, then doing it again with `set()` and list comprehension.
**Action:** We can optimize `PromptTemplates.format_source_references` by using dict.fromkeys to maintain insertion order while removing duplicates, which is faster and cleaner than manual loops with a set. This saves time during text generation.
