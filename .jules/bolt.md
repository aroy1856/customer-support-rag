## 2026-04-03 - TextCleaner Regex Compilation
**Learning:** Python's `re.sub` compiles regexes internally and caches them, but repeatedly calling `re.sub` with the pattern string still incurs cache lookup overhead. Pre-compiling `re.compile` into class variables for data processing pipelines (like `TextCleaner`) avoids this overhead entirely.
**Action:** When writing text processing classes that apply the same regex multiple times (especially in a RAG ingestion pipeline), pre-compile the regexes as class-level constants instead of using the module-level `re.sub` functions directly.
