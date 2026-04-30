## 2024-05-10 - O(N^2) Tokenization Pattern in Chunking
**Learning:** Found an $O(N^2)$ algorithmic bottleneck in `DocumentChunker` due to recalculating tokens on accumulated chunk text inside a sentence splitting loop (`self.count_tokens(test_chunk)`).
**Action:** Always check document processing loops for redundant encoding steps. Keep running sums of chunk sizes rather than re-evaluating the whole string whenever a new sentence is added. It's much faster ($O(N)$) and token merging differences at boundaries are negligible for basic chunking.

## 2024-05-10 - pytest.ini Syntax Issue
**Learning:** The `pytest.ini` in this project had TOML syntax instead of INI syntax, causing `pytest` to fail completely.
**Action:** When `pytest` fails with `unexpected line: ']'`, check if the config file uses `[tool.pytest.ini_options]` in an `.ini` file instead of `pyproject.toml`.
