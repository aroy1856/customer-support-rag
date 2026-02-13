## 2026-02-13 - Streamlit Caching
**Learning:** `st.cache_data` requires unhashable arguments (like `AnswerGenerator` containing `httpx.Client`) to be prefixed with `_` to exclude them from hashing.
**Action:** Use `_arg_name` pattern for complex objects passed to cached Streamlit functions.

## 2026-02-13 - Pytest Configuration
**Learning:** `pytest.ini` must use standard INI syntax, not TOML, even if it looks like TOML. List syntax `["foo"]` fails.
**Action:** Stick to standard INI multiline strings for list values in `pytest.ini`.
