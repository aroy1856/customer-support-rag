## 2024-05-23 - Streamlit Caching and Side Effects
**Learning:** Caching functions with side effects (like logging) in Streamlit suppresses the side effect on cache hits.
**Action:** Move side effects outside the cached function or pass a flag to disable internal side effects and handle them manually in the UI loop.

## 2024-05-23 - Unhashable Objects in Streamlit Cache
**Learning:** Objects containing network clients (like `httpx.Client` in LangChain objects) cannot be hashed by Streamlit.
**Action:** Prefix arguments with `_` (e.g., `_answer_gen`) to exclude them from hashing.

## 2024-05-23 - Pytest Configuration
**Learning:** `pytest.ini` must use INI syntax, not TOML. Mixing them causes parse errors.
**Action:** Use `[pytest]` section header for INI files or move config to `pyproject.toml`.
