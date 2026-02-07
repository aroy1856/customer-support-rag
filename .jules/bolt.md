## 2026-02-07 - [Streamlit Caching & Pytest Config]
**Learning:** `pytest.ini` must use INI syntax; TOML works only in `pyproject.toml`. Streamlit `st.cache_data` requires unhashable arguments (like `AnswerGenerator` with `httpx.Client`) to be prefixed with `_`.
**Action:** Always verify `pytest.ini` format and exclude complex objects from Streamlit cache hashing.
