## 2026-02-25 - [Streamlit Caching & Pytest Config]
**Learning:** `pytest.ini` requires different syntax than `pyproject.toml` (newline-separated vs JSON lists). Streamlit `st.cache_data` requires unhashable arguments to be prefixed with `_`.
**Action:** Use `_arg_name` for unhashable objects in Streamlit cached functions. Use correct INI syntax for `pytest.ini`.
