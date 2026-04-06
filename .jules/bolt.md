## 2026-04-06 - Caching Streamlit LLM Calls
**Learning:** In a Streamlit application, wrapping a long-running instance method (like an LLM call) directly with `@st.cache_data` is tricky because instance methods take `self`, which Streamlit might not be able to hash reliably.
**Action:** Instead of caching the class method directly, create a top-level wrapper function decorated with `@st.cache_data` that initializes or retrieves the instance and then calls the method. This cleanly isolates the cache keys to just the serializable arguments like the query string.
