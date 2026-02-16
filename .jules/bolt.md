## 2024-05-22 - Caching Expensive RAG Queries
**Learning:** Streamlit apps often re-run expensive operations like LLM generation on every interaction. Using `@st.cache_data` on wrapper functions (excluding non-hashable objects like clients with `_` prefix) is a simple way to boost performance significantly without architectural changes.
**Action:** Always check for repeated expensive computations in Streamlit apps and wrap them in cached functions, ensuring side effects (like logging) are handled outside the cache.
