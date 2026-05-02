## 2024-05-02 - Streamlit RAG Caching
**Learning:** In Streamlit RAG apps, unchanged repeated queries still hit the LLM API, costing time and money. Streamlit's `@st.cache_data` is perfectly suited for LLM functions like answer generation, returning identical responses from the cache near-instantaneously.
**Action:** Always consider `st.cache_data` for pure generation/retrieval functions in Streamlit apps that don't depend on un-hashed state variables.
