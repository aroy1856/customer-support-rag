## 2024-03-30 - UI API Response Caching
**Learning:** In a Streamlit RAG application, identical user queries (like clicking example questions or repeating questions during a demo) will trigger the entire vector retrieval and LLM generation process again, costing precious API latency and money.
**Action:** Always wrap the top-level generation call (e.g., `generate_answer`) with Streamlit's `@st.cache_data` in the UI layer. This provides instant exact-match caching with zero added backend architectural complexity.
