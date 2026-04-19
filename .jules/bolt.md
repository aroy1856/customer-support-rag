## 2024-04-19 - Streamlit LLM Caching
**Learning:** In Streamlit applications, repetitive interactions like testing identical queries can cause redundant and slow API calls. While `st.cache_resource` is used for initializing the model, `st.cache_data` should be used to cache the results of identical queries.
**Action:** When working on Streamlit apps that call expensive LLM APIs, implement a wrapper function with `@st.cache_data` around the LLM generation logic. This turns an O(N) API call cost into O(1) for duplicate queries, significantly improving UX and saving API credits.
