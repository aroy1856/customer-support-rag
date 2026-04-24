## 2024-05-19 - Added API response caching in Streamlit UI
**Learning:** LLM API calls are a major bottleneck. Caching frequent identical queries eliminates latency.
**Action:** Use `@st.cache_data` for repeatable API calls. Ensure cache is cleared when underlying data changes using `st.cache_data.clear()`.
