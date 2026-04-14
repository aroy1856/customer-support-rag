## 2024-05-18 - Unnecessary initialization of AnswerGenerator
**Learning:** In Streamlit apps, calling `@st.cache_resource` wrapped functions multiple times per render cycle is an anti-pattern. Here, `initialize_answer_generator()` is called twice per page load (lines 149 and 161). Although cached, there is still function call overhead, and if it fails, it prints error messages multiple times.
**Action:** Call `initialize_answer_generator()` once early in `main()` and reuse the result.
