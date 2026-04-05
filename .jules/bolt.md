## 2026-04-05 - LangChain LLM Caching
**Learning:** For LangChain version 1.2.0 and later, the LLM caching setup needs `langchain_core.globals.set_llm_cache` and `langchain_core.caches.InMemoryCache` instead of the older `langchain.globals` interface.
**Action:** When implementing caching in LangChain applications, always use `langchain_core` imports to ensure compatibility with newer LangChain architectures.
