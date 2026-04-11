## 2026-04-11 - Instance-level LRU Cache for RAG
**Learning:** Using `@functools.lru_cache` directly on instance methods in Python causes a memory leak because `self` becomes part of the cache key, preventing garbage collection of the instance. Additionally, caching a method that returns a mutable dictionary risks cache poisoning if callers modify the return value.
**Action:** When caching class methods, initialize the cache on the instance in `__init__` (`self.method = functools.lru_cache(maxsize=...)(self.method)`) and use `copy.deepcopy()` on the returned value to prevent mutations.
