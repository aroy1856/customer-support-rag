## 2026-05-01 - [Reduce JSON Dump Overhead in Logger]
**Learning:** The `log_interaction` function in `src/utils/logger.py` performs `json.dumps` twice per log entry—once for the standard logger and once for appending to `interactions.jsonl`.
**Action:** Store the result of `json.dumps(interaction_data, ensure_ascii=False)` in a variable and reuse it for both operations to save overhead.
