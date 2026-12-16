"""Part E3: Input guard rails and sliding-window rate limiter."""
import os
import re
import pandas as pd

BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def guard(text):
    if text is None or not str(text).strip():
        return "empty"
    s = str(text)
    if len(s) > 300:
        return "too_long"
    low = s.lower()
    if any(p in low for p in BLOCKED_PHRASES):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", s):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps = []

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        self.allowed_timestamps = [t for t in self.allowed_timestamps if t > cutoff]
        if len(self.allowed_timestamps) < self.max_calls:
            self.allowed_timestamps.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests_df = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    guard_rows = []
    for _, row in tests_df.iterrows():
        got = guard(row["text"])
        exp = row["expected"]
        guard_rows.append({
            "test_id": row["test_id"],
            "expected": exp,
            "got": got,
            "pass": got == exp,
        })
    pd.DataFrame(guard_rows).to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = []
    for idx, ts in enumerate(timestamps):
        rl_rows.append({
            "index": idx,
            "timestamp": ts,
            "allowed": limiter.allow(ts),
        })
    pd.DataFrame(rl_rows).to_csv("outputs/rate_limit_results.csv", index=False)
    print("Part E3 complete.")


if __name__ == "__main__":
    main()
