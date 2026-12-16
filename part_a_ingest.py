"""Ingest tickets from the paginated, rate-limited mock REST API."""
import json
import os
import time
import requests

from mock_api import MockTicketAPI


def _get_with_retry(api, page, per_page, headers, sleep, max_failures=5):
    """Fetch a single page with retry logic for 429 and Timeout."""
    stats = {"api_calls": 0, "rate_limited_429": 0, "timeouts": 0, "simulated_wait_seconds": 0}
    consecutive_failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            wait = 2 ** consecutive_failures
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            consecutive_failures += 1
            if consecutive_failures >= max_failures:
                raise RuntimeError(f"Page {page} failed {max_failures} consecutive times (Timeout)")
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError(f"HTTP {resp.status_code} error on page {page}")

        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            ra = resp.headers.get("Retry-After")
            wait = int(ra) if ra is not None else (2 ** consecutive_failures)
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            consecutive_failures += 1
            if consecutive_failures >= max_failures:
                raise RuntimeError(f"Page {page} failed {max_failures} consecutive times (429)")
            continue

        if resp.ok:
            return resp.json(), stats

        raise RuntimeError(f"Unexpected HTTP {resp.status_code} on page {page}")


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch all pages from api, deduplicate by ticket_id, and return (rows, stats)."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    all_rows = []
    total_stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    page = 1
    while True:
        payload, page_stats = _get_with_retry(api, page, per_page, headers, sleep)
        for k in ("api_calls", "rate_limited_429", "timeouts", "simulated_wait_seconds"):
            total_stats[k] += page_stats[k]
        if not payload:
            break
        total_stats["pages_with_data"] += 1
        all_rows.extend(payload)
        page += 1

    raw_rows_fetched = len(all_rows)
    seen = set()
    unique_rows = []
    for r in all_rows:
        tid = r["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(r)

    total_stats["raw_rows_fetched"] = raw_rows_fetched
    total_stats["unique_tickets"] = len(unique_rows)
    total_stats["duplicates_removed"] = raw_rows_fetched - len(unique_rows)
    return unique_rows, total_stats


def check_auth_failure():
    """Call a fresh MockTicketAPI without auth header through our error handler."""
    fresh_api = MockTicketAPI()
    auth_status = None
    auth_retried = False
    try:
        _get_with_retry(fresh_api, page=1, per_page=50, headers={}, sleep=lambda s: None)
    except RuntimeError as exc:
        msg = str(exc)
        if "401" in msg:
            auth_status = 401
        elif "400" in msg:
            auth_status = 400
        auth_retried = fresh_api.calls > 1
    return auth_status, auth_retried


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    _, stats = fetch_all(api, per_page=50, sleep=lambda s: None)
    auth_status, auth_retried = check_auth_failure()

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Wrote outputs/ingest_report.json:", report)


if __name__ == "__main__":
    main()
