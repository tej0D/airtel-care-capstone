"""Audit, validate, clean subscriber, ticket, and usage data, and run imputation experiment."""
import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, safe_float, safe_int, validate_record

MISSING_TOKENS = {"", "NA", "null", "None"}

SUBSCRIBER_COLS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]


def is_missing_raw(val):
    return str(val).strip() in MISSING_TOKENS


def audit_raw(raw_df, plans_df):
    """Run the 14 audit checks on raw_subscribers.csv."""
    valid_plans = set(plans_df["plan_id"].astype(str).str.strip())

    rows = len(raw_df)
    exact_dups = int(raw_df.duplicated(keep="first").sum())
    after_exact = raw_df.drop_duplicates(keep="first")
    key_dups = int(after_exact.duplicated(subset=["subscriber_id"], keep="first").sum())

    missing_tenure = int(raw_df["tenure_months"].apply(is_missing_raw).sum())
    missing_charges = int(raw_df["monthly_charges_inr"].apply(is_missing_raw).sum())
    missing_calls = int(raw_df["support_calls_30d"].apply(is_missing_raw).sum())
    missing_plan = int(raw_df["plan_id"].apply(is_missing_raw).sum())

    contract_distinct_raw = int(raw_df["contract"].nunique(dropna=False))
    city_distinct_raw = int(raw_df["city"].nunique(dropna=False))

    ten_num = raw_df["tenure_months"].apply(lambda v: None if is_missing_raw(v) else safe_int(str(v).strip()))
    chg_num = raw_df["monthly_charges_inr"].apply(lambda v: None if is_missing_raw(v) else safe_float(str(v).strip()))
    tot_num = raw_df["total_billed_inr"].apply(lambda v: None if is_missing_raw(v) else safe_float(str(v).strip()))

    tenure_out_of_range = int(sum(1 for t in ten_num if t is not None and (t < 1 or t > 72)))
    charges_not_positive = int(sum(1 for c in chg_num if c is not None and c <= 0))

    billing_mismatch = 0
    for t, c, tot in zip(ten_num, chg_num, tot_num):
        if t is not None and 1 <= t <= 72 and c is not None and c > 0 and tot is not None:
            if abs(tot - t * c) > 1e-6:
                billing_mismatch += 1

    unparseable_signup = int(pd.to_datetime(raw_df["signup_date"], errors="coerce").isna().sum())
    unknown_plan = int(sum(
        1 for p in raw_df["plan_id"]
        if not is_missing_raw(p) and str(p).strip() not in valid_plans
    ))

    checks = [
        ("rows", rows),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups),
        ("missing_tenure_months", missing_tenure),
        ("missing_monthly_charges_inr", missing_charges),
        ("missing_support_calls_30d", missing_calls),
        ("missing_plan_id", missing_plan),
        ("contract_distinct_raw", contract_distinct_raw),
        ("city_distinct_raw", city_distinct_raw),
        ("tenure_out_of_range", tenure_out_of_range),
        ("monthly_charges_not_positive", charges_not_positive),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", unparseable_signup),
        ("unknown_plan_id", unknown_plan),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def validate_dataframe(df, stage):
    """Validate every record in df against SCHEMA and return (rows_list, rows_with_any_violation)."""
    counts = {}
    rows_with_any = 0
    for rec in df.to_dict(orient="records"):
        v = validate_record(rec, SCHEMA)
        if v:
            rows_with_any += 1
            for field, rule in v:
                counts[(field, rule)] = counts.get((field, rule), 0) + 1
    out_rows = [
        {"stage": stage, "field": field, "rule": rule, "violations": count}
        for (field, rule), count in sorted(counts.items())
    ]
    out_rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})
    return out_rows


def clean_subscribers(raw_df, plans_df):
    """Clean raw_subscribers according to the 10 ordered rules."""
    df = raw_df.copy()
    valid_plans = set(plans_df["plan_id"].astype(str).str.strip())

    # 1. Trim every column and collapse repeated inner spaces
    for col in df.columns:
        df[col] = df[col].astype(str).apply(lambda x: " ".join(x.split()))

    # 2. Turn "", NA, null, None into missing in every column except cancellation_reason
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].replace(list(MISSING_TOKENS), np.nan)

    # 3. Standardize name, phone, contract, city
    df["name"] = df["name"].apply(lambda x: x.title() if pd.notna(x) else x)
    df["phone"] = df["phone"].apply(
        lambda x: re.sub(r"\D", "", x)[-10:] if pd.notna(x) else x
    )

    def fix_contract(val):
        if pd.isna(val):
            return val
        s = val.lower().replace(" ", "-")
        if s == "mnth-to-month":
            s = "month-to-month"
        return s

    df["contract"] = df["contract"].apply(fix_contract)
    df["city"] = df["city"].apply(lambda x: x.title() if pd.notna(x) else x)

    # 4. Drop exact duplicate rows (keep first); then deduplicate subscriber_id by latest last_updated (tie: later in file)
    n_before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_duplicates_dropped = n_before_exact - len(df)

    df["_orig_pos"] = range(len(df))
    df["_last_upd_dt"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df = df.sort_values(
        by=["subscriber_id", "_last_upd_dt", "_orig_pos"],
        ascending=[True, True, True],
        kind="mergesort",
    )
    n_before_key = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_key_duplicates_dropped = n_before_key - len(df)
    df = df.drop(columns=["_orig_pos", "_last_upd_dt"])

    # 5. Reject every row whose plan_id is missing or not in plans.csv
    rejected_subs = []
    keep_mask = []
    for _, row in df.iterrows():
        pid = row["plan_id"]
        sid = row["subscriber_id"]
        if pd.isna(pid):
            rejected_subs.append({"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"})
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected_subs.append({"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"})
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df = df[keep_mask].copy()

    # 6. Convert numeric columns; out-of-range tenure and non-positive charges become missing
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
                "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # 7. Impute and add *_imputed flags
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    # 8. signup_date
    parsed_dates = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_dates.isna()
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")

    # 9. billing_mismatch (only where neither tenure nor charges were imputed)
    neither_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    expected_total = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = neither_imputed & (df["total_billed_inr"].notna()) & (
        (df["total_billed_inr"] - expected_total).abs() > 1e-6
    )

    # 10. Sort, cast ints, select exact columns
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)
    df["monthly_charges_inr"] = df["monthly_charges_inr"].astype(float)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")

    df = df[SUBSCRIBER_COLS]
    stats = {
        "exact_duplicates_dropped": int(exact_duplicates_dropped),
        "stale_key_duplicates_dropped": int(stale_key_duplicates_dropped),
        "rejected_subscribers": len(rejected_subs),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
    }
    return df, rejected_subs, stats


def clean_tickets(raw_tickets, clean_sub_ids):
    """Filter tickets to clean subscribers, parse created_at, order by ticket_id."""
    kept = []
    rejected = []
    for t in raw_tickets:
        if t["subscriber_id"] not in clean_sub_ids:
            rejected.append({
                "entity": "ticket",
                "record_id": t["ticket_id"],
                "reason": "orphan_subscriber",
            })
            continue
        row = dict(t)
        row["created_at"] = pd.to_datetime(row["created_at"]).strftime("%Y-%m-%dT%H:%M:%S")
        row["resolution_hours"] = "" if row["resolution_hours"] is None else row["resolution_hours"]
        kept.append(row)

    df = pd.DataFrame(kept)
    df = df.sort_values("ticket_id").reset_index(drop=True)
    cols = ["ticket_id", "subscriber_id", "created_at", "category", "channel",
            "priority", "city", "agent_id", "resolution_hours", "text"]
    return df[cols], rejected


def clean_usage(raw_usage_df, clean_sub_ids):
    """Filter monthly_usage to clean subscribers."""
    df = raw_usage_df.copy()
    is_valid = df["subscriber_id"].isin(clean_sub_ids)
    rejected_df = df[~is_valid]
    rejected = [
        {
            "entity": "monthly_usage",
            "record_id": f"{r['subscriber_id']}|{r['month']}",
            "reason": "orphan_subscriber",
        }
        for _, r in rejected_df.iterrows()
    ]
    kept_df = df[is_valid].reset_index(drop=True)
    return kept_df, rejected


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_once(raw_subs_df, plans_df, raw_tickets, raw_usage_df):
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    clean_subs, rejected_subs, sub_stats = clean_subscribers(raw_subs_df, plans_df)
    clean_subs.to_csv("data/clean/subscribers.csv", index=False)

    clean_sub_ids = set(clean_subs["subscriber_id"])
    clean_tix, rejected_tix = clean_tickets(raw_tickets, clean_sub_ids)
    clean_tix.to_csv("data/clean/tickets.csv", index=False)

    clean_usg, rejected_usg = clean_usage(raw_usage_df, clean_sub_ids)
    clean_usg.to_csv("data/clean/monthly_usage.csv", index=False)

    rejected_all = rejected_subs + rejected_tix + rejected_usg
    pd.DataFrame(rejected_all, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )
    sha = file_sha256("data/clean/subscribers.csv")
    return clean_subs, clean_tix, clean_usg, sub_stats, len(rejected_tix), len(rejected_usg), sha


def run_imputation_experiment(clean_subs):
    """Measure MAE of global_mean, global_median, and plan_median on 200 held-out charges."""
    valid = clean_subs[~clean_subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(valid)
    rng = random.Random(7)
    holdout_idx = set(rng.sample(range(n), 200))
    train = valid.loc[~valid.index.isin(holdout_idx)]
    test = valid.loc[valid.index.isin(holdout_idx)]

    g_mean = train["monthly_charges_inr"].mean()
    g_median = train["monthly_charges_inr"].median()
    p_medians = train.groupby("plan_id")["monthly_charges_inr"].median().to_dict()

    actual = test["monthly_charges_inr"].values
    mae_g_mean = float(np.mean(np.abs(actual - g_mean)))
    mae_g_median = float(np.mean(np.abs(actual - g_median)))
    mae_p_median = float(np.mean(np.abs(actual - test["plan_id"].map(p_medians).values)))

    exp_df = pd.DataFrame([
        {"strategy": "global_mean", "mae_inr": round(mae_g_mean, 2)},
        {"strategy": "global_median", "mae_inr": round(mae_g_median, 2)},
        {"strategy": "plan_median", "mae_inr": round(mae_p_median, 2)},
    ])
    exp_df.to_csv("outputs/imputation_experiment.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    raw_subs_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    raw_usage_df = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    raw_tickets, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)

    # Audit
    audit_df = audit_raw(raw_subs_df, plans_df)
    audit_df.to_csv("outputs/audit_report.csv", index=False)

    # Validation on raw
    val_raw = validate_dataframe(raw_subs_df, "raw")

    # Run cleaning twice to verify repeatability
    _, _, _, _, _, _, sha1 = run_once(raw_subs_df, plans_df, raw_tickets, raw_usage_df)
    clean_subs, clean_tix, clean_usg, sub_stats, rej_tix, rej_usg, sha2 = run_once(
        raw_subs_df, plans_df, raw_tickets, raw_usage_df
    )

    # Validation on clean (as strings)
    clean_str_df = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    val_clean = validate_dataframe(clean_str_df, "clean")
    pd.DataFrame(val_raw + val_clean).to_csv("outputs/validation_report.csv", index=False)

    # Clean log
    clean_log = {
        **sub_stats,
        "subscribers_out": len(clean_subs),
        "tickets_out": len(clean_tix),
        "usage_rows_out": len(clean_usg),
        "rejected_tickets": rej_tix,
        "rejected_usage_rows": rej_usg,
        "sha256_run1": sha1,
        "sha256_run2": sha2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_log, f, indent=2)

    # Imputation experiment
    run_imputation_experiment(clean_subs)
    print("Part A clean complete. sha256 match:", sha1 == sha2)


if __name__ == "__main__":
    main()
