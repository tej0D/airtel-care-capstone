"""Reconcile SQLite query results against pandas and DuckDB, and benchmark q07/q08.
Note: SQL rounds a half away from zero while pandas rounds it to the even digit,
so the two engines can differ by 0.01 on an exact half.
"""
import os
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


def dataframes_match(df_sql, df_other):
    if len(df_sql) != len(df_other) or list(df_sql.columns) != list(df_other.columns):
        return False
    for col in df_sql.columns:
        if pd.api.types.is_numeric_dtype(df_sql[col]) or pd.api.types.is_numeric_dtype(df_other[col]):
            a = df_sql[col].astype(float).to_numpy()
            b = df_other[col].astype(float).to_numpy()
            if not np.all(np.isclose(a, b, atol=0.01 + 1e-9, rtol=0, equal_nan=True)):
                return False
        else:
            if not (df_sql[col].astype(str).values == df_other[col].astype(str).values).all():
                return False
    return True


def pandas_q02(plans, subs):
    m = plans.merge(subs, on="plan_id", how="inner")
    out = (
        m.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_sum=("churned", "sum"),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = (100.0 * out["churn_sum"] / out["subscribers"]).round(2)
    return out[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]


def pandas_q03(plans, subs):
    m = plans.merge(subs[["plan_id", "subscriber_id"]], on="plan_id", how="left")
    out = (
        m.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    return out[["plan_id", "plan_name", "subscribers"]]


def pandas_q05(tickets):
    bill = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"].unique())
    rtr = set(tickets.loc[tickets["category"] == "router", "subscriber_id"].unique())
    return pd.DataFrame([{
        "n_union_all": len(bill) + len(rtr),
        "n_union": len(bill | rtr),
        "n_intersect": len(bill & rtr),
        "n_billing_only": len(bill - rtr),
    }])


def pandas_q07(subs):
    df = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    out = df[df["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)
    return out[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]]


def pandas_q08(usage):
    df = usage.sort_values(["subscriber_id", "month"]).copy()
    df["usage_sep_gb"] = df.groupby("subscriber_id")["data_gb"].shift(1)
    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .round(2)
    )
    oct_df = df[df["month"] == "2026-10"].copy()
    oct_df = oct_df.rename(columns={"data_gb": "usage_oct_gb"})
    oct_df["usage_change_pct"] = (
        100.0 * (oct_df["usage_oct_gb"] - oct_df["usage_sep_gb"]) / oct_df["usage_sep_gb"]
    ).round(2)
    return (
        oct_df[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )


def duckdb_q07(subs):
    return duckdb.sql("""
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
            FROM subs
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM ranked
        WHERE row_num <= 3
        ORDER BY city ASC, row_num ASC
    """).df()


def duckdb_q08(usage):
    return duckdb.sql("""
        WITH usage_win AS (
            SELECT
                subscriber_id,
                month,
                data_gb AS usage_oct_gb,
                LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS raw_3m_avg
            FROM usage
        )
        SELECT
            subscriber_id,
            usage_oct_gb,
            usage_sep_gb,
            ROUND(100.0 * (usage_oct_gb - usage_sep_gb) / usage_sep_gb, 2) AS usage_change_pct,
            ROUND(raw_3m_avg, 2) AS usage_3m_avg_gb
        FROM usage_win
        WHERE month = '2026-10'
        ORDER BY subscriber_id ASC
    """).df()


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists("outputs/sql_q09_features.csv"):
        shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    plans = pd.read_csv("data/plans.csv")
    subs = pd.read_csv("data/clean/subscribers.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    recon_rows = []
    checks = [
        ("q02_plan_summary", "pandas", lambda: pandas_q02(plans, subs)),
        ("q03_plan_leftjoin", "pandas", lambda: pandas_q03(plans, subs)),
        ("q05_set_operations", "pandas", lambda: pandas_q05(tickets)),
        ("q07_top_per_city", "pandas", lambda: pandas_q07(subs)),
        ("q08_usage_trend", "pandas", lambda: pandas_q08(usage)),
        ("q07_top_per_city", "duckdb", lambda: duckdb_q07(subs)),
    ]
    for qname, eng, fn in checks:
        df_sql = pd.read_csv(f"outputs/sql_{qname}.csv")
        df_other = fn()
        recon_rows.append({
            "query": qname,
            "engine": eng,
            "rows_sql": len(df_sql),
            "rows_other": len(df_other),
            "match": dataframes_match(df_sql, df_other),
        })
    pd.DataFrame(recon_rows).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    # Unpaged q01 count
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    unpaged_count = con.execute(
        "SELECT COUNT(*) FROM subscribers "
        "WHERE city IN ('Delhi', 'Pune') "
        "AND monthly_charges_inr BETWEEN 600 AND 900 "
        "AND name LIKE 'A%'"
    ).fetchone()[0]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{unpaged_count}\n")

    # Benchmark q07 and q08 across SQLite, pandas, DuckDB
    import re
    sql_text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", sql_text, flags=re.M)
    sql_map = {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}

    timings = []
    for qname, pd_fn, duck_fn in [
        ("q07_top_per_city", lambda: pandas_q07(subs), lambda: duckdb_q07(subs)),
        ("q08_usage_trend", lambda: pandas_q08(usage), lambda: duckdb_q08(usage)),
    ]:
        t0 = time.perf_counter()
        pd.read_sql_query(sql_map[qname], con)
        timings.append({"engine": "sqlite", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

        t0 = time.perf_counter()
        pd_fn()
        timings.append({"engine": "pandas", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

        t0 = time.perf_counter()
        duck_fn()
        timings.append({"engine": "duckdb", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

    con.close()
    pd.DataFrame(timings).to_csv("outputs/engine_comparison.csv", index=False)
    print("Reconciliation complete.")


if __name__ == "__main__":
    main()
