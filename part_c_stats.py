"""Part C: Descriptive statistics, outliers, sampling, CLT, hypothesis tests, CIs, and error rates."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv")
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    vals = closed["resolution_hours"].astype(float)

    # 1. Descriptives and outliers
    n = len(vals)
    mean_v = float(vals.mean())
    median_v = float(vals.median())
    std_s = float(vals.std(ddof=1))
    std_p = float(vals.std(ddof=0))
    skew_v = float(vals.skew())
    q1 = float(vals.quantile(0.25))
    q3 = float(vals.quantile(0.75))
    iqr = q3 - q1

    desc_rows = [
        ("n", n),
        ("mean", round(mean_v, 4)),
        ("median", round(median_v, 4)),
        ("std_sample", round(std_s, 4)),
        ("std_population", round(std_p, 4)),
        ("skew", round(skew_v, 4)),
        ("q1", round(q1, 4)),
        ("q3", round(q3, 4)),
    ]
    pd.DataFrame(desc_rows, columns=["metric", "value"]).to_csv("outputs/descriptives.csv", index=False)

    out_rows = [
        ("iqr", 1.0, int((vals > q3 + 1.0 * iqr).sum())),
        ("iqr", 1.5, int((vals > q3 + 1.5 * iqr).sum())),
        ("iqr", 3.0, int((vals > q3 + 3.0 * iqr).sum())),
        ("z_score", 3, int((((vals - mean_v) / std_p).abs() > 3).sum())),
    ]
    pd.DataFrame(out_rows, columns=["method", "parameter", "count"]).to_csv("outputs/outliers.csv", index=False)

    # 2. Sampling and CLT
    pop_shares = closed["city"].value_counts(normalize=True)
    all_cities = pop_shares.index

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    samp_rows = []
    for name, s in [("srs", srs), ("stratified", stratified), ("convenience", convenience)]:
        s_shares = s["city"].value_counts(normalize=True).reindex(all_cities, fill_value=0.0)
        tvd = float(0.5 * (s_shares - pop_shares).abs().sum())
        m_err = float(abs(s["resolution_hours"].mean() - mean_v))
        samp_rows.append({"method": name, "n": len(s), "mean_error": round(m_err, 6), "city_tvd": round(tvd, 6)})
    pd.DataFrame(samp_rows).to_csv("outputs/sampling.csv", index=False)

    rng_clt = np.random.default_rng(42)
    arr = vals.to_numpy()
    means = np.array([rng_clt.choice(arr, size=50, replace=True).mean() for _ in range(500)])
    emp_sd = float(means.std(ddof=1))
    theo_se = float(std_p / np.sqrt(50))
    clt_out = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(means).skew()), 4),
        "skew_of_population": round(skew_v, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_out, f, indent=2)

    # 3. Hypothesis tests
    ht_rows = []

    # T1: one-sample H0 mean = 24
    t1_stat = (mean_v - 24.0) / (std_s / np.sqrt(n))
    t1_df = n - 1
    t1_p = float(2.0 * stats.t.sf(abs(t1_stat), t1_df))
    ht_rows.append({
        "test_id": "T1",
        "description": "One-sample t-test: mean resolution hours = 24",
        "statistic": round(float(t1_stat), 4),
        "df": t1_df,
        "p_value": t1_p,
        "decision": "reject_H0" if t1_p < 0.05 else "fail_to_reject_H0",
    })

    # T2: weekday vs weekend
    dt = pd.to_datetime(closed["created_at"])
    wday = closed.loc[dt.dt.dayofweek < 5, "resolution_hours"].to_numpy()
    wend = closed.loc[dt.dt.dayofweek >= 5, "resolution_hours"].to_numpy()
    n1, n2 = len(wday), len(wend)
    s1, s2 = wday.std(ddof=1), wend.std(ddof=1)
    t2_stat = (wday.mean() - wend.mean()) / np.sqrt((s1 ** 2) / n1 + (s2 ** 2) / n2)
    t2_df = n1 + n2 - 2
    t2_p = float(2.0 * stats.t.sf(abs(t2_stat), t2_df))
    ht_rows.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend resolution hours",
        "statistic": round(float(t2_stat), 4),
        "df": t2_df,
        "p_value": t2_p,
        "decision": "reject_H0" if t2_p < 0.05 else "fail_to_reject_H0",
    })

    # T3: paired agents
    agents = pd.read_csv("data/agents.csv")
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3_stat = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
    t3_df = len(diff) - 1
    t3_p = float(2.0 * stats.t.sf(abs(t3_stat), t3_df))
    ht_rows.append({
        "test_id": "T3",
        "description": "Paired t-test: agent hours_before - hours_after = 0",
        "statistic": round(float(t3_stat), 4),
        "df": t3_df,
        "p_value": t3_p,
        "decision": "reject_H0" if t3_p < 0.05 else "fail_to_reject_H0",
    })

    # T4: one-way ANOVA on 4 metro cities
    metros = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    metro_df = closed[closed["city"].isin(metros)].copy()
    groups = [metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy() for c in metros]
    f_stat, t4_p = stats.f_oneway(*groups)
    ht_rows.append({
        "test_id": "T4",
        "description": "One-way ANOVA: resolution hours across 4 metro cities",
        "statistic": round(float(f_stat), 4),
        "df": len(metros) - 1,
        "p_value": float(t4_p),
        "decision": "reject_H0" if t4_p < 0.05 else "fail_to_reject_H0",
    })

    # T5: chi-square city vs channel
    ct = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2_stat, t5_p, t5_df, _ = stats.chi2_contingency(ct)
    ht_rows.append({
        "test_id": "T5",
        "description": "Chi-square test: city vs channel in 4 metro cities",
        "statistic": round(float(chi2_stat), 4),
        "df": int(t5_df),
        "p_value": float(t5_p),
        "decision": "reject_H0" if t5_p < 0.05 else "fail_to_reject_H0",
    })

    pd.DataFrame(ht_rows).to_csv("outputs/hypothesis_tests.csv", index=False)

    # 4. Confidence intervals and error rates
    ci_rows = []
    for city in metros:
        g = metro_df.loc[metro_df["city"] == city, "resolution_hours"].to_numpy()
        nc = len(g)
        mc = float(g.mean())
        se = float(g.std(ddof=1) / np.sqrt(nc))
        t_crit = float(stats.t.ppf(0.975, nc - 1))
        ci_rows.append({
            "city": city,
            "n": nc,
            "mean": round(mc, 4),
            "ci_low": round(mc - t_crit * se, 4),
            "ci_high": round(mc + t_crit * se, 4),
        })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    err_rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = arr - arr.mean() + true_mean
        rng_err = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, sample_size - 1))
        rejects = 0
        for _ in range(2000):
            samp = rng_err.choice(pop, size=sample_size, replace=True)
            t_val = (samp.mean() - 24.0) / (samp.std(ddof=1) / np.sqrt(sample_size))
            if abs(t_val) > t_crit:
                rejects += 1
        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rejects / 2000.0, 4),
        })
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)
    print("Part C stats complete.")


if __name__ == "__main__":
    main()
