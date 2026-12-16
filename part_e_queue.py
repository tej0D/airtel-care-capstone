"""Part E5: Build urgency-only and risk-aware priority queues and evaluate churn lift."""
import json
import os
import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}


def distinct_churn_rate(queue_df):
    subs = queue_df.drop_duplicates(subset=["subscriber_id"])
    return float(subs["churned"].mean())


def main():
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv")
    ext = ext[ext["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv", usecols=["ticket_id", "subscriber_id", "created_at"])
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv", usecols=["subscriber_id", "churned"])

    df = (
        ext.merge(tickets, on="ticket_id", how="left")
        .merge(scores, on="subscriber_id", how="left")
        .merge(features, on="subscriber_id", how="left")
    )
    df["_urg_rank"] = df["urgency"].map(URGENCY_RANK)
    df["_band_rank"] = df["risk_band"].map(BAND_RANK)

    q_urg = df.sort_values(["_urg_rank", "created_at", "ticket_id"]).head(25).copy()
    q_risk = df.sort_values(["_urg_rank", "_band_rank", "created_at", "ticket_id"]).head(25).copy()

    q_risk[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False
    )

    base_rate = float(features["churned"].mean())
    urg_rate = distinct_churn_rate(q_urg)
    risk_rate = distinct_churn_rate(q_risk)

    eval_out = {
        "base_churn_rate": round(base_rate, 4),
        "urgency_only_distinct_subscribers": int(q_urg["subscriber_id"].nunique()),
        "urgency_only_churn_rate": round(urg_rate, 4),
        "risk_aware_distinct_subscribers": int(q_risk["subscriber_id"].nunique()),
        "risk_aware_churn_rate": round(risk_rate, 4),
        "risk_aware_lift": round(risk_rate / base_rate, 2),
        "urgency_only_low_band_tickets": int((q_urg["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)

    print("Part E5 complete.")


if __name__ == "__main__":
    main()
