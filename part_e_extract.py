"""Part E1: Validated ticket extraction with retry feedback."""
import json
import os
import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts):
    feedback = ""
    total_chars = 0
    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        total_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            obj = parse(raw)
        except Exception as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: JSON parse error ({exc})."
            continue

        problems = check(obj)
        if problems:
            last_reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems)
            continue

        return {
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "data": obj,
            "prompt_chars": total_chars,
        }

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "data": None,
        "prompt_chars": total_chars,
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).reset_index(drop=True)

    raw_texts = tickets["text"].astype(str).tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]

    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in cleaned_texts)
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2)
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({
            "chars_before": chars_before,
            "chars_after": chars_after,
            "reduction_pct": reduction_pct,
        }, f, indent=2)

    tradeoff_rows = []
    results_2 = []
    for max_att in [1, 2, 3]:
        accepted = 0
        rejected = 0
        total_attempts = 0
        total_prompt_chars = 0
        for idx, row in tickets.iterrows():
            res = extract(row["ticket_id"], cleaned_texts[idx], max_att)
            total_attempts += res["attempts"]
            total_prompt_chars += res["prompt_chars"]
            if res["status"] == "accepted":
                accepted += 1
            else:
                rejected += 1
            if max_att == 2:
                results_2.append({
                    "ticket_id": row["ticket_id"],
                    "status": res["status"],
                    "attempts": res["attempts"],
                    "failure_reason": res["failure_reason"],
                    "issue_type": res["data"]["issue_type"] if res["data"] else "",
                    "urgency": res["data"]["urgency"] if res["data"] else "",
                    "_gold_category": CATEGORY_MAP[row["category"]],
                })
        tradeoff_rows.append({
            "max_attempts": max_att,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": round(total_attempts / len(tickets), 4),
            "prompt_chars": total_prompt_chars,
        })

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)

    res2_df = pd.DataFrame(results_2)
    res2_df[["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]].to_csv(
        "outputs/extraction_results.csv", index=False
    )

    acc_df = res2_df[res2_df["status"] == "accepted"]
    agreement = float((acc_df["issue_type"] == acc_df["_gold_category"]).mean())
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({
            "accepted": int(len(acc_df)),
            "issue_type_agreement": round(agreement, 4),
        }, f, indent=2)

    print("Part E1 complete.")


if __name__ == "__main__":
    main()
