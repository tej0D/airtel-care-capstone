"""Build data/care.db from clean CSVs and verify relational constraints."""
import os
import sqlite3
import pandas as pd


def get_connection(db_path="data/care.db"):
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_database(con):
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")

    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    subs = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    subs_db = pd.DataFrame({
        "subscriber_id": subs["subscriber_id"],
        "name": subs["name"],
        "phone": subs["phone"],
        "city": subs["city"],
        "plan_id": subs["plan_id"],
        "contract": subs["contract"],
        "tenure_months": subs["tenure_months"].astype(int),
        "monthly_charges_inr": subs["monthly_charges_inr"].astype(float),
        "support_calls_30d": subs["support_calls_30d"].astype(int),
        "autopay": subs["autopay"].map({"Yes": 1, "No": 0}).astype(int),
        "signup_date": subs["signup_date"].replace("", None),
        "cancellation_reason": subs["cancellation_reason"].replace("", None),
        "retention_offer_declined": subs["retention_offer_declined"].astype(int),
        "churned": subs["churned"].astype(int),
    })
    subs_db.to_sql("subscribers", con, if_exists="append", index=False)

    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)

    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    tickets_db = pd.DataFrame({
        "ticket_id": tickets["ticket_id"],
        "subscriber_id": tickets["subscriber_id"],
        "created_at": tickets["created_at"],
        "category": tickets["category"],
        "channel": tickets["channel"],
        "priority": tickets["priority"],
        "city": tickets["city"],
        "agent_id": tickets["agent_id"],
        "resolution_hours": pd.to_numeric(tickets["resolution_hours"], errors="coerce"),
        "text": tickets["text"],
    })
    tickets_db.to_sql("tickets", con, if_exists="append", index=False)

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)
    con.commit()


def run_constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    results = []

    def try_insert(name, sql, params):
        con.execute("BEGIN")
        try:
            con.execute(sql, params)
            results.append({"test": name, "raised": False, "message": "no error"})
        except sqlite3.IntegrityError as exc:
            results.append({"test": name, "raised": True, "message": str(exc)})
        finally:
            con.rollback()

    base_sub_sql = (
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, "
        "tenure_months, monthly_charges_inr, support_calls_30d, autopay, signup_date, "
        "cancellation_reason, retention_offer_declined, churned) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )

    try_insert(
        "fk_unknown_plan",
        base_sub_sql,
        ("S9991", "Test User", "9000000001", "Delhi", "P99", "month-to-month", 12, 599.0, 0, 1, None, None, 0, 0),
    )
    try_insert(
        "pk_duplicate",
        base_sub_sql,
        ("S0001", "Test User", "9000000002", "Delhi", "P01", "month-to-month", 12, 599.0, 0, 1, None, None, 0, 0),
    )
    try_insert(
        "unique_phone",
        base_sub_sql,
        ("S9992", "Test User", existing_phone, "Delhi", "P01", "month-to-month", 12, 599.0, 0, 1, None, None, 0, 0),
    )
    try_insert(
        "not_null_name",
        base_sub_sql,
        ("S9993", None, "9000000003", "Delhi", "P01", "month-to-month", 12, 599.0, 0, 1, None, None, 0, 0),
    )
    try_insert(
        "fk_unknown_subscriber",
        "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, resolution_hours, text) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("T9999", "S9999", "2026-08-05T10:00:00", "billing", "app", "Low", "Delhi", "A01", 10.0, "test"),
    )

    # 6th test: defaults
    con.execute("BEGIN")
    try:
        con.execute(
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, "
            "tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("S9994", "Default User", "9000000004", "Delhi", "P01", "month-to-month", 12, 599.0, 1, 0, 0),
        )
        country, calls = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9994'"
        ).fetchone()
        results.append({
            "test": "defaults",
            "raised": False,
            "message": f"country={country};support_calls_30d={calls}",
        })
    finally:
        con.rollback()

    return pd.DataFrame(results)


def main():
    os.makedirs("outputs", exist_ok=True)
    con = get_connection()
    try:
        load_database(con)
        counts = []
        for tbl in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]:
            n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            counts.append({"table": tbl, "rows": n})
        pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False)

        tests_df = run_constraint_tests(con)
        tests_df.to_csv("outputs/constraint_tests.csv", index=False)
        print("Built data/care.db successfully.")
    finally:
        con.close()


if __name__ == "__main__":
    main()
