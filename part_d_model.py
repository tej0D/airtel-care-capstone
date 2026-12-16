"""Part D: Churn modeling, leakage detection, model comparison, imbalance handling, and threshold optimization."""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CANDIDATES = NUMERIC_CANDIDATES + ["line", "contract"]


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("outputs/subscriber_features.csv")
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    X = pd.get_dummies(df[CANDIDATES], columns=["line", "contract"], drop_first=True).astype(float)
    y = df["churned"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. Split and baseline
    lazy_pred = np.zeros(len(y_test), dtype=int)
    split_baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_pred)), 4),
        "lazy_recall": round(float(recall_score(y_test, lazy_pred, zero_division=0)), 4),
    }

    # 2. Leakage scan
    scan_df = df[NUMERIC_CANDIDATES].copy()
    scan_df["avg_resolution_hours"] = scan_df["avg_resolution_hours"].fillna(
        scan_df["avg_resolution_hours"].median()
    )
    scan_df["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    scan_df["cancellation_reason"] = (
        df["cancellation_reason"].notna() & (df["cancellation_reason"].astype(str).str.strip() != "")
    ).astype(float)

    leak_rows = []
    for col in scan_df.columns:
        auc = roc_auc_score(y, scan_df[col])
        sf_auc = max(auc, 1.0 - auc)
        leak_rows.append({
            "feature": col,
            "single_feature_auc": round(float(sf_auc), 4),
            "flagged": bool(sf_auc >= 0.90),
        })
    pd.DataFrame(leak_rows).to_csv("outputs/leakage_scan.csv", index=False)

    # Leakage model comparison
    X_with_leaks = X.copy()
    X_with_leaks["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    X_with_leaks["cancellation_reason"] = (
        df["cancellation_reason"].notna() & (df["cancellation_reason"].astype(str).str.strip() != "")
    ).astype(float)
    Xl_train, Xl_test, _, _ = train_test_split(
        X_with_leaks, y, test_size=0.2, random_state=42, stratify=y
    )

    leak_comp = []
    for variant, Xtr, Xte in [("clean", X_train, X_test), ("with_leaks", Xl_train, Xl_test)]:
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        )
        pipe.fit(Xtr, y_train)
        probs = pipe.predict_proba(Xte)[:, 1]
        abs_coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        max_idx = int(np.argmax(abs_coefs))
        other_coefs = np.delete(abs_coefs, max_idx)
        leak_comp.append({
            "variant": variant,
            "test_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "largest_abs_coefficient": round(float(abs_coefs[max_idx]), 4),
            "median_abs_other_coefficients": round(float(np.median(other_coefs)), 4),
        })
    pd.DataFrame(leak_comp).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # 3. Compare 16 models with 5-fold StratifiedKFold CV
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)),
    ]

    comp_rows = []
    for name, clf in models:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)
        res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        f1_m = float(np.mean(res["test_f1"]))
        f1_s = float(np.std(res["test_f1"], ddof=1))
        auc_m = float(np.mean(res["test_roc_auc"]))
        auc_s = float(np.std(res["test_roc_auc"], ddof=1))
        acc_m = float(np.mean(res["test_accuracy"]))
        tr_acc_m = float(np.mean(res["train_accuracy"]))
        fit_m = float(np.mean(res["fit_time"]))
        comp_rows.append({
            "model": name,
            "cv_f1_mean": round(f1_m, 4),
            "cv_f1_std": round(f1_s, 4),
            "cv_auc_mean": round(auc_m, 4),
            "cv_auc_std": round(auc_s, 4),
            "cv_auc_low": round(auc_m - 2 * auc_s, 4),
            "cv_auc_high": round(auc_m + 2 * auc_s, 4),
            "cv_accuracy_mean": round(acc_m, 4),
            "train_accuracy_mean": round(tr_acc_m, 4),
            "fit_seconds_mean": round(fit_m, 4),
        })
    pd.DataFrame(comp_rows).to_csv("outputs/model_comparison.csv", index=False)

    # 4. Imbalance handling
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    X_tr_proc = scl.fit_transform(imp.fit_transform(X_train))
    X_te_proc = scl.transform(imp.transform(X_test))

    smote = SMOTE(random_state=42)
    X_tr_smote, y_tr_smote = smote.fit_resample(X_tr_proc, y_train)
    split_baseline["smote_train_rows"] = int(len(X_tr_smote))
    split_baseline["smote_train_churners"] = int(y_tr_smote.sum())
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    imb_rows = []
    for strat, Xtr_s, ytr_s, cw in [
        ("none", X_tr_proc, y_train, None),
        ("class_weight_balanced", X_tr_proc, y_train, "balanced"),
        ("smote", X_tr_smote, y_tr_smote, None),
    ]:
        clf = LogisticRegression(max_iter=1000, class_weight=cw, random_state=42)
        clf.fit(Xtr_s, ytr_s)
        probs = clf.predict_proba(X_te_proc)[:, 1]
        preds = (probs >= 0.5).astype(int)
        imb_rows.append({
            "strategy": strat,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        })
    pd.DataFrame(imb_rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    # 5. Threshold optimization by rupees
    plain_lr = LogisticRegression(max_iter=1000, random_state=42)
    plain_lr.fit(X_tr_proc, y_train)
    test_probs = plain_lr.predict_proba(X_te_proc)[:, 1]

    thresh_rows = []
    for i in range(13):
        t = round(0.10 + 0.05 * i, 2)
        preds = (test_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))
        f1 = float(f1_score(y_test, preds, zero_division=0))
        net_val = tp * 0.35 * 4800 - (tp + fp) * 500
        thresh_rows.append({
            "threshold": t,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "net_value_inr": round(float(net_val), 2),
        })
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv("outputs/threshold_table.csv", index=False)

    best_net_row = thresh_df.loc[thresh_df["net_value_inr"].idxmax()]
    max_f1 = thresh_df["f1"].max()
    best_f1_row = thresh_df[thresh_df["f1"] == max_f1].sort_values("threshold").iloc[0]

    chosen_t = float(best_net_row["threshold"])
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump({
            "threshold": chosen_t,
            "net_value_inr": float(best_net_row["net_value_inr"]),
            "f1_optimal_threshold": float(best_f1_row["threshold"]),
            "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
        }, f, indent=2)

    # 6. Coefficients and out-of-fold scores
    coef_df = pd.DataFrame({
        "feature": X.columns,
        "coefficient": np.round(plain_lr.coef_[0], 4),
    })
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    oof_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    oof_probs = cross_val_predict(oof_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_probs_rounded = np.round(oof_probs, 4)

    def assign_band(p):
        if p >= chosen_t:
            return "High"
        if p >= chosen_t / 2.0:
            return "Medium"
        return "Low"

    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": oof_probs_rounded,
        "risk_band": [assign_band(p) for p in oof_probs_rounded],
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    scores_with_y = scores_df.copy()
    scores_with_y["churned"] = y.values
    rows_per_band = {b: int((scores_with_y["risk_band"] == b).sum()) for b in ["High", "Medium", "Low"]}
    churn_rate_per_band = {
        b: round(float(scores_with_y.loc[scores_with_y["risk_band"] == b, "churned"].mean()), 4)
        for b in ["High", "Medium", "Low"]
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "oof_roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
            "threshold": chosen_t,
            "rows_per_band": rows_per_band,
            "churn_rate_per_band": churn_rate_per_band,
        }, f, indent=2)

    print("Part D complete.")


if __name__ == "__main__":
    main()
