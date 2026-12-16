"""Chart-drawing functions for Part C (return matplotlib Figure objects; never save files)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def chart_city_bar(tickets):
    metros = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    closed = tickets[tickets["resolution_hours"].notna() & tickets["city"].isin(metros)]
    means = closed.groupby("city")["resolution_hours"].mean().reindex(metros)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color=["#2b5c8f", "#4a7eb5", "#d95f02", "#4a7eb5"])
    ax.set_ylim(0, max(means.values) * 1.15)
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_title(f"Hyderabad averages {means['Hyderabad']:.1f}h vs Bengaluru {means['Bengaluru']:.1f}h across 4 metros")
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    closed = tickets[tickets["resolution_hours"].notna()]
    vals = closed["resolution_hours"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=25, color="#2b5c8f", edgecolor="white")
    ax.axvline(vals.mean(), color="#d95f02", linestyle="--", label=f"Mean {vals.mean():.1f}h")
    ax.axvline(vals.median(), color="#1b9e77", linestyle=":", label=f"Median {vals.median():.1f}h")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Closed Tickets")
    ax.set_title(f"Ticket resolution is right-skewed: mean {vals.mean():.1f}h vs median {vals.median():.1f}h (n={len(vals)})")
    ax.legend()
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    num_cols = features.select_dtypes(include="number").columns
    corr = features[num_cols].corr()
    churn_corr = corr["churned"].drop("churned")
    top_feat = churn_corr.abs().idxmax()
    top_val = churn_corr[top_feat]

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title(f"Subscriber feature correlations: strongest churn link is {top_feat} ({top_val:.2f})")
    fig.tight_layout()
    return fig
