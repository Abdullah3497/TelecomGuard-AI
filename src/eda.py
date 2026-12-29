"""Exploratory data analysis: 10 saved figures + data-driven interpretations.

Every interpretation sentence is computed from the data (no hand-typed numbers),
and written to reports/eda_insights.md so the README/notebook can quote it.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config

PALETTE = {0: config.COLOR_RETAINED, 1: config.COLOR_CHURNED}
LABELS = {0: "Retained", 1: "Churned"}


def _style():
    sns.set_theme(style="whitegrid", rc={
        "axes.edgecolor": "#c2c2c2", "grid.color": "#e7e7e7",
        "axes.titleweight": "bold", "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def _save(fig, name: str):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def _rate_by(df, col):
    """Churn rate (%) per category, sorted descending."""
    return (df.groupby(col)[config.TARGET].mean() * 100).sort_values(ascending=False)


def _bar_rate(df, col, title, fname, order=None, rotate=0):
    rates = _rate_by(df, col)
    if order:
        rates = rates.reindex(order)
    counts = df[col].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(rates.index.astype(str), rates.values, color=config.COLOR_CHURNED, width=0.6)
    overall = df[config.TARGET].mean() * 100
    ax.axhline(overall, color=config.COLOR_RETAINED, ls="--", lw=1.5,
               label=f"Overall churn rate ({overall:.1f}%)")
    for b, k in zip(bars, rates.index):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6,
                f"{b.get_height():.1f}%\n(n={counts[k]:,})", ha="center", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel(col)
    ax.set_ylabel("Churn rate (%)")
    ax.set_ylim(0, rates.max() * 1.25)
    ax.legend(loc="upper right", frameon=False)
    plt.setp(ax.get_xticklabels(), rotation=rotate, ha="right" if rotate else "center")
    return _save(fig, fname), rates


def run_eda(df: pd.DataFrame) -> dict:
    """Create all figures; return {figure_name: (path, interpretation)}."""
    _style()
    d = df.copy()
    d["ChurnLabel"] = d[config.TARGET].map(LABELS)
    out = {}
    n = len(d)

    # 1. churn distribution --------------------------------------------------
    counts = d[config.TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar([LABELS[i] for i in counts.index], counts.values,
                  color=[PALETTE[i] for i in counts.index], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 60, f"{v:,}\n({v / n:.1%})", ha="center")
    ax.set_title("Churn distribution")
    ax.set_xlabel("Customer status")
    ax.set_ylabel("Number of customers")
    ax.set_ylim(0, counts.max() * 1.18)
    out["01_churn_distribution"] = (_save(fig, "01_churn_distribution.png"),
        f"{counts[1]:,} of {n:,} customers ({counts[1] / n:.1%}) churned, so the classes are "
        f"imbalanced (about {counts[0] / counts[1]:.1f} retained per churner). Accuracy alone would be "
        f"misleading: always predicting 'stay' would already score {counts[0] / n:.1%}.")

    # 2. contract -----------------------------------------------------------
    p, r = _bar_rate(d, "Contract", "Churn rate by contract type", "02_churn_by_contract.png",
                     order=["Month-to-month", "One year", "Two year"])
    out["02_churn_by_contract"] = (p,
        f"Month-to-month customers churn at {r['Month-to-month']:.1f}%, versus {r['One year']:.1f}% on "
        f"one-year and {r['Two year']:.1f}% on two-year contracts: longer commitments are strongly "
        "associated with retention.")

    # 3. tenure -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k in (0, 1):
        axes[0].hist(d.loc[d[config.TARGET] == k, "tenure"], bins=36, alpha=0.65,
                     color=PALETTE[k], label=LABELS[k])
    axes[0].set_title("Tenure distribution by churn status")
    axes[0].set_xlabel("Tenure (months)")
    axes[0].set_ylabel("Number of customers")
    axes[0].legend(frameon=False)
    bins = [-1, 6, 12, 24, 48, 72]
    names = ["0-6", "7-12", "13-24", "25-48", "49-72"]
    d["TenureGroup"] = pd.cut(d["tenure"], bins=bins, labels=names)
    tr = d.groupby("TenureGroup", observed=True)[config.TARGET].mean() * 100
    axes[1].plot(names, tr.values, marker="o", color=config.COLOR_CHURNED, lw=2)
    for x, v in zip(names, tr.values):
        axes[1].text(x, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
    axes[1].set_title("Churn rate by tenure group")
    axes[1].set_xlabel("Tenure group (months)")
    axes[1].set_ylabel("Churn rate (%)")
    axes[1].set_ylim(0, tr.max() * 1.2)
    out["03_churn_by_tenure"] = (_save(fig, "03_churn_by_tenure.png"),
        f"Churn is highest early on ({tr.iloc[0]:.1f}% for 0-6 months) and falls steadily to "
        f"{tr.iloc[-1]:.1f}% after 4 years. Median tenure is {d.loc[d[config.TARGET] == 1, 'tenure'].median():.0f} "
        f"months for churners vs {d.loc[d[config.TARGET] == 0, 'tenure'].median():.0f} for retained customers.")

    # 4. internet service ---------------------------------------------------
    p, r = _bar_rate(d, "InternetService", "Churn rate by internet service", "04_churn_by_internet.png",
                     order=["Fiber optic", "DSL", "No"])
    out["04_churn_by_internet"] = (p,
        f"Fiber-optic customers churn at {r['Fiber optic']:.1f}%, compared with {r['DSL']:.1f}% for DSL "
        f"and {r['No']:.1f}% for customers without internet. Fiber is also the most expensive service, "
        "so price and quality expectations may both play a part (this is an association, not proof of cause).")

    # 5. monthly charges vs churn ------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.boxplot(data=d, x="ChurnLabel", y="MonthlyCharges", order=["Retained", "Churned"],
                palette={"Retained": config.COLOR_RETAINED, "Churned": config.COLOR_CHURNED},
                hue="ChurnLabel", legend=False, ax=axes[0], width=0.5)
    axes[0].set_title("Monthly charges by churn status")
    axes[0].set_xlabel("Customer status")
    axes[0].set_ylabel("Monthly charges ($)")
    for k in (0, 1):
        sns.kdeplot(d.loc[d[config.TARGET] == k, "MonthlyCharges"], ax=axes[1], fill=True,
                    color=PALETTE[k], label=LABELS[k], alpha=0.35, common_norm=False)
    axes[1].set_title("Density of monthly charges")
    axes[1].set_xlabel("Monthly charges ($)")
    axes[1].set_ylabel("Density")
    axes[1].legend(frameon=False)
    m = d.groupby(config.TARGET)["MonthlyCharges"].median()
    out["05_monthly_charges_vs_churn"] = (_save(fig, "05_monthly_charges_vs_churn.png"),
        f"Churners pay more: median ${m[1]:.2f} per month vs ${m[0]:.2f} for retained customers. "
        "The churn density peaks in the high-charge region, where fiber and many add-ons sit.")

    # 6. payment method -----------------------------------------------------
    p, r = _bar_rate(d, "PaymentMethod", "Churn rate by payment method", "06_churn_by_payment.png", rotate=20)
    out["06_churn_by_payment"] = (p,
        f"Electronic-check customers churn at {r.get('Electronic check', np.nan):.1f}%, far above the "
        f"{r.drop('Electronic check').min():.1f}-{r.drop('Electronic check').max():.1f}% seen for the other three methods "
        "(mailed check, bank transfer, credit card).")

    # 7. correlation heatmap -----------------------------------------------
    num = d[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", config.TARGET]].rename(
        columns={config.TARGET: "Churn (1=yes)"})
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                linewidths=0.5, cbar_kws={"label": "Pearson correlation"}, ax=ax)
    ax.set_title("Correlation heatmap of numerical features")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")
    out["07_correlation_heatmap"] = (_save(fig, "07_correlation_heatmap.png"),
        f"Tenure has the strongest negative correlation with churn (r = {corr.loc['tenure', 'Churn (1=yes)']:.2f}); "
        f"monthly charges correlate positively (r = {corr.loc['MonthlyCharges', 'Churn (1=yes)']:.2f}). "
        f"TotalCharges is strongly tied to tenure (r = {corr.loc['tenure', 'TotalCharges']:.2f}) because it is "
        "roughly tenure x monthly charge, so the features overlap.")

    # 8. tenure x monthly charges ------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sample = d.sample(n=min(3000, n), random_state=config.RANDOM_STATE)
    for k in (0, 1):
        s = sample[sample[config.TARGET] == k]
        ax.scatter(s["tenure"], s["MonthlyCharges"], s=14, alpha=0.45, color=PALETTE[k],
                   label=LABELS[k], edgecolor="white", linewidth=0.3)
    ax.set_title("Customer tenure and monthly charges (random sample of 3,000)")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Monthly charges ($)")
    ax.legend(frameon=False)
    hi = d[(d["tenure"] <= 12) & (d["MonthlyCharges"] >= 70)]
    lo = d[(d["tenure"] > 24) & (d["MonthlyCharges"] < 70)]
    out["08_tenure_vs_monthly_charges"] = (_save(fig, "08_tenure_vs_monthly_charges.png"),
        f"Churners cluster in the top-left (new customers with high charges): customers with tenure <= 12 months and "
        f"charges >= $70 churn at {hi[config.TARGET].mean():.1%} (n={len(hi):,}), whereas tenure > 24 months with charges < $70 "
        f"churn at only {lo[config.TARGET].mean():.1%} (n={len(lo):,}).")

    # 9. add-on services ------------------------------------------------------
    internet = d[d["InternetService"] != "No"]
    rows = []
    for s in config.ADDON_SERVICES:
        rows.append((s, internet.loc[internet[s] == "Yes", config.TARGET].mean() * 100,
                     internet.loc[internet[s] == "No", config.TARGET].mean() * 100))
    ad = pd.DataFrame(rows, columns=["Service", "Has service", "Does not have"]).set_index("Service")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ad.plot(kind="bar", ax=ax, color=[config.COLOR_RETAINED, config.COLOR_CHURNED], width=0.75)
    ax.set_title("Churn rate by add-on service (internet customers only)")
    ax.set_xlabel("Add-on service")
    ax.set_ylabel("Churn rate (%)")
    ax.legend(title="Customer", frameon=False)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    out["09_churn_by_addons"] = (_save(fig, "09_churn_by_addons.png"),
        f"Customers with OnlineSecurity or TechSupport churn at about {ad.loc['OnlineSecurity', 'Has service']:.1f}% / "
        f"{ad.loc['TechSupport', 'Has service']:.1f}%, versus {ad.loc['OnlineSecurity', 'Does not have']:.1f}% / "
        f"{ad.loc['TechSupport', 'Does not have']:.1f}% without them. Streaming add-ons show a much smaller gap.")

    # 10. contract x tenure heat ------------------------------------------------
    pivot = (d.pivot_table(index="Contract", columns="TenureGroup", values=config.TARGET,
                           aggfunc="mean", observed=True) * 100).reindex(
        ["Month-to-month", "One year", "Two year"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="Oranges", linewidths=0.5,
                cbar_kws={"label": "Churn rate (%)"}, ax=ax)
    ax.set_title("Churn rate (%) by contract type and tenure group")
    ax.set_xlabel("Tenure group (months)")
    ax.set_ylabel("Contract")
    out["10_contract_tenure_heatmap"] = (_save(fig, "10_contract_tenure_heatmap.png"),
        f"The highest churn rate ({pivot.max().max():.1f}%) is for month-to-month customers in their first 6 months; "
        "contract type matters at every tenure level, so the two effects are not just one signal.")

    # write insights file -------------------------------------------------------
    lines = ["# EDA insights (auto-generated from the data)\n"]
    for key, (path, text) in out.items():
        lines.append(f"- **{key}** (`{path.name}`): {text}")
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "eda_insights.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    from src.data_loader import load_clean
    res = run_eda(load_clean())
    for k, (p, t) in res.items():
        print(k, "->", p.name, "\n   ", t)
