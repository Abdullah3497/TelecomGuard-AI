"""Metrics and evaluation figures (all computed from real predictions)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)

from src import config

MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac"]  # categorical slots 1,2,3,7,5


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Accuracy, precision, recall, F1, ROC-AUC and confusion counts at a threshold."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, proba),
        "Threshold": float(threshold),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def best_f1_threshold(y_true, proba) -> float:
    """Threshold (0.05 ... 0.95) that maximises F1 on the given predictions."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def text_report(y_true, proba, threshold) -> str:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return classification_report(y_true, pred, target_names=["Retained", "Churned"], digits=3)


# ------------------------------------------------------------------ figures
def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bars(table: pd.DataFrame, name="model_comparison_bar.png"):
    metrics = ["Precision", "Recall", "F1", "ROC_AUC"]
    models = table["Model"].tolist()
    x = np.arange(len(models))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.8))
    colors = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    for i, m in enumerate(metrics):
        bars = ax.bar(x + (i - 1.5) * w, table[m], w * 0.92, label=m.replace("_", "-"), color=colors[i])
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.2f}",
                    ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison on the held-out test set (tuned decision threshold)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, name)


def plot_roc(y_test, test_probas: dict, aucs: dict, name="roc_curves.png"):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for color, (model, p) in zip(MODEL_COLORS, test_probas.items()):
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{model} (AUC = {aucs[model]:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1, label="Chance")
    ax.set_title("ROC curves (test set)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, name)


def plot_confusions(table: pd.DataFrame, name="confusion_matrices.png"):
    n = len(table)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.4))
    for ax, (_, r) in zip(np.atleast_1d(axes), table.iterrows()):
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "#191919", fontsize=11)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Retained", "Churned"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Retained", "Churned"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{r.Model}\n(threshold {r.Threshold:.2f})", fontsize=9)
    fig.suptitle("Confusion matrices (test set)", fontweight="bold", y=1.04)
    _save(fig, name)


def plot_calibration(y_true, raw, cal, model_name, name="calibration_curve.png"):
    from sklearn.calibration import calibration_curve
    fig, ax = plt.subplots(figsize=(5.8, 5))
    ax.plot([0, 1], [0, 1], "--", color="#999999", label="Perfectly calibrated")
    for p, label, color in ((raw, "Raw model score", "#f47230"), (cal, "After Platt calibration", "#257de0")):
        frac, mean = calibration_curve(y_true, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", color=color, label=label)
    ax.set_title(f"Reliability diagram - {model_name} (test set)")
    ax.set_xlabel("Mean predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, name)


def plot_risk_bands(band_table: pd.DataFrame, name="risk_band_churn_rates.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    cols = [config.RISK_COLORS[b] for b in band_table.index]
    bars = ax.bar(band_table.index, band_table["observed_churn_rate"] * 100, color=cols, width=0.55)
    for b, (_, r) in zip(bars, band_table.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1,
                f"{r.observed_churn_rate:.1%}\n(n={int(r.customers)})", ha="center", fontsize=9)
    ax.set_title("Observed churn rate per risk band (test set)")
    ax.set_xlabel("Risk band")
    ax.set_ylabel("Observed churn rate (%)")
    ax.set_ylim(0, max(band_table["observed_churn_rate"] * 100) * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, name)
