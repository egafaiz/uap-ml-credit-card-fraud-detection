"""Evaluasi dan perbandingan kedua model pada data test.

Menghasilkan:
- reports/metrics.json               : metrik lengkap kedua model
- reports/figures/*.png              : confusion matrix, kurva ROC & PR, riwayat training, SHAP
- data/sample_transactions.csv       : contoh transaksi untuk demo aplikasi web

Jalankan dari root repo (setelah kedua model dilatih):
    python src/evaluate.py
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from config import FEATURES, FFNN_PATH, FIG_DIR, METRICS_PATH, REPORT_DIR, SAMPLE_DATA, SCALER_PATH, SEED, XGB_PATH
from data import get_splits
from utils import load_meta

sns.set_theme(style="whitegrid")
COLORS = {"FFNN": "#4C72B0", "XGBoost": "#DD8452"}


def compute_metrics(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = get_splits(scale=True)
    meta = load_meta()

    ffnn = tf.keras.models.load_model(FFNN_PATH)
    xgb = XGBClassifier()
    xgb.load_model(XGB_PATH)

    probas = {
        "FFNN": ffnn.predict(X_test, batch_size=8192, verbose=0).ravel(),
        "XGBoost": xgb.predict_proba(X_test)[:, 1],
    }
    thresholds = {"FFNN": meta["ffnn"]["threshold"], "XGBoost": meta["xgboost"]["threshold"]}

    results = {}
    for name, proba in probas.items():
        results[name] = {
            "tuned_threshold": compute_metrics(y_test, proba, thresholds[name]),
            "default_threshold_0.5": compute_metrics(y_test, proba, 0.5),
        }
    results["test_size"] = int(len(y_test))
    results["test_fraud"] = int(y_test.sum())
    METRICS_PATH.write_text(json.dumps(results, indent=2, default=float))

    table = pd.DataFrame({m: results[m]["tuned_threshold"] for m in COLORS}).T
    print(table[["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fp", "fn"]].round(4))

    # --- Confusion matrix ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, COLORS):
        r = results[name]["tuned_threshold"]
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        sns.heatmap(cm, annot=True, fmt=",", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
        ax.set(title=f"{name} (threshold={r['threshold']:.2f})", xlabel="Prediksi", ylabel="Aktual")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # --- Kurva ROC dan Precision-Recall ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        prec, rec, _ = precision_recall_curve(y_test, proba)
        r = results[name]["tuned_threshold"]
        axes[0].plot(fpr, tpr, color=COLORS[name], label=f"{name} (AUC={r['roc_auc']:.4f})")
        axes[1].plot(rec, prec, color=COLORS[name], label=f"{name} (AP={r['pr_auc']:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(title="Kurva ROC", xlabel="False Positive Rate", ylabel="True Positive Rate")
    baseline = y_test.mean()
    axes[1].axhline(baseline, color="k", ls="--", lw=1, label=f"Baseline ({baseline:.4f})")
    axes[1].set(title="Kurva Precision-Recall", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(loc="lower right" if ax is axes[0] else "lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # --- Perbandingan metrik ---
    keys = ["precision", "recall", "f1", "pr_auc", "roc_auc"]
    labels = ["Precision", "Recall", "F1-score", "PR-AUC", "ROC-AUC"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, name in enumerate(COLORS):
        vals = [results[name]["tuned_threshold"][k] for k in keys]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label=name, color=COLORS[name])
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.set_title("Perbandingan Metrik pada Data Test")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "metrics_comparison.png", dpi=150)
    plt.close(fig)

    # --- Riwayat training ---
    h_ffnn = json.loads((REPORT_DIR / "ffnn_history.json").read_text())
    h_xgb = json.loads((REPORT_DIR / "xgboost_history.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(h_ffnn["loss"], label="train")
    axes[0].plot(h_ffnn["val_loss"], label="validation")
    axes[0].set(title="FFNN: Loss", xlabel="Epoch", ylabel="Binary cross-entropy")
    axes[1].plot(h_ffnn["pr_auc"], label="train")
    axes[1].plot(h_ffnn["val_pr_auc"], label="validation")
    axes[1].set(title="FFNN: PR-AUC", xlabel="Epoch", ylabel="PR-AUC")
    axes[2].plot(h_xgb["train_aucpr"], label="train")
    axes[2].plot(h_xgb["val_aucpr"], label="validation")
    axes[2].set(title="XGBoost: PR-AUC", xlabel="Jumlah pohon", ylabel="PR-AUC")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_history.png", dpi=150)
    plt.close(fig)

    # --- SHAP (XAI) untuk XGBoost ---
    explainer = shap.TreeExplainer(xgb)
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([
        np.where(y_test == 1)[0],
        rng.choice(np.where(y_test == 0)[0], 2000, replace=False),
    ])
    X_shap = X_test.iloc[idx]
    sv = explainer(X_shap)
    plt.figure()
    shap.summary_plot(sv, X_shap, show=False, max_display=15)
    plt.title("SHAP Summary: XGBoost")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    plt.figure()
    shap.plots.bar(sv, max_display=15, show=False)
    plt.title("Rata-rata |SHAP value| per fitur")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Contoh transaksi (nilai asli, belum di-scale) untuk demo web ---
    scaler = joblib.load(SCALER_PATH)
    raw_test = pd.DataFrame(scaler.inverse_transform(X_test), columns=FEATURES, index=X_test.index)
    raw_test["Class"] = y_test.values
    fraud = raw_test[raw_test["Class"] == 1].sample(50, random_state=SEED)
    normal = raw_test[raw_test["Class"] == 0].sample(150, random_state=SEED)
    sample = pd.concat([fraud, normal]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample["Time"] = sample["Time"].round().astype(int)
    sample["Amount"] = sample["Amount"].round(2)
    sample.insert(0, "transaction_id", [f"TRX-{i:04d}" for i in range(1, len(sample) + 1)])
    sample.to_csv(SAMPLE_DATA, index=False)
    print(f"Selesai. Metrik: {METRICS_PATH}, grafik: {FIG_DIR}, sampel: {SAMPLE_DATA}")


if __name__ == "__main__":
    main()
