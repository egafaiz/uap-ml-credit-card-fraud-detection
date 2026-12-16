"""Exploratory Data Analysis: statistik dasar dan grafik distribusi data.

Jalankan dari root repo:
    python src/eda.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import FIG_DIR, REPORT_DIR, TARGET
from data import load_raw

sns.set_theme(style="whitegrid")


def main():
    df = load_raw()
    n_dup = int(df.duplicated().sum())
    counts = df[TARGET].value_counts().sort_index()
    stats = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": n_dup,
        "normal": int(counts[0]),
        "fraud": int(counts[1]),
        "fraud_pct": round(100 * counts[1] / len(df), 4),
        "amount_median_normal": float(df.loc[df[TARGET] == 0, "Amount"].median()),
        "amount_median_fraud": float(df.loc[df[TARGET] == 1, "Amount"].median()),
    }
    (REPORT_DIR / "eda_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    # 1. Distribusi kelas
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Normal (0)", "Fraud (1)"], counts.values, color=["#4C72B0", "#C44E52"])
    ax.set_yscale("log")
    ax.set_ylabel("Jumlah transaksi (skala log)")
    ax.set_title("Distribusi Kelas")
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Distribusi Amount dan Time per kelas
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for cls, color, label in [(0, "#4C72B0", "Normal"), (1, "#C44E52", "Fraud")]:
        sub = df[df[TARGET] == cls]
        axes[0].hist(sub["Amount"].clip(upper=500), bins=50, alpha=0.6, density=True, color=color, label=label)
        axes[1].hist(sub["Time"] / 3600, bins=48, alpha=0.6, density=True, color=color, label=label)
    axes[0].set(title="Distribusi Amount (dipotong di 500)", xlabel="Amount (EUR)", ylabel="Densitas")
    axes[1].set(title="Distribusi Waktu Transaksi", xlabel="Jam sejak transaksi pertama", ylabel="Densitas")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "amount_time_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Korelasi fitur dengan label
    corr = df.corr()[TARGET].drop(TARGET).sort_values()
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.barh(corr.index, corr.values, color=["#C44E52" if v < 0 else "#4C72B0" for v in corr.values])
    ax.set(title="Korelasi Fitur terhadap Class", xlabel="Koefisien korelasi Pearson")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_correlation.png", dpi=150)
    plt.close(fig)
    print(f"Grafik EDA disimpan di {FIG_DIR}")


if __name__ == "__main__":
    main()
