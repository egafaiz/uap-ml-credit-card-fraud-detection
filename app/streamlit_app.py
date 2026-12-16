"""FraudGuard: aplikasi web deteksi transaksi kartu kredit fraud.

Jalankan dari root repo:
    streamlit run app/streamlit_app.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import tensorflow as tf
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import (  # noqa: E402
    FEATURES, FFNN_PATH, FIG_DIR, META_PATH, METRICS_PATH, REPORT_DIR, SAMPLE_DATA, SCALER_PATH, XGB_PATH,
)

st.set_page_config(page_title="FraudGuard", page_icon="💳", layout="wide")

st.markdown(
    """
    <style>
    .verdict {padding: 1.1rem 1.4rem; border-radius: 12px; font-size: 1.15rem; font-weight: 600;}
    .fraud {background: #fde8e8; color: #9b1c1c; border-left: 6px solid #e02424;}
    .safe {background: #e7f6ec; color: #03543f; border-left: 6px solid #0e9f6e;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_artifacts():
    ffnn = tf.keras.models.load_model(FFNN_PATH)
    xgb = XGBClassifier()
    xgb.load_model(XGB_PATH)
    scaler = joblib.load(SCALER_PATH)
    meta = json.loads(META_PATH.read_text())
    explainer = shap.TreeExplainer(xgb)
    return ffnn, xgb, scaler, meta, explainer


@st.cache_data
def load_samples():
    return pd.read_csv(SAMPLE_DATA)


@st.cache_data
def load_json(path):
    return json.loads(Path(path).read_text())


ffnn, xgb, scaler, meta, explainer = load_artifacts()
THRESHOLDS = {"FFNN": meta["ffnn"]["threshold"], "XGBoost": meta["xgboost"]["threshold"]}


def predict(df_raw: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(scaler.transform(df_raw[FEATURES]), columns=FEATURES, index=df_raw.index)
    out = pd.DataFrame(index=df_raw.index)
    out["proba_ffnn"] = ffnn.predict(X, batch_size=4096, verbose=0).ravel()
    out["proba_xgboost"] = xgb.predict_proba(X)[:, 1]
    out["pred_ffnn"] = (out["proba_ffnn"] >= THRESHOLDS["FFNN"]).astype(int)
    out["pred_xgboost"] = (out["proba_xgboost"] >= THRESHOLDS["XGBoost"]).astype(int)
    return out


def gauge(prob: float, threshold: float, title: str):
    fig, ax = plt.subplots(figsize=(4.5, 0.9))
    ax.barh([0], [1], color="#eceff1", height=0.5)
    ax.barh([0], [prob], color="#e02424" if prob >= threshold else "#0e9f6e", height=0.5)
    ax.axvline(threshold, color="#111", ls="--", lw=1.2)
    ax.text(threshold, 0.42, f"threshold {threshold:.2f}", ha="center", fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_title(f"{title}: {prob:.2%}", fontsize=10, loc="left")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def shap_waterfall(row_raw: pd.DataFrame):
    X = pd.DataFrame(scaler.transform(row_raw[FEATURES]), columns=FEATURES)
    sv = explainer(X)
    # tampilkan nilai fitur asli (bukan hasil scaling) agar mudah dibaca
    sv.data = row_raw[FEATURES].to_numpy()
    fig = plt.figure()
    shap.plots.waterfall(sv[0], max_display=12, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 5.5)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("💳 FraudGuard")
    st.caption("Deteksi transaksi kartu kredit fraud dengan FFNN dan XGBoost, dilengkapi SHAP.")
    page = st.radio(
        "Menu",
        ["🔍 Cek Transaksi", "📂 Prediksi Batch (CSV)", "📊 Performa Model", "ℹ️ Tentang Dataset"],
    )
    st.divider()
    st.markdown(
        f"**Threshold keputusan**  \nFFNN: `{THRESHOLDS['FFNN']:.3f}`  \nXGBoost: `{THRESHOLDS['XGBoost']:.3f}`"
    )
    st.caption("Threshold dipilih dari F1-score tertinggi pada data validasi.")

# ---------------------------------------------------------------- page 1
if page == "🔍 Cek Transaksi":
    st.header("🔍 Cek Satu Transaksi")
    samples = load_samples()
    mode = st.segmented_control(
        "Sumber data", ["Pilih contoh dari data test", "Input manual"], default="Pilih contoh dari data test"
    )

    if mode == "Input manual":
        st.info("Fitur V1 sampai V28 adalah hasil PCA dari bank, jadi nilainya tidak punya arti langsung. "
                "Mulai dari contoh transaksi lalu ubah nilainya untuk melihat efeknya.")
        base_id = st.selectbox("Isi awal dari transaksi", samples["transaction_id"])
        base = samples.loc[samples["transaction_id"] == base_id, FEATURES].iloc[0]
        c1, c2 = st.columns(2)
        values = {
            "Time": c1.number_input("Time (detik sejak transaksi pertama)", 0, 172_800, int(base["Time"])),
            "Amount": c2.number_input("Amount (EUR)", 0.0, 30_000.0, float(base["Amount"]), step=1.0),
        }
        with st.expander("Fitur PCA V1 sampai V28", expanded=False):
            cols = st.columns(4)
            for i in range(1, 29):
                values[f"V{i}"] = cols[(i - 1) % 4].number_input(
                    f"V{i}", -60.0, 60.0, float(base[f"V{i}"]), step=0.1, format="%.4f"
                )
        row = pd.DataFrame([values])[FEATURES]
        actual = None
    else:
        c1, c2 = st.columns([3, 1])
        label_map = {r.transaction_id: f"{r.transaction_id}  |  €{r.Amount:,.2f}  |  "
                     f"{'FRAUD' if r.Class == 1 else 'normal'}" for r in samples.itertuples()}
        trx = c1.selectbox("Pilih transaksi", samples["transaction_id"], format_func=label_map.get)
        if c2.button("🎲 Acak fraud", width="stretch"):
            st.session_state["rand"] = samples[samples["Class"] == 1].sample(1)["transaction_id"].iloc[0]
        trx = st.session_state.pop("rand", trx)
        rec = samples.loc[samples["transaction_id"] == trx].iloc[0]
        row = pd.DataFrame([rec[FEATURES]])
        actual = int(rec["Class"])
        st.caption(f"Transaksi **{trx}**, label asli: **{'FRAUD' if actual else 'Normal'}**")

    res = predict(row).iloc[0]
    is_fraud = bool(res["pred_xgboost"] or res["pred_ffnn"])
    votes = int(res["pred_xgboost"]) + int(res["pred_ffnn"])
    if is_fraud:
        st.markdown(f'<div class="verdict fraud">🚨 Terindikasi FRAUD ({votes}/2 model setuju)</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="verdict safe">✅ Transaksi terlihat normal (0/2 model menandai fraud)</div>',
                    unsafe_allow_html=True)

    st.write("")
    g1, g2 = st.columns(2)
    g1.pyplot(gauge(res["proba_ffnn"], THRESHOLDS["FFNN"], "FFNN"))
    g2.pyplot(gauge(res["proba_xgboost"], THRESHOLDS["XGBoost"], "XGBoost"))

    st.subheader("Kenapa model memutuskan begitu? (SHAP, model XGBoost)")
    st.caption("Batang merah mendorong prediksi ke arah fraud, batang biru ke arah normal. "
               "Angka di kiri adalah nilai fitur transaksi ini.")
    st.pyplot(shap_waterfall(row))

# ---------------------------------------------------------------- page 2
elif page == "📂 Prediksi Batch (CSV)":
    st.header("📂 Prediksi Banyak Transaksi Sekaligus")
    st.markdown(f"File CSV wajib punya kolom: `{', '.join(FEATURES)}`. Kolom lain akan ikut ditampilkan.")
    samples = load_samples()
    st.download_button("⬇️ Unduh contoh CSV (200 transaksi)", samples.to_csv(index=False),
                       "sample_transactions.csv", "text/csv")
    up = st.file_uploader("Unggah CSV", type="csv")
    df = pd.read_csv(up) if up else None
    if df is None and st.toggle("Pakai contoh CSV bawaan"):
        df = samples.copy()

    if df is not None:
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error(f"Kolom berikut tidak ada: {missing}")
            st.stop()
        out = pd.concat([df, predict(df)], axis=1)
        out["flag"] = np.where(out["pred_xgboost"] | out["pred_ffnn"], "🚨 FRAUD", "✅ normal")
        n_flag = int((out["flag"] == "🚨 FRAUD").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Total transaksi", f"{len(out):,}")
        m2.metric("Ditandai fraud", f"{n_flag:,}")
        m3.metric("Total nominal ditandai", f"€{out.loc[out['flag'] == '🚨 FRAUD', 'Amount'].sum():,.2f}")

        if "Class" in out.columns:
            from sklearn.metrics import f1_score, precision_score, recall_score
            st.subheader("Dibandingkan dengan label asli")
            rows = []
            for name, col in [("FFNN", "pred_ffnn"), ("XGBoost", "pred_xgboost")]:
                rows.append({"Model": name,
                             "Precision": precision_score(out["Class"], out[col], zero_division=0),
                             "Recall": recall_score(out["Class"], out[col], zero_division=0),
                             "F1": f1_score(out["Class"], out[col], zero_division=0)})
            st.dataframe(pd.DataFrame(rows).set_index("Model").style.format("{:.3f}"))

        cols = [c for c in ["transaction_id", "Time", "Amount", "Class"] if c in out.columns]
        show = out[cols + ["proba_ffnn", "proba_xgboost", "flag"]].sort_values("proba_xgboost", ascending=False)
        st.dataframe(
            show,
            width="stretch",
            height=420,
            column_config={
                "proba_ffnn": st.column_config.ProgressColumn("Prob. FFNN", min_value=0, max_value=1, format="%.3f"),
                "proba_xgboost": st.column_config.ProgressColumn("Prob. XGBoost", min_value=0, max_value=1,
                                                                 format="%.3f"),
            },
        )
        st.download_button("⬇️ Unduh hasil prediksi", out.to_csv(index=False), "hasil_prediksi.csv", "text/csv")

# ---------------------------------------------------------------- page 3
elif page == "📊 Performa Model":
    st.header("📊 Performa Model pada Data Test")
    metrics = load_json(METRICS_PATH)
    st.caption(f"Data test: {metrics['test_size']:,} transaksi, {metrics['test_fraud']} di antaranya fraud.")
    tbl = pd.DataFrame({m: metrics[m]["tuned_threshold"] for m in ["FFNN", "XGBoost"]}).T
    tbl = tbl[["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn"]]
    st.dataframe(tbl.style.format(precision=4).highlight_max(
        subset=["precision", "recall", "f1", "roc_auc", "pr_auc"], color="#d1fae5"), width="stretch")

    t1, t2, t3, t4 = st.tabs(["Perbandingan metrik", "Confusion matrix", "Kurva ROC & PR", "Riwayat training"])
    t1.image(str(FIG_DIR / "metrics_comparison.png"))
    t2.image(str(FIG_DIR / "confusion_matrix.png"))
    t3.image(str(FIG_DIR / "roc_pr_curves.png"))
    t4.image(str(FIG_DIR / "training_history.png"))

    st.subheader("Fitur paling berpengaruh (SHAP)")
    s1, s2 = st.columns(2)
    s1.image(str(FIG_DIR / "shap_summary.png"))
    s2.image(str(FIG_DIR / "shap_importance.png"))

# ---------------------------------------------------------------- page 4
else:
    st.header("ℹ️ Tentang Dataset")
    stats = load_json(REPORT_DIR / "eda_stats.json")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total transaksi", f"{stats['rows']:,}")
    c2.metric("Kolom", stats["columns"])
    c3.metric("Fraud", f"{stats['fraud']:,}")
    c4.metric("Persentase fraud", f"{stats['fraud_pct']}%")
    st.markdown(
        """
Dataset **Credit Card Fraud Detection** berisi transaksi kartu kredit pemegang kartu di Eropa
selama dua hari pada September 2013. Dataset ini dirilis oleh Worldline dan
Machine Learning Group, Université Libre de Bruxelles (ULB).

| Kolom | Keterangan |
|---|---|
| `Time` | Detik sejak transaksi pertama di dataset |
| `V1` s.d. `V28` | Komponen hasil PCA. Bank menyembunyikan fitur aslinya demi kerahasiaan |
| `Amount` | Nominal transaksi (EUR) |
| `Class` | Label: 1 = fraud, 0 = normal |

Sumber: [Kaggle, mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
        """
    )
    st.image(str(FIG_DIR / "class_distribution.png"), width=480)
    st.image(str(FIG_DIR / "amount_time_distribution.png"))
    st.image(str(FIG_DIR / "feature_correlation.png"), width=520)
