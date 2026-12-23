"""FraudGuard: backend Flask untuk aplikasi web deteksi fraud kartu kredit.

Jalankan dari root repo:
    python web/app.py                      # mode development, http://localhost:5000
    gunicorn --chdir web app:app           # mode production
"""
import csv
import io
import json
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from inference import ROOT, FraudModels

DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
SAMPLE_CSV = DATA_DIR / "sample_transactions.csv"
MAX_BATCH_ROWS = 20_000
MAX_CHUNK_ROWS = 5_000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024  # 15 MB
app.json.ensure_ascii = False

models = FraudModels()
FEATURES = models.features


def read_rows(text: str):
    """Baca CSV menjadi list of dict; dipakai untuk sampel dan upload batch."""
    return list(csv.DictReader(io.StringIO(text)))


SAMPLES = read_rows(SAMPLE_CSV.read_text())
SAMPLE_INDEX = {r["transaction_id"]: r for r in SAMPLES}
METRICS = json.loads((REPORT_DIR / "metrics.json").read_text())
EDA = json.loads((REPORT_DIR / "eda_stats.json").read_text())
META = json.loads((ROOT / "models" / "model_meta.json").read_text())


def verdict(p_ffnn: float, p_xgb: float) -> dict:
    f = p_ffnn >= models.thresholds["ffnn"]
    x = p_xgb >= models.thresholds["xgboost"]
    votes = int(f) + int(x)
    if votes == 2:
        level, label = "high", "Risiko tinggi"
    elif votes == 1:
        level, label = "medium", "Perlu dicek"
    else:
        level, label = "low", "Aman"
    return {"fraud": votes > 0, "votes": votes, "level": level, "label": label,
            "flag_ffnn": bool(f), "flag_xgboost": bool(x)}


def binary_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


# ------------------------------------------------------------------ pages
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/figures/<path:name>")
def figure(name):
    return send_from_directory(FIG_DIR, name)


@app.get("/download/sample_transactions.csv")
def download_sample():
    return send_from_directory(DATA_DIR, "sample_transactions.csv", as_attachment=True)


@app.get("/health")
def health():
    return {"status": "ok"}


# ------------------------------------------------------------------ API
@app.get("/api/meta")
def api_meta():
    return jsonify({
        "features": FEATURES,
        "thresholds": models.thresholds,
        "metrics": METRICS,
        "eda": EDA,
        "training": META,
        "samples": [{"id": r["transaction_id"], "amount": float(r["Amount"]), "label": int(r["Class"])}
                    for r in SAMPLES],
    })


@app.get("/api/sample/<trx_id>")
def api_sample(trx_id):
    row = SAMPLE_INDEX.get(trx_id)
    if row is None:
        abort(404)
    return jsonify({"id": trx_id, "label": int(row["Class"]),
                    "features": {f: float(row[f]) for f in FEATURES}})


@app.post("/api/predict")
def api_predict():
    body = request.get_json(silent=True) or {}
    feats = body.get("features", {})
    try:
        x = np.array([[float(feats[f]) for f in FEATURES]])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": f"Butuh 30 fitur numerik: {', '.join(FEATURES)}"}), 400

    p = models.predict(x)
    p_ffnn, p_xgb = float(p["ffnn"][0]), float(p["xgboost"][0])
    sh = models.shap(x[0])
    contributions = sorted(
        ({"feature": f, "value": float(x[0, i]), "shap": sh["values"][i]} for i, f in enumerate(FEATURES)),
        key=lambda d: abs(d["shap"]), reverse=True,
    )
    return jsonify({
        "proba": {"ffnn": p_ffnn, "xgboost": p_xgb},
        "thresholds": models.thresholds,
        "verdict": verdict(p_ffnn, p_xgb),
        "shap": {"base": sh["base"], "contributions": contributions},
    })


@app.post("/api/predict-batch")
def api_predict_batch():
    if "file" in request.files:
        text = request.files["file"].read().decode("utf-8-sig", errors="replace")
        rows = read_rows(text)
    elif request.args.get("sample") == "1":
        rows = SAMPLES
    else:
        return jsonify({"error": "Unggah file CSV dengan field 'file'."}), 400

    if not rows:
        return jsonify({"error": "File CSV kosong."}), 400
    missing = [f for f in FEATURES if f not in rows[0]]
    if missing:
        return jsonify({"error": f"Kolom tidak ditemukan: {', '.join(missing)}"}), 400
    if len(rows) > MAX_BATCH_ROWS:
        return jsonify({"error": f"Maksimal {MAX_BATCH_ROWS:,} baris per file."}), 400
    try:
        X = np.array([[float(r[f]) for f in FEATURES] for r in rows])
    except ValueError:
        return jsonify({"error": "Ada nilai fitur yang bukan angka."}), 400

    p = models.predict(X)
    out = []
    for i, r in enumerate(rows):
        v = verdict(p["ffnn"][i], p["xgboost"][i])
        item = {
            "id": r.get("transaction_id") or f"#{i + 1}",
            "time": float(r["Time"]),
            "amount": float(r["Amount"]),
            "proba_ffnn": float(p["ffnn"][i]),
            "proba_xgboost": float(p["xgboost"][i]),
            "votes": v["votes"],
            "level": v["level"],
        }
        if "Class" in r and r["Class"] != "":
            item["label"] = int(float(r["Class"]))
        out.append(item)

    flagged = [o for o in out if o["votes"] > 0]
    result = {
        "total": len(out),
        "flagged": len(flagged),
        "flagged_amount": round(sum(o["amount"] for o in flagged), 2),
        "high_risk": sum(o["votes"] == 2 for o in out),
        "rows": sorted(out, key=lambda o: o["proba_xgboost"], reverse=True),
    }
    if all("label" in o for o in out):
        y = [o["label"] for o in out]
        result["evaluation"] = {
            "FFNN": binary_metrics(y, [int(o["proba_ffnn"] >= models.thresholds["ffnn"]) for o in out]),
            "XGBoost": binary_metrics(y, [int(o["proba_xgboost"] >= models.thresholds["xgboost"]) for o in out]),
            "Gabungan": binary_metrics(y, [int(o["votes"] > 0) for o in out]),
            "actual_fraud": int(sum(y)),
        }
    return jsonify(result)


@app.post("/api/predict-rows")
def api_predict_rows():
    """Prediksi banyak baris yang dikirim sebagai JSON (dipakai frontend, per potongan).

    Body: {"rows": [[Time, V1, ..., V28, Amount], ...]} dengan urutan kolom sesuai /api/meta.
    Frontend membaca CSV di browser lalu mengirimnya per 2.000 baris, sehingga setiap request
    tetap kecil (sekitar 1 MB). Ini penting untuk hosting serverless seperti Vercel yang
    membatasi body request dan response maksimal 4,5 MB.
    """
    body = request.get_json(silent=True) or {}
    rows = body.get("rows")
    if not isinstance(rows, list) or not rows:
        return jsonify({"error": "Field 'rows' harus berupa list baris fitur."}), 400
    if len(rows) > MAX_CHUNK_ROWS:
        return jsonify({"error": f"Maksimal {MAX_CHUNK_ROWS:,} baris per request."}), 400
    try:
        X = np.array(rows, dtype=float)
    except (TypeError, ValueError):
        return jsonify({"error": "Ada nilai fitur yang bukan angka."}), 400
    if X.ndim != 2 or X.shape[1] != len(FEATURES):
        return jsonify({"error": f"Setiap baris harus berisi {len(FEATURES)} angka."}), 400
    p = models.predict(X)
    return jsonify({
        "ffnn": np.round(p["ffnn"], 6).tolist(),
        "xgboost": np.round(p["xgboost"], 6).tolist(),
    })


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Ukuran file maksimal 15 MB."}), 413


if __name__ == "__main__":
    app.run(debug=True, port=5000)
