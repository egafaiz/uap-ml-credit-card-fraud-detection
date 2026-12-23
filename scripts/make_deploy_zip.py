"""Buat fraudguard-web.zip: hanya file yang dibutuhkan aplikasi web (untuk PythonAnywhere atau cPanel).

Dataset lengkap (65 MB), model Keras, dan kode training tidak ikut, supaya hemat storage.
Jalankan dari root repo:
    python scripts/make_deploy_zip.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = [
    "passenger_wsgi.py",
    "requirements-hosting.txt",
    "index.py",
    "web",
    "models/ffnn_weights.npz",
    "models/xgboost_model.json",
    "models/scaler.json",
    "models/model_meta.json",
    "reports/metrics.json",
    "reports/eda_stats.json",
    "reports/figures",
    "data/sample_transactions.csv",
]

out = ROOT / "fraudguard-web.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for item in INCLUDE:
        path = ROOT / item
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for f in files:
            if "__pycache__" not in f.parts:
                z.write(f, f.relative_to(ROOT))
print(f"{out.name}: {out.stat().st_size / 1e6:.1f} MB, {len(z.namelist())} file")
