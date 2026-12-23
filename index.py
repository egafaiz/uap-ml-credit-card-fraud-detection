"""Entry point untuk Vercel (Vercel mencari variabel `app` di index.py pada root repo).

Aplikasi aslinya ada di web/app.py. File ini hanya meneruskannya.
"""
import os
import sys

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "web"))

from app import app  # noqa: E402,F401
