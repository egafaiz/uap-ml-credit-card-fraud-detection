"""Entry point untuk cPanel "Setup Python App" (Phusion Passenger).

Di cPanel isi:
    Application startup file : passenger_wsgi.py
    Application Entry point  : application
"""
import os
import sys

# Shared hosting membatasi jumlah proses/thread per akun. Batasi thread library numerik ke 1
# supaya aplikasi tidak gagal start karena melewati batas tersebut.
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "web"))

from app import app as application  # noqa: E402
