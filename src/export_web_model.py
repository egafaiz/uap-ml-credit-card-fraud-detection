"""Ekspor model untuk server web yang ringan.

Model FFNN dilatih dengan TensorFlow, tetapi memuat model dengan TensorFlow butuh sekitar 590 MB RAM.
Hosting gratis (misalnya Render) hanya memberi 512 MB RAM. Karena itu bobot FFNN diekspor ke file
NumPy (.npz), dan server web menjalankan forward pass dengan NumPy. Hasilnya identik dengan Keras
(script ini memeriksa selisihnya). Scaler juga diekspor ke JSON agar server tidak butuh scikit-learn.

Jalankan dari root repo (setelah train_ffnn.py):
    python src/export_web_model.py
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import tensorflow as tf

from config import FEATURES, FFNN_PATH, MODEL_DIR, SCALER_PATH
from data import get_splits

FFNN_NPZ = MODEL_DIR / "ffnn_weights.npz"
SCALER_JSON = MODEL_DIR / "scaler.json"


def main():
    model = tf.keras.models.load_model(FFNN_PATH)
    arrays, layers = {}, []
    for i, layer in enumerate(model.layers):
        kind = type(layer).__name__
        if kind == "Dense":
            w, b = layer.get_weights()
            arrays[f"l{i}_w"], arrays[f"l{i}_b"] = w, b
            layers.append({"type": "dense", "id": i, "activation": layer.get_config()["activation"]})
        elif kind == "BatchNormalization":
            gamma, beta, mean, var = layer.get_weights()
            # Saat inference, BatchNorm = transformasi affine: y = x * scale + shift
            scale = gamma / np.sqrt(var + layer.epsilon)
            arrays[f"l{i}_scale"], arrays[f"l{i}_shift"] = scale, beta - mean * scale
            layers.append({"type": "batchnorm", "id": i})
        # Dropout tidak aktif saat inference, jadi dilewati.
    arrays["layers"] = np.array(json.dumps(layers))
    np.savez_compressed(FFNN_NPZ, **arrays)

    scaler = joblib.load(SCALER_PATH)
    SCALER_JSON.write_text(json.dumps(
        {"features": FEATURES, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}, indent=1
    ))

    # Verifikasi: bandingkan prediksi Keras dan NumPy pada seluruh data test.
    import sys
    sys.path.insert(0, str(MODEL_DIR.parent / "web"))
    from inference import NumpyFFNN

    _, _, X_test, _, _, _ = get_splits(scale=True)
    keras_p = model.predict(X_test, batch_size=8192, verbose=0).ravel()
    numpy_p = NumpyFFNN(FFNN_NPZ).predict(X_test.to_numpy())
    diff = float(np.abs(keras_p - numpy_p).max())
    print(f"Selisih maksimum Keras vs NumPy pada {len(X_test):,} transaksi: {diff:.2e}")
    assert diff < 1e-4, "Hasil ekspor tidak sama dengan model Keras"
    print(f"Tersimpan: {FFNN_NPZ.name}, {SCALER_JSON.name}")


if __name__ == "__main__":
    main()
