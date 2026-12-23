"""Inference ringan untuk server web: hanya butuh NumPy dan XGBoost.

- FFNN: forward pass NumPy dari bobot hasil `src/export_web_model.py`.
- XGBoost: model asli (`xgboost_model.json`).
- SHAP: `pred_contribs=True` dari XGBoost menghitung nilai SHAP eksak (algoritma TreeSHAP,
  sama dengan `shap.TreeExplainer`) tanpa perlu library `shap`.
"""
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


class NumpyFFNN:
    def __init__(self, path):
        z = np.load(path)
        self.layers = json.loads(str(z["layers"]))
        self.w = {k: z[k] for k in z.files if k != "layers"}

    def predict(self, X: np.ndarray) -> np.ndarray:
        h = np.asarray(X, dtype=np.float32)
        for layer in self.layers:
            i = layer["id"]
            if layer["type"] == "batchnorm":
                h = h * self.w[f"l{i}_scale"] + self.w[f"l{i}_shift"]
                continue
            h = h @ self.w[f"l{i}_w"] + self.w[f"l{i}_b"]
            if layer["activation"] == "relu":
                h = np.maximum(h, 0)
            elif layer["activation"] == "sigmoid":
                h = 1 / (1 + np.exp(-h))
        return h.ravel()


class FraudModels:
    def __init__(self, model_dir: Path = MODEL_DIR):
        sc = json.loads((model_dir / "scaler.json").read_text())
        self.features = sc["features"]
        self.mean = np.array(sc["mean"])
        self.scale = np.array(sc["scale"])
        meta = json.loads((model_dir / "model_meta.json").read_text())
        self.thresholds = {"ffnn": meta["ffnn"]["threshold"], "xgboost": meta["xgboost"]["threshold"]}
        self.ffnn = NumpyFFNN(model_dir / "ffnn_weights.npz")
        self.booster = xgb.Booster()
        self.booster.load_model(model_dir / "xgboost_model.json")
        self.booster.set_param({"nthread": 1})
        # Model disimpan dengan early stopping: pakai pohon sampai best_iteration saja,
        # sama seperti XGBClassifier.predict_proba.
        self.iters = (0, int(self.booster.attr("best_iteration")) + 1)

    def _scale(self, X):
        return (np.asarray(X, dtype=float) - self.mean) / self.scale

    def predict(self, X_raw: np.ndarray) -> dict:
        Xs = self._scale(X_raw)
        p_ffnn = self.ffnn.predict(Xs)
        p_xgb = self.booster.predict(xgb.DMatrix(Xs, feature_names=self.features), iteration_range=self.iters)
        return {"ffnn": p_ffnn.astype(float), "xgboost": p_xgb.astype(float)}

    def shap(self, x_raw: np.ndarray) -> dict:
        """Nilai SHAP (log-odds) satu transaksi untuk model XGBoost."""
        Xs = self._scale(np.atleast_2d(x_raw))
        contrib = self.booster.predict(
            xgb.DMatrix(Xs, feature_names=self.features), pred_contribs=True, iteration_range=self.iters
        )[0]
        return {"values": contrib[:-1].tolist(), "base": float(contrib[-1])}
