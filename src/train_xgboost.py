"""Model 2: XGBoost (gradient boosted decision trees) dengan tuning hyperparameter.

Jalankan dari root repo:
    python src/train_xgboost.py
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler
from xgboost import XGBClassifier

from config import REPORT_DIR, SEED, XGB_PATH
from data import get_splits, oof_threshold
from utils import update_meta

PARAM_SPACE = {
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.03, 0.05, 0.1],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 3, 5],
    "gamma": [0, 0.5, 1],
}
N_TRIALS = 12


def make_model(params: dict, spw: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=1500,
        early_stopping_rounds=50,
        eval_metric="aucpr",
        scale_pos_weight=spw,
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
        **params,
    )


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = get_splits(scale=True)

    # sqrt(neg/pos): kompromi antara tanpa bobot dan bobot penuh (neg/pos ~ 600).
    spw = float(np.sqrt((y_train == 0).sum() / (y_train == 1).sum()))
    print(f"scale_pos_weight = {spw:.2f}")

    # Random search sederhana; tiap kandidat dinilai dengan PR-AUC di data validasi.
    trials = []
    best = None
    for i, params in enumerate(ParameterSampler(PARAM_SPACE, n_iter=N_TRIALS, random_state=SEED)):
        model = make_model(params, spw)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        score = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        trials.append({**params, "best_iteration": int(model.best_iteration), "val_pr_auc": round(score, 4)})
        print(f"[{i + 1:02d}/{N_TRIALS}] PR-AUC={score:.4f} {params}")
        if best is None or score > best[0]:
            best = (score, params)

    best_score, best_params = best
    print(f"Parameter terbaik (val PR-AUC={best_score:.4f}): {best_params}")

    start = time.time()
    model = make_model(best_params, spw)
    model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)], verbose=False)
    train_time = time.time() - start

    # Threshold dari 5-fold CV pada train+val dengan jumlah pohon hasil early stopping.
    n_trees = int(model.best_iteration) + 1

    def fit_predict(X_tr, y_tr, X_te):
        m = XGBClassifier(n_estimators=n_trees, scale_pos_weight=spw, tree_method="hist",
                          n_jobs=-1, random_state=SEED, **best_params)
        m.fit(X_tr, y_tr)
        return m.predict_proba(X_te)[:, 1]

    print("Mencari threshold dengan 5-fold CV...")
    threshold = oof_threshold(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]), fit_predict)
    print(f"Threshold F1 terbaik (out-of-fold): {threshold:.4f}")

    model.save_model(XGB_PATH)
    evals = model.evals_result()
    (REPORT_DIR / "xgboost_history.json").write_text(
        json.dumps({"train_aucpr": evals["validation_0"]["aucpr"], "val_aucpr": evals["validation_1"]["aucpr"]})
    )
    (REPORT_DIR / "xgboost_tuning.json").write_text(json.dumps(trials, indent=2))
    update_meta(
        "xgboost",
        {
            "threshold": threshold,
            "scale_pos_weight": spw,
            "best_params": best_params,
            "best_iteration": int(model.best_iteration),
            "train_time_sec": round(train_time, 1),
        },
    )
    print(f"Model disimpan ke {XGB_PATH}")


if __name__ == "__main__":
    main()
