"""Model 1: Feedforward Neural Network (Multilayer Perceptron) dengan TensorFlow/Keras.

Jalankan dari root repo:
    python src/train_ffnn.py
"""
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import average_precision_score

from config import FFNN_PATH, REPORT_DIR, SEED
from data import get_splits, oof_threshold
from utils import update_meta

tf.keras.utils.set_random_seed(SEED)

# Bobot kelas fraud, dipilih lewat eksperimen di data validasi:
# bobot 5 -> PR-AUC validasi 0.851, bobot 24.5 (akar rasio kelas) -> 0.840.
# Bobot "balanced" penuh (~600) membuat model terlalu banyak false positive.
CLASS_WEIGHT = {0: 1.0, 1: 5.0}
BATCH_SIZE = 2048


def build_model(n_features: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(n_features,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ],
        name="ffnn_fraud",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = get_splits(scale=True)
    print(f"Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape}")

    class_weight = CLASS_WEIGHT

    model = build_model(X_train.shape[1])
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_pr_auc", mode="max", patience=10, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_pr_auc", mode="max", factor=0.5, patience=4, min_lr=1e-5
        ),
    ]

    start = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=60,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    train_time = time.time() - start

    val_proba = model.predict(X_val, batch_size=8192, verbose=0).ravel()
    best_epoch = int(np.argmax(history.history["val_pr_auc"])) + 1
    print(f"Val PR-AUC: {average_precision_score(y_val, val_proba):.4f} (epoch terbaik: {best_epoch})")

    # Threshold dari 5-fold CV pada train+val, tiap fold dilatih sebanyak epoch terbaik.
    def fit_predict(X_tr, y_tr, X_te):
        tf.keras.utils.set_random_seed(SEED)
        m = build_model(X_tr.shape[1])
        m.fit(X_tr, y_tr, epochs=best_epoch, batch_size=BATCH_SIZE, class_weight=class_weight, verbose=0)
        return m.predict(X_te, batch_size=8192, verbose=0).ravel()

    print("Mencari threshold dengan 5-fold CV...")
    threshold = oof_threshold(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]), fit_predict)
    print(f"Threshold F1 terbaik (out-of-fold): {threshold:.4f}")

    model.save(FFNN_PATH)
    (REPORT_DIR / "ffnn_history.json").write_text(
        json.dumps({k: [float(v) for v in vals] for k, vals in history.history.items()}, indent=2)
    )
    update_meta(
        "ffnn",
        {
            "threshold": threshold,
            "class_weight": class_weight,
            "epochs_trained": len(history.history["loss"]),
            "best_epoch": best_epoch,
            "train_time_sec": round(train_time, 1),
            "params": int(model.count_params()),
        },
    )
    print(f"Model disimpan ke {FFNN_PATH}")


if __name__ == "__main__":
    main()
