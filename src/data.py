"""Memuat dataset, membagi train/validation/test, dan melakukan scaling fitur."""
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import FEATURES, RAW_DATA, SCALER_PATH, SEED, TARGET, TEST_SIZE, VAL_SIZE


def load_raw() -> pd.DataFrame:
    """Baca creditcard.csv.gz (pandas otomatis mendekompresi file .gz)."""
    return pd.read_csv(RAW_DATA)


def split(df: pd.DataFrame):
    """Split stratified 70/15/15 agar proporsi fraud sama di tiap subset."""
    X, y = df[FEATURES], df[TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    val_ratio = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_ratio, stratify=y_tmp, random_state=SEED
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_splits(scale: bool = True):
    """Kembalikan data yang sudah di-split. Scaler di-fit hanya pada data train."""
    df = load_raw()
    df = df.drop_duplicates()
    X_train, X_val, X_test, y_train, y_val, y_test = split(df)
    if scale:
        scaler = StandardScaler().fit(X_train)
        joblib.dump(scaler, SCALER_PATH)
        X_train, X_val, X_test = (
            pd.DataFrame(scaler.transform(x), columns=FEATURES, index=x.index)
            for x in (X_train, X_val, X_test)
        )
    return X_train, X_val, X_test, y_train, y_val, y_test


def oof_threshold(X, y, fit_predict, n_splits: int = 5) -> float:
    """Threshold F1 terbaik dari prediksi out-of-fold (5-fold CV) pada data train+validasi.

    Data validasi saja hanya berisi ~70 transaksi fraud, sehingga threshold yang dipilih di
    sana mudah overfit. Prediksi out-of-fold memakai ~400 transaksi fraud dan lebih stabil.
    `fit_predict(X_tr, y_tr, X_te)` melatih model baru lalu mengembalikan probabilitas X_te.
    """
    from sklearn.model_selection import StratifiedKFold

    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(skf.split(X, y), 1):
        oof[te] = fit_predict(X.iloc[tr], y.iloc[tr], X.iloc[te])
        print(f"  fold {k}/{n_splits} selesai")
    return best_f1_threshold(y, oof)


def best_f1_threshold(y_true, proba) -> float:
    """Cari threshold dengan F1-score tertinggi pada data validasi."""
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])
