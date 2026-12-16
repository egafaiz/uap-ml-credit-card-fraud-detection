# 📦 Kartu Dataset: Credit Card Fraud Detection

## Sumber

| | |
|---|---|
| **Halaman resmi** | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| **Pembuat** | Worldline dan Machine Learning Group, Université Libre de Bruxelles (ULB) |
| **Lisensi** | Open Database License (ODbL) v1.0 |
| **Mirror yang dipakai** | `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv` (salinan resmi yang dipakai tutorial TensorFlow, isinya sama dengan versi Kaggle) |
| **MD5 file CSV asli** | `e90efcb83d69faf99fcab8b0255024de` |

## File di Folder Ini

| File | Keterangan |
|---|---|
| `creditcard.csv.gz` | Dataset lengkap, dikompres gzip agar muat di GitHub (batas 100 MB per file). Ukuran asli 144 MB, terkompresi 65 MB. |
| `sample_transactions.csv` | 200 transaksi acak dari **data test** (50 fraud + 150 normal) dengan kolom tambahan `transaction_id`. Dipakai di aplikasi web untuk demo dan contoh format CSV. Dibuat oleh `src/evaluate.py`. |

## Cara Memakai

Baca langsung dengan pandas, tanpa ekstrak:

```python
import pandas as pd
df = pd.read_csv("data/creditcard.csv.gz")
print(df.shape)  # (284807, 31)
```

Jika butuh file CSV biasa:

```bash
# macOS / Linux
gunzip -k data/creditcard.csv.gz

# Windows (PowerShell, dengan Python)
python -c "import pandas as pd; pd.read_csv('data/creditcard.csv.gz').to_csv('data/creditcard.csv', index=False)"
```

## Ringkasan Statistik

| Statistik | Nilai |
|---|---|
| Jumlah baris | 284.807 |
| Jumlah kolom | 31 |
| Transaksi normal (`Class = 0`) | 284.315 (99,827%) |
| Transaksi fraud (`Class = 1`) | 492 (0,173%) |
| Missing value | 0 |
| Baris duplikat | 1.081 (dihapus saat training) |
| Rentang waktu | 172.792 detik (sekitar 48 jam) |
| Median `Amount` normal | €22,00 |
| Median `Amount` fraud | €9,25 |

## Kolom

| Kolom | Keterangan |
|---|---|
| `Time` | Detik sejak transaksi pertama di dataset |
| `V1` sampai `V28` | Hasil transformasi PCA dari fitur asli. Bank tidak membuka fitur aslinya karena alasan kerahasiaan |
| `Amount` | Nominal transaksi (EUR). Kolom ini tidak ikut ditransformasi PCA |
| `Class` | Label target: `1` = fraud, `0` = normal |

## Sitasi

> Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* In Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.
