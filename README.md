<div align="center">

# 💳 FraudGuard

### Deteksi Transaksi Kartu Kredit Fraud Menggunakan Feedforward Neural Network dan XGBoost dengan SHAP Berbasis Web

Proyek Ujian Akhir Praktikum (UAP) Machine Learning 2026
Laboratorium Informatika, Universitas Muhammadiyah Malang

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-189FDD)
![SHAP](https://img.shields.io/badge/XAI-SHAP-8A2BE2)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)
![Frontend](https://img.shields.io/badge/Frontend-HTML%20%C2%B7%20CSS%20%C2%B7%20JS-E34F26?logo=html5&logoColor=white)
![Vercel](https://img.shields.io/badge/Deploy-Vercel-000000?logo=vercel&logoColor=white)

**[🚀 Live Demo](#-link-live-demo)** · **[📊 Hasil](#-hasil-dan-analisis)** · **[⚙️ Instalasi](#%EF%B8%8F-langkah-instalasi)**

</div>

<p align="center"><img src="docs/screenshots/hero.jpg" width="95%" alt="Tampilan FraudGuard"></p>

---

## 👤 Identitas

| | |
|---|---|
| **Nama** | ega |
| **NIM** | `[isi NIM]` |
| **Kelas** | `[isi kelas]` |
| **Tema** | Economy |
| **Jenis data** | Tabular (numerik) |

---

## 📌 Daftar Isi

1. [Deskripsi Proyek](#-deskripsi-proyek)
2. [Dataset](#-dataset)
3. [Struktur Repository](#-struktur-repository)
4. [Langkah Instalasi](#%EF%B8%8F-langkah-instalasi)
5. [Alur Kerja](#-alur-kerja)
6. [Deskripsi Model](#-deskripsi-model)
7. [Hasil dan Analisis](#-hasil-dan-analisis)
8. [Explainable AI (SHAP)](#-explainable-ai-shap)
9. [Aplikasi Web](#-aplikasi-web)
10. [Link Live Demo](#-link-live-demo)
11. [Referensi](#-referensi)

---

## 📖 Deskripsi Proyek

### Latar Belakang

Penipuan kartu kredit merugikan bank dan nasabah setiap hari. Bank memproses ratusan ribu transaksi per hari, dan petugas tidak mungkin memeriksa semuanya satu per satu. Sistem otomatis harus menandai transaksi mencurigakan dalam hitungan milidetik, sebelum transaksi disetujui.

Masalah utamanya ada di proporsi data. Dalam dataset ini, hanya **0,17%** transaksi yang fraud. Model yang menebak "normal" untuk semua transaksi sudah mencapai akurasi 99,83%, padahal tidak menangkap satu pun penipuan. Karena itu proyek ini menilai model dengan **precision, recall, F1-score, dan PR-AUC**, dan memakai akurasi hanya sebagai pelengkap.

### Tujuan

1. Membangun dan membandingkan dua model untuk klasifikasi biner transaksi (normal atau fraud): **Feedforward Neural Network (FFNN)** dan **XGBoost**.
2. Menangani data yang sangat tidak seimbang dengan *class weighting* dan *threshold tuning*.
3. Menjelaskan alasan di balik setiap prediksi dengan **SHAP** (Explainable AI).
4. Menyajikan model dalam aplikasi web mandiri: backend **Flask** dan frontend custom **HTML, CSS, dan JavaScript**.

---

## 📦 Dataset

| Atribut | Keterangan |
|---|---|
| **Nama** | Credit Card Fraud Detection |
| **Sumber** | [Kaggle: mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| **Pembuat** | Worldline dan Machine Learning Group, Université Libre de Bruxelles (ULB) |
| **Isi** | Transaksi kartu kredit pemegang kartu Eropa selama 2 hari (September 2013) |
| **Jumlah data** | **284.807 baris** |
| **Jumlah kolom** | **31 kolom** (30 fitur + 1 label) |
| **Kelas** | Normal: 284.315 (99,83%) · Fraud: 492 (0,17%) |
| **Missing value** | Tidak ada |
| **Lisensi** | Open Database License (ODbL) v1.0 |

Dataset memenuhi syarat UAP untuk data tabular (minimal 50.000 data dan 12 kolom).

### Penjelasan Kolom

| Kolom | Tipe | Keterangan |
|---|---|---|
| `Time` | numerik | Detik sejak transaksi pertama di dataset (0 sampai 172.792) |
| `V1` s.d. `V28` | numerik | Komponen hasil PCA. Bank merahasiakan fitur asli (identitas, lokasi, merchant, dll.) |
| `Amount` | numerik | Nominal transaksi dalam Euro |
| `Class` | biner | **Label target**: `1` = fraud, `0` = normal |

### File Dataset di Repository

Dataset lengkap tersedia di folder [`data/`](data/), jadi kamu tidak perlu mengunduh dari Kaggle.

| File | Ukuran | Isi |
|---|---|---|
| [`data/creditcard.csv.gz`](data/creditcard.csv.gz) | 65 MB | Dataset lengkap 284.807 baris, dikompres gzip (asli 144 MB) |
| [`data/sample_transactions.csv`](data/sample_transactions.csv) | 105 KB | 200 transaksi dari data test (50 fraud, 150 normal) untuk demo web |

Pandas membaca file `.gz` langsung tanpa perlu diekstrak:

```python
import pandas as pd
df = pd.read_csv("data/creditcard.csv.gz")
```

Detail lengkap ada di [`data/README.md`](data/README.md).

### Exploratory Data Analysis

<p align="center">
  <img src="reports/figures/class_distribution.png" width="45%">
  <img src="reports/figures/feature_correlation.png" width="45%">
</p>

<p align="center"><img src="reports/figures/amount_time_distribution.png" width="90%"></p>

Temuan EDA:

- Ketimpangan kelas ekstrem: 1 transaksi fraud untuk setiap 578 transaksi normal.
- Median nominal transaksi fraud (€9,25) lebih kecil dari transaksi normal (€22,00). Pelaku sering menguji kartu curian dengan nominal kecil.
- Fitur `V17`, `V14`, `V12`, dan `V10` berkorelasi negatif paling kuat dengan label fraud (r = -0,33 sampai -0,22).
- Ada 1.081 baris duplikat. Pipeline menghapusnya agar baris yang sama tidak muncul di data train dan test sekaligus.

---

## 📁 Struktur Repository

```
uap-ml-credit-card-fraud-detection/
├── web/                          # Aplikasi web mandiri
│   ├── app.py                    # Backend Flask (halaman + REST API)
│   ├── inference.py              # Inference ringan: NumPy + XGBoost, SHAP dari XGBoost
│   ├── templates/index.html      # Struktur halaman
│   └── static/
│       ├── css/style.css         # Tampilan (tema terang, responsif)
│       └── js/app.js             # Interaksi, bar probabilitas, grafik SHAP, upload CSV
├── data/
│   ├── creditcard.csv.gz         # Dataset lengkap (terkompresi)
│   ├── sample_transactions.csv   # 200 contoh transaksi untuk demo
│   └── README.md                 # Kartu dataset
├── models/
│   ├── ffnn_model.keras          # Model FFNN terlatih (TensorFlow)
│   ├── ffnn_weights.npz          # Bobot FFNN untuk server web (NumPy)
│   ├── xgboost_model.json        # Model XGBoost terlatih
│   ├── scaler.joblib             # StandardScaler (fit di data train)
│   ├── scaler.json               # Mean dan std scaler untuk server web
│   └── model_meta.json           # Threshold dan hyperparameter terbaik
├── reports/
│   ├── figures/                  # Semua grafik EDA, evaluasi, dan SHAP
│   ├── metrics.json              # Metrik lengkap pada data test
│   ├── eda_stats.json            # Statistik dataset
│   ├── ffnn_history.json         # Riwayat training FFNN per epoch
│   ├── xgboost_history.json      # Riwayat training XGBoost per pohon
│   └── xgboost_tuning.json       # Hasil 12 percobaan random search
├── src/
│   ├── config.py                 # Path, nama fitur, seed
│   ├── data.py                   # Load, split, scaling, pencarian threshold
│   ├── eda.py                    # Exploratory data analysis
│   ├── train_ffnn.py             # Training model 1: FFNN
│   ├── train_xgboost.py          # Training model 2: XGBoost + tuning
│   ├── evaluate.py               # Evaluasi, grafik, SHAP
│   ├── export_web_model.py       # Ekspor model ke format ringan untuk web
│   └── utils.py
├── docs/screenshots/             # Tangkapan layar aplikasi
├── index.py                      # Entry point untuk Vercel
├── vercel.json                   # Konfigurasi function Vercel (file yang dikecualikan)
├── .vercelignore                 # File yang tidak diunggah ke Vercel
├── passenger_wsgi.py             # Entry point untuk PythonAnywhere dan cPanel
├── scripts/make_deploy_zip.py    # Membuat zip berisi file web saja (1 MB)
├── requirements-hosting.txt      # Dependensi web dengan versi fleksibel (Python 3.10+)
├── render.yaml                   # Konfigurasi deploy Render (alternatif)
├── .python-version               # Versi Python (3.12)
├── pyproject.toml                # Konfigurasi PDM (dependensi web + grup train)
├── requirements.txt              # Dependensi web saja (ringan, untuk deploy)
├── requirements-train.txt        # Dependensi lengkap (training + web)
└── README.md
```

---

## ⚙️ Langkah Instalasi

### Prasyarat

- Python **3.12** (versi library di repo dikunci untuk 3.12)
- Git
- Ruang disk sekitar 2 GB untuk dependensi

### 1. Clone repository

```bash
git clone https://github.com/egafaiz/uap-ml-credit-card-fraud-detection.git
cd uap-ml-credit-card-fraud-detection
```

### 2. Install dependensi

Ada dua pilihan, tergantung kebutuhan:

| Kebutuhan | File | Ukuran |
|---|---|---|
| Hanya menjalankan web | `requirements.txt` (Flask, XGBoost, NumPy) | sekitar 200 MB |
| Melatih ulang model + web | `requirements-train.txt` atau `pdm install -G train` | sekitar 2 GB (ada TensorFlow) |

**Opsi A: PDM** (sesuai modul praktikum)

```bash
pip install pdm
pdm install            # hanya web
pdm install -G train   # training + web
```

**Opsi B: pip + virtual environment**

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt          # hanya web
# atau
pip install -r requirements-train.txt    # training + web
```

### 3. Jalankan aplikasi web

Model hasil training sudah tersedia di folder `models/`, jadi aplikasi bisa langsung dijalankan.

```bash
# PDM
pdm run app

# pip
python web/app.py
```

Buka `http://localhost:5000` di browser.

Untuk mode production (seperti di server):

```bash
gunicorn --chdir web app:app --workers 1 --threads 4 --bind 0.0.0.0:8000
```

### 4. (Opsional) Latih ulang model dari awal

| Langkah | PDM | pip |
|---|---|---|
| EDA | `pdm run eda` | `python src/eda.py` |
| Training XGBoost | `pdm run train-xgb` | `python src/train_xgboost.py` |
| Training FFNN | `pdm run train-ffnn` | `python src/train_ffnn.py` |
| Evaluasi + grafik | `pdm run evaluate` | `python src/evaluate.py` |
| Ekspor model untuk web | `pdm run export` | `python src/export_web_model.py` |
| **Semua sekaligus** | `pdm run train-all` | jalankan kelima perintah di atas berurutan |

Di laptop dengan 4 core CPU, seluruh pipeline selesai dalam sekitar 5 menit. GPU tidak diperlukan.

---

## 🔄 Alur Kerja

```mermaid
flowchart LR
    A[creditcard.csv.gz<br/>284.807 baris] --> B[Hapus 1.081 duplikat]
    B --> C[Split stratified<br/>70 / 15 / 15]
    C --> D[StandardScaler<br/>fit di train]
    D --> E1[FFNN<br/>class weight 1:5]
    D --> E2[XGBoost<br/>random search 12x]
    E1 --> F[Threshold tuning<br/>5-fold CV]
    E2 --> F
    F --> G[Evaluasi di data test]
    G --> H[Ekspor model ringan]
    H --> I[Web Flask + HTML/CSS/JS]
```

### Pembagian Data

| Subset | Jumlah baris | Fraud | Fungsi |
|---|---:|---:|---|
| Train | 198.608 | 331 | Melatih model |
| Validation | 42.559 | 71 | Early stopping dan pemilihan hyperparameter |
| Test | 42.559 | 71 | Evaluasi akhir (model tidak pernah melihat data ini saat training) |

Split memakai `stratify` agar proporsi fraud di ketiga subset sama (0,17%). Scaler hanya di-fit pada data train untuk mencegah *data leakage*.

### Strategi Menangani Data Tidak Seimbang

1. **Class weighting.** Kesalahan pada transaksi fraud mendapat penalti lebih besar saat training. FFNN memakai bobot `{0: 1, 1: 5}`. XGBoost memakai `scale_pos_weight = 24,5` (akar dari rasio normal:fraud).
2. **Metrik yang tepat.** Early stopping dan tuning memantau **PR-AUC**. Metrik ini fokus pada kelas fraud dan tidak terpengaruh banyaknya transaksi normal.
3. **Threshold tuning.** Batas keputusan default 0,5 belum tentu optimal. Threshold dipilih dari F1-score tertinggi pada prediksi *out-of-fold* (5-fold cross validation) di data train + validation. Data validasi saja hanya punya 71 fraud, sehingga threshold yang dipilih di sana mudah overfit. Percobaan awal membuktikannya: threshold dari data validasi (0,97) menurunkan F1 XGBoost di data test dari 0,837 menjadi 0,800.

---

## 🧠 Deskripsi Model

### Model 1: Feedforward Neural Network (FFNN / MLP)

Jaringan saraf *fully connected* dengan TensorFlow/Keras.

```
Input (30 fitur)
   ↓
Dense(128, ReLU) → BatchNormalization → Dropout(0.3)
   ↓
Dense(64, ReLU)  → BatchNormalization → Dropout(0.3)
   ↓
Dense(32, ReLU)
   ↓
Dense(1, Sigmoid)  →  probabilitas fraud
```

| Konfigurasi | Nilai |
|---|---|
| Total parameter | 15.105 |
| Loss | Binary cross-entropy |
| Optimizer | Adam (learning rate 0,001) |
| Batch size | 2.048 |
| Class weight | `{0: 1, 1: 5}` |
| Callback | EarlyStopping (patience 10, pantau `val_pr_auc`), ReduceLROnPlateau (faktor 0,5) |
| Epoch | Berhenti di epoch 39, bobot terbaik dari epoch 29 |
| Threshold | 0,573 |

**Alasan pemilihan:** FFNN mampu mempelajari interaksi non-linear antar 30 fitur numerik. BatchNormalization menstabilkan training, dan Dropout mencegah model menghafal 331 contoh fraud di data train.

**Pemilihan class weight:** Dengan pengaturan lain yang sama, bobot 24,5 (akar rasio kelas) menghasilkan PR-AUC validasi 0,840, sedangkan bobot 5 menghasilkan 0,851. Bobot terlalu besar membuat model terlalu sering menandai transaksi normal sebagai fraud.

### Model 2: XGBoost (Extreme Gradient Boosting)

Ensemble *decision tree* yang dibangun bertahap. Setiap pohon baru memperbaiki kesalahan pohon sebelumnya.

| Hyperparameter | Ruang pencarian | Terbaik |
|---|---|---|
| `max_depth` | 3, 4, 5, 6, 8 | **8** |
| `learning_rate` | 0,03; 0,05; 0,1 | **0,1** |
| `subsample` | 0,7; 0,8; 1,0 | **0,8** |
| `colsample_bytree` | 0,6; 0,8; 1,0 | **0,6** |
| `min_child_weight` | 1, 3, 5 | **3** |
| `gamma` | 0; 0,5; 1 | **0** |
| `n_estimators` | maks 1.500 + early stopping 50 | **170 pohon** |
| `scale_pos_weight` | tetap | 24,5 |
| Threshold | | 0,540 |

**Tuning:** *Random search* 12 kombinasi, dinilai dengan PR-AUC di data validasi. Skor antar kombinasi berkisar 0,744 sampai 0,873. Hasil lengkap ada di [`reports/xgboost_tuning.json`](reports/xgboost_tuning.json).

**Alasan pemilihan:** XGBoost menjadi standar untuk data tabular. Model ini cepat dilatih, menangani interaksi fitur secara otomatis, dan kompatibel dengan `TreeExplainer` dari SHAP untuk menghitung nilai SHAP yang eksak.

---

## 📊 Hasil dan Analisis

### Metrik pada Data Test (42.559 transaksi, 71 fraud)

| Metrik | FFNN | XGBoost | Unggul |
|---|---:|---:|:---:|
| Accuracy | 0,9993 | **0,9995** | XGBoost |
| Precision | 0,7857 | **0,9310** | XGBoost |
| Recall | **0,7746** | 0,7606 | FFNN |
| **F1-score** | 0,7801 | **0,8372** | **XGBoost** |
| ROC-AUC | 0,9720 | **0,9738** | XGBoost |
| **PR-AUC** | 0,8261 | **0,8277** | seri |
| True Positive (fraud tertangkap) | **55** | 54 | FFNN |
| False Positive (normal dituduh fraud) | 15 | **4** | XGBoost |
| False Negative (fraud lolos) | **16** | 17 | FFNN |
| Waktu training (CPU 4 core) | 28,5 detik | **3,4 detik** | XGBoost |

<p align="center"><img src="reports/figures/metrics_comparison.png" width="85%"></p>

### Confusion Matrix

<p align="center"><img src="reports/figures/confusion_matrix.png" width="80%"></p>

### Kurva ROC dan Precision-Recall

<p align="center"><img src="reports/figures/roc_pr_curves.png" width="95%"></p>

### Riwayat Training

<p align="center"><img src="reports/figures/training_history.png" width="100%"></p>

### Analisis

**1. XGBoost lebih unggul secara keseluruhan.** F1-score XGBoost (0,837) lebih tinggi 0,057 poin dari FFNN (0,780). Selisih terbesar ada di precision: dari setiap 100 transaksi yang ditandai fraud, 93 benar fraud pada XGBoost, dan 79 pada FFNN. Dalam angka absolut, XGBoost hanya salah menuduh 4 transaksi normal, sedangkan FFNN 15.

**2. Kemampuan menangkap fraud hampir sama.** FFNN menangkap 55 dari 71 fraud, XGBoost 54. Selisih satu transaksi ini terlalu kecil untuk disebut keunggulan. PR-AUC kedua model juga hampir identik (0,826 dan 0,828). Artinya, kedua model memeringkat transaksi berdasarkan risiko dengan kualitas setara. Perbedaan precision muncul dari posisi threshold dan bentuk distribusi probabilitas masing-masing model.

**3. Kenapa XGBoost lebih cocok untuk data ini?** Fitur `V1` sampai `V28` sudah berupa komponen PCA yang bersih dan tidak berkorelasi. Pohon keputusan memotong ruang fitur dengan aturan seperti "V14 < -5", dan aturan semacam itu sesuai dengan pola fraud di data ini (lihat bagian SHAP). FFNN butuh lebih banyak data fraud untuk mempelajari batas keputusan serupa, sementara data train hanya punya 331 contoh fraud.

**4. Akurasi menyesatkan.** Kedua model mencapai akurasi di atas 99,9%, tetapi model "tebak semua normal" pun sudah mendapat 99,83%. Akurasi kedua model hanya berselisih 0,02%, padahal jumlah transaksi normal yang salah dituduh berbeda hampir empat kali lipat (15 dan 4).

**5. Dampak threshold tuning.** Threshold hasil 5-fold CV (0,54 dan 0,57) memberi F1 yang sama dengan threshold 0,5 di data test. Ini menunjukkan model sudah terkalibrasi wajar. Threshold yang dipilih dari data validasi saja (0,97) justru menurunkan recall XGBoost ke 0,676, jadi validasi silang memang diperlukan.

**6. Keterbatasan.**
- Data test hanya berisi 71 fraud, sehingga satu transaksi mengubah recall sebesar 1,4 poin. Selisih kecil antar model perlu dibaca dengan hati-hati.
- Fitur PCA membuat SHAP sulit diterjemahkan ke istilah bisnis. Kita tahu `V14` penting, tetapi tidak tahu fitur asli apa yang membentuknya.
- Data berasal dari tahun 2013 dan hanya mencakup 2 hari. Pola fraud berubah seiring waktu (*concept drift*), jadi model di produksi perlu dilatih ulang secara berkala.

### Kesimpulan

XGBoost menjadi model terbaik untuk kasus ini dengan **F1-score 0,837, precision 0,931, dan PR-AUC 0,828**. Model ini juga lebih cepat dilatih (3,4 detik dibanding 28,5 detik) dan mendukung SHAP eksak. FFNN tetap berguna sebagai pembanding dan sebagai model kedua di aplikasi web: transaksi yang ditandai kedua model layak mendapat prioritas pemeriksaan tertinggi.

---

## 🔍 Explainable AI (SHAP)

SHAP (*SHapley Additive exPlanations*) menghitung kontribusi setiap fitur terhadap satu prediksi. Proyek ini memakai `shap.TreeExplainer` pada model XGBoost, dengan sampel seluruh 71 fraud dan 2.000 transaksi normal dari data test.

<p align="center">
  <img src="reports/figures/shap_summary.png" width="49%">
  <img src="reports/figures/shap_importance.png" width="45%">
</p>

Cara membaca grafik kiri: setiap titik adalah satu transaksi. Warna merah berarti nilai fitur tinggi, biru berarti rendah. Titik di kanan sumbu nol mendorong prediksi ke arah fraud.

- **`V14`** paling berpengaruh. Nilai `V14` yang sangat negatif (titik biru di kanan) menaikkan probabilitas fraud secara tajam.
- **`V4`** berperan sebaliknya: nilai tinggi mengarah ke fraud.
- **`V12`, `V10`, dan `V11`** melengkapi lima fitur teratas. Pola ini cocok dengan hasil korelasi di tahap EDA.
- **`Amount`** hanya berada di peringkat 11, sehingga nominal transaksi saja tidak cukup untuk mendeteksi fraud.

Di aplikasi web, setiap transaksi yang dicek mendapat **grafik kontribusi SHAP** untuk transaksi itu sendiri, lengkap dengan kalimat penjelasan otomatis.

---

## 🌐 Aplikasi Web

**FraudGuard** adalah web mandiri (bukan Streamlit). Backend memakai **Flask**, dan frontend ditulis sendiri dengan **HTML, CSS, dan JavaScript** tanpa framework. Tampilannya dibuat seperti laporan analis: latar terang, tabel angka, dan warna merah hanya untuk fraud. Halaman ini juga responsif di HP.

### Fitur

| Bagian | Fitur |
|---|---|
| **Cek transaksi** | Pilih contoh transaksi dari data test (filter fraud/normal, tombol acak), atau ubah nilai fitur lewat slider dan input manual. Hasil langsung diperbarui: keputusan (normal, perlu dicek, fraud), bar probabilitas kedua model dengan garis threshold, grafik kontribusi SHAP, dan satu kalimat yang menyebut fitur paling berpengaruh. |
| **Batch CSV** | Tarik dan lepas file CSV (maksimal 50.000 baris). Browser membaca file itu sendiri lalu mengirimnya ke server per 2.000 baris, sehingga setiap request hanya sekitar 1 MB dan lolos batas 4,5 MB di Vercel. Progresnya tampil di tombol. Aplikasi menampilkan ringkasan angka, tabel hasil yang diurutkan dari risiko tertinggi dengan bar probabilitas, filter "hanya yang ditandai", dan tombol unduh CSV hasil. Jika file punya kolom `Class`, aplikasi menghitung precision, recall, dan F1 untuk FFNN, XGBoost, dan gabungan keduanya. |
| **Performa** | Tabel perbandingan FFNN dan XGBoost (nilai yang lebih baik dicetak tebal), catatan analisis, dan galeri grafik (confusion matrix, ROC/PR, riwayat training, SHAP) yang bisa diperbesar. |
| **Dataset** | Statistik dataset, visualisasi ketimpangan kelas, dan grafik EDA. |

Aturan keputusan: transaksi ditandai **FRAUD** jika minimal satu model memberi probabilitas di atas threshold-nya. Jika hanya satu model yang menandai, statusnya **perlu dicek**. Jika keduanya menandai, statusnya **fraud, 2 model**.

<p align="center">
  <img src="docs/screenshots/cek_transaksi.jpg" width="66%">
  <img src="docs/screenshots/mobile.jpg" width="25%">
</p>
<p align="center"><img src="docs/screenshots/prediksi_batch.jpg" width="90%"></p>

### REST API

Frontend memanggil API berikut. Kamu juga bisa memanggilnya langsung, misalnya dengan Postman.

| Method | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/api/meta` | Daftar fitur, threshold, metrik, statistik dataset, dan daftar contoh transaksi |
| `GET` | `/api/sample/<id>` | Nilai 30 fitur dari satu contoh transaksi, misalnya `/api/sample/TRX-0002` |
| `POST` | `/api/predict` | Prediksi satu transaksi. Body: `{"features": {"Time": 0, "V1": ..., "Amount": 10.5}}` |
| `POST` | `/api/predict-rows` | Prediksi banyak baris sekaligus (maksimal 5.000). Body: `{"rows": [[Time, V1, ..., V28, Amount], ...]}`. Dipakai frontend untuk fitur batch |
| `POST` | `/api/predict-batch` | Prediksi file CSV langsung di server (form-data, field `file`, maksimal 20.000 baris) |
| `GET` | `/health` | Cek server hidup |

Contoh respons `/api/predict`:

```json
{
  "proba": {"ffnn": 0.967, "xgboost": 0.998},
  "verdict": {"fraud": true, "votes": 2, "level": "high", "label": "Risiko tinggi"},
  "shap": {"base": -3.85, "contributions": [{"feature": "V14", "value": -15.30, "shap": 5.06}, "..."]}
}
```

### Kenapa server web tidak memakai TensorFlow?

Shared hosting dan hosting gratis biasanya membatasi RAM, sedangkan memuat model dengan TensorFlow saja sudah memakai sekitar 590 MB RAM. Solusinya:

1. **FFNN** dilatih dengan TensorFlow, lalu `src/export_web_model.py` mengekspor bobotnya ke file NumPy. Server menjalankan *forward pass* dengan NumPy. BatchNormalization saat inference hanyalah transformasi linear `x * scale + shift`, dan Dropout tidak aktif, jadi perhitungannya sama persis. Script ekspor membandingkan hasil Keras dan NumPy pada 42.559 transaksi test, dan selisih maksimumnya hanya **3 × 10⁻⁷**.
2. **SHAP** dihitung dengan fitur bawaan XGBoost (`pred_contribs=True`). XGBoost memakai algoritma TreeSHAP yang sama dengan `shap.TreeExplainer`, dan hasilnya identik (selisih 0).
3. **Scaler** disimpan sebagai JSON (mean dan standar deviasi), jadi server tidak butuh scikit-learn.

Hasilnya, server web hanya memakai sekitar **175 MB RAM** di puncaknya. Memproses 20.000 transaksi butuh kurang dari 1 detik.

---

## 🚀 Link Live Demo

> **🔗 Live Demo:** `[tempel link Vercel di sini]`

### Pilihan Hosting Gratis

| Platform | Paket gratis | Catatan |
|---|---|---|
| **Vercel (Hobby)** | Memori 2 GB, bundle Python maksimal 500 MB, body request/response maksimal 4,5 MB | ✅ **Utama.** Bundle aplikasi ini sekitar 192 MB. Deploy otomatis setiap ada push ke GitHub. |
| **PythonAnywhere (Beginner)** | Disk 512 MiB, 1 web app, 1 worker, web app aktif 1 bulan lalu harus diperpanjang | ✅ **Cadangan.** Aplikasi butuh sekitar 210 MB disk. |
| Render, Hugging Face Spaces | Saat ini tidak gratis untuk proyek seperti ini | ❌ |

Sumber: [Vercel Functions Limits](https://vercel.com/docs/functions/limitations), [Flask di Vercel](https://vercel.com/docs/frameworks/backend/flask), [PythonAnywhere Free Accounts](https://help.pythonanywhere.com/pages/FreeAccountsFeatures/).

### Kebutuhan Sumber Daya (hasil pengukuran)

| Komponen | Ukuran |
|---|---|
| File aplikasi web | 1,9 MB |
| Library Python (Flask, XGBoost, NumPy, SciPy) | sekitar 190 MB |
| **Total bundle / disk** | **sekitar 192 MB** (+ sekitar 60 MB cache pip saat instalasi jika tidak memakai `--no-cache-dir`) |
| RAM saat idle | sekitar 60 MB |
| RAM puncak (memproses 20.000 transaksi) | sekitar 175 MB |

### Opsi 1: Deploy ke Vercel (gratis)

Repo ini sudah siap di-import ke Vercel tanpa pengaturan tambahan:

- `index.py` di root berisi objek Flask `app`, yang otomatis dicari Vercel.
- `pyproject.toml` dan `requirements.txt` hanya berisi library untuk web (Flask, XGBoost, NumPy). TensorFlow dan library training ada di grup terpisah, jadi tidak ikut terpasang.
- `.vercelignore` dan `vercel.json` mengecualikan dataset 65 MB, model Keras, kode training, dan screenshot dari bundle.

Langkah:

1. Buka [vercel.com/signup](https://vercel.com/signup), pilih **Hobby**, lalu daftar dengan **Continue with GitHub**.
2. Di dashboard, klik **Add New…** → **Project**.
3. Cari `uap-ml-credit-card-fraud-detection`, lalu klik **Import**. Jika repo tidak muncul, klik **Adjust GitHub App Permissions** dan beri akses ke repo ini.
4. Biarkan pengaturan bawaan: **Framework Preset** terisi **Flask**, dan **Root Directory** `./`. Tidak perlu mengisi Build Command atau environment variable.
5. Klik **Deploy** dan tunggu sekitar 1 sampai 3 menit.
6. Salin URL produksi (format `https://nama-proyek.vercel.app`) ke bagian atas ini. Cek juga `https://nama-proyek.vercel.app/health`, yang harus menampilkan `{"status": "ok"}`.

Setiap kali kamu push ke branch `main`, Vercel otomatis deploy ulang.

> 💡 Request pertama setelah lama tidak dibuka butuh beberapa detik lebih lama (*cold start*), karena server harus memuat model. Buka link demo sekali sebelum presentasi.

### Opsi 2: Deploy ke PythonAnywhere (gratis, cadangan)

**1. Siapkan file aplikasi.** Di komputer, jalankan perintah ini dari root repo untuk membuat `fraudguard-web.zip` (1 MB, hanya file web):

```bash
python scripts/make_deploy_zip.py
```

**2. Daftar dan upload.**

1. Daftar akun **Beginner** (gratis) di [pythonanywhere.com](https://www.pythonanywhere.com/pricing/).
2. Buka tab **Files**, lalu upload `fraudguard-web.zip` ke folder home (`/home/USERNAME/`).

**3. Pasang library.** Buka tab **Consoles** → **Bash**, lalu jalankan (ganti `python3.12` dengan versi tertinggi yang tersedia, minimal 3.10):

```bash
unzip fraudguard-web.zip -d fraudguard
mkvirtualenv --python=python3.12 fraudguard
pip install --no-cache-dir -r ~/fraudguard/requirements-hosting.txt
```

**4. Buat web app.**

1. Buka tab **Web** → **Add a new web app** → **Next** → pilih **Manual configuration** → pilih versi Python yang sama dengan langkah 3.
2. Di bagian **Code**, isi **Source code** dengan `/home/USERNAME/fraudguard`.
3. Di bagian **Virtualenv**, isi `/home/USERNAME/.virtualenvs/fraudguard`.
4. Klik link **WSGI configuration file**, hapus semua isinya, lalu ganti dengan:

   ```python
   import sys
   sys.path.insert(0, "/home/USERNAME/fraudguard")
   from passenger_wsgi import application
   ```

   Ganti `USERNAME` dengan username PythonAnywhere kamu, lalu klik **Save**.
5. (Opsional, agar lebih cepat) Di bagian **Static files**, tambahkan URL `/static/` dengan Directory `/home/USERNAME/fraudguard/web/static`.
6. Kembali ke tab **Web**, klik **Reload**. Aplikasi bisa dibuka di `https://USERNAME.pythonanywhere.com`.

> ⚠️ Web app gratis di PythonAnywhere berhenti setelah 1 bulan. Klik tombol **Run until 1 month from today** di tab **Web** sebelum masa aktifnya habis.

### Opsi 3: Shared hosting cPanel (berbayar)

Jika memakai hosting cPanel seperti NyanHosting, gunakan menu **Setup Python App** dengan **Application startup file** `passenger_wsgi.py` dan **Entry point** `application`. Upload dan extract `fraudguard-web.zip`, lalu jalankan **Run Pip Install** dengan file `requirements-hosting.txt`. Pastikan versi Python minimal 3.10.

### Jika Terjadi Error

| Gejala | Penyebab dan solusi |
|---|---|
| Vercel: build gagal karena ukuran melebihi 500 MB | Pastikan `.vercelignore` ikut ter-push dan `pyproject.toml` tidak berisi TensorFlow di bagian `dependencies`. |
| Vercel: error 500 di semua halaman | Buka **Deployments** → deployment terbaru → **Logs** untuk melihat pesan error Python. |
| PythonAnywhere: "Something went wrong" | Buka **error log** di tab **Web**. Biasanya path di file WSGI salah atau virtualenv belum diisi. |
| `No matching distribution found for xgboost-cpu` | Versi Python di bawah 3.10. Buat ulang virtualenv dengan Python yang lebih baru. |
| Tampilan tanpa CSS | Pastikan folder `web/static` ikut terekstrak. |

---

## 📚 Referensi

1. Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium Series on Computational Intelligence (SSCI).
2. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794.
3. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* Advances in Neural Information Processing Systems 30 (NeurIPS).
4. Saito, T., & Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE, 10(3), e0118432.
5. Dataset: [Credit Card Fraud Detection, Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), Machine Learning Group ULB.

---

<div align="center">
Dibuat untuk UAP Machine Learning 2026 · Laboratorium Informatika UMM
</div>
