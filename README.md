# 📚 Top-N Book Recommendation System (Book-Crossing Dataset)

Aplikasi web interaktif berbasis **Streamlit** untuk merekomendasikan buku terbaik (*Top-N Recommendations*) menggunakan pendekatan *Predictive Scoring* dari model klasifikasi kepuasan pembaca.

Proyek ini disusun sebagai tugas mata kuliah **Data Mining and Visualization** — Departemen Statistika, Institut Teknologi Sepuluh Nopember (ITS).

* **Nama:** Prasasti Ratu Kinasih
* **NRP:** 5003241041

---

## 🎯 Ringkasan Metodologi

1. **Data Cleaning & Aggregation (`BX-Books`, `BX-Book-Ratings`, `BX-Users`)**
   * Pembersihan anomali usia pembaca dan tahun terbit buku.
   * Rekayasa fitur agregasi (*Feature Engineering*) yang mencakup perilaku *User-Centric* (rata-rata rating, standar deviasi, rasio rating implisit & tinggi) dan reputasi *Book-Centric*.
   * Definisi target biner berdasarkan rating eksplisit (`Book-Rating > 0`): `TARGET = 1` (Tidak Puas, rating $\le 5$) dan `TARGET = 0` (Puas, rating $> 5$).

2. **Feature Selection Pipeline**
   * **Variance Threshold:** Menghapus fitur dengan varians rendah ($< 0.01$).
   * **Multicollinearity Filter:** Eliminasi variabel dengan korelasi tinggi ($\vert{}r\vert{} > 0.85$).
   * **LASSO (L1 Regularization):** Seleksi subset fitur prediktor paling signifikan.

3. **Pemodelan & Top-N Ranking**
   * Evaluasi komparatif antara **Logistic Regression (L2)**, **Random Forest (Balanced)**, dan **XGBoost** menggunakan metrik **ROC-AUC** dan **Log-Loss**.
   * Transformasi probabilitas model menjadi skor kepuasan ($1 - P(\text{TARGET}=1)$) untuk memeringkat kandidat buku yang belum pernah dibaca oleh pengguna (termasuk penanganan *Cold-Start User*).

---

## 📂 Struktur Repository

```text
├── app.py                      # Kode utama antarmuka aplikasi Streamlit
├── requirements.txt            # Daftar dependensi library Python
├── recsys_artifacts.pkl        # Artefak model Random Forest, scaler, dan hasil evaluasi
├── books_catalog.parquet       # Katalog buku teragregasi
├── users_sample.parquet        # Sampel profil pengguna aktif
├── ratings_sample.parquet      # Riwayat interaksi rating sampel pengguna
└── Assigment_Recommendation_System_Prasasti_Ratu_Kinasih_(5003241041).ipynb
