# 🌿Analisis Perbandingan Arsitektur CNN dan Pengaruh Augmentasi Data terhadap Generalisasi Model dalam Klasifikasi Penyakit Daun Pisang pada Citra Lapangan

Aplikasi web interaktif berbasis **Python** dan **Streamlit** (*Dark Bento Grid*) untuk membandingkan performa **3 arsitektur CNN** (**MobileNetV2**, **EfficientNetB0**, dan **ResNet50**) pada **3 skenario augmentasi data** menggunakan dataset **BananaLSD (`OriginalSet`)**, dilengkapi interpretabilitas visual **Grad-CAM**.

Proyek ini disusun untuk Ujian Akhir Semester (UAS) mata kuliah **Deep Learning**, Program Studi **S1 Ilmu Komputer, Fakultas Teknik, Universitas Bumigora, Mataram**.

---

## 🔗 Tautan Cepat

| Komponen | Tautan |
| :--- | :--- |
| **Aplikasi Web Online (Live)** | https://project-daun-pisank-b5qbd5wxgb2p9hq4q49uct.streamlit.app/ |
| **Repository GitHub** | https://github.com/asrorramdani/Project-Daun-Pisank |
| **Model Terbaik (GitHub Releases v1.0)** | https://github.com/asrorramdani/Project-Daun-Pisank/releases/download/v1.0/best_model_uas.keras |
| **Dataset Kaggle (BananaLSD)** | https://www.kaggle.com/datasets/shifatearman/bananalsd |
| **Notebook Google Colab** | `[Isi Link Google Colab]` |

---

## 🧭 Alur Proyek (8 Tahap)

1. **Akuisisi & Kurasi Data:** Mengambil hanya folder `OriginalSet` (**937 citra asli, 4 kelas**), pemeriksaan file rusak (`PIL.Image.verify()`), dan penghapusan duplikat via hash **MD5**.
2. **Split Data (*Zero Data Leakage*):** *Stratified split* **`70:20:10`** dilakukan **sebelum augmentasi** (`val` & `test` tetap murni), ditambah salinan uji gangguan lapangan deterministik (`test_field_corrupted`).
3. **Preprocessing:** Koreksi orientasi EXIF (`ImageOps.exif_transpose`), konversi **RGB 3-kanal**, dan *resize* seragam **`224×224` px**.
4. **Augmentasi & Normalisasi:** 3 skenario **Albumentations** (khusus *train set*) dan normalisasi spesifik menggunakan `preprocess_input` bawaan masing-masing arsitektur ImageNet.
5. **Pelatihan 2 Fase (Colab GPU T4):** Melatih **9 model** (3 arsitektur × 3 skenario) dengan *classification head* seragam (*frozen backbone* → *fine-tuning*).
6. **Evaluasi & Grad-CAM:** Pengujian pada **90 citra uji** (`test_clean` vs `test_field_corrupted`) dengan metrik utama **Macro-F1**, *Confusion Matrix*, kurva pelatihan, dan **Grad-CAM**.
7. **Desain UI/UX di Figma:** Prototipe 4 halaman (`01 · Analisis Eksperimen`, `02 · Galeri Evaluasi & Grad-CAM`, `03 · Diagnosis Daun Pisang`, `04 · Metodologi & Dataset`).
8. **Pengembangan & Deployment Web:** Implementasi **Streamlit** (*Dark Bento Grid*), host model besar (`227,76 MB`) via **GitHub Releases (`v1.0`)**, dan deploy ke **Streamlit Community Cloud** (Python 3.11).

---

## 📂 Dataset & Skenario Augmentasi

Hanya folder **`OriginalSet`** yang digunakan agar bebas *data leakage*:
- **Sigatoka (`sigatoka`):** 473 citra (50,48%)
- **Pestalotiopsis (`pestalotiopsis`):** 173 citra (18,46%)
- **Cordana (`cordana`):** 162 citra (17,29%)
- **Healthy (`healthy`):** 129 citra (13,77%)

| Skenario | Keterangan | `cordana` | `healthy` | `pestalotiopsis` | `sigatoka` | Total Train |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **S1_Baseline** | Tanpa augmentasi (asli) | 113 | 64 | 120 | 331 | **628** |
| **S2_Geometris** | Flip, rotasi & geser ringan (2×) | 226 | 128 | 240 | 662 | **1.256** |
| **S3_Lapangan_Balanced** | Geometris + cahaya, kontras, bayangan & noise (seimbang) | 662 | 662 | 662 | 662 | **2.648** |

**Data Uji (90 citra):** `cordana` (16), `healthy` (9), `pestalotiopsis` (17), `sigatoka` (48).

---

## 📊 Hasil Evaluasi 9 Eksperimen

| Arsitektur | Skenario | Clean Acc (%) | Clean Macro-F1 (%) | Field Acc (%) | Field Prec (%) | Field Rec (%) | Field Macro-F1 (%) | Drop Acc (%) | Params | Ukuran (MB) | Inferensi (ms/img) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | **S3_Lapangan_Balanced** | **100,00** | **100,00** | **97,78** | **95,45** | **97,06** | **95,94** | **2,22** | 24.113.284 | 227,76 | 48,52 |
| **MobileNetV2** | **S3_Lapangan_Balanced** | 97,78 | 97,51 | 94,44 | 91,51 | 95,50 | 92,99 | 3,33 | 2.586.948 | **26,53** | **42,70** |
| **EfficientNetB0** | **S3_Lapangan_Balanced** | 98,89 | 98,48 | 94,44 | 90,97 | 94,55 | 92,01 | 4,44 | 4.378.535 | 43,36 | 73,10 |
| EfficientNetB0 | S2_Geometris | 97,78 | 96,36 | 93,33 | 91,26 | 92,13 | 90,59 | 4,44 | 4.378.535 | 43,36 | 86,83 |
| MobileNetV2 | S2_Geometris | 97,78 | 98,00 | 92,22 | 87,97 | 94,45 | 90,34 | 5,56 | 2.586.948 | 26,53 | 47,89 |
| ResNet50 | S2_Geometris | 98,89 | 98,48 | 92,22 | 93,10 | 89,52 | 90,29 | 6,67 | 24.113.284 | 227,76 | 54,09 |
| MobileNetV2 | S1_Baseline | 97,78 | 97,39 | 85,56 | 82,95 | 85,63 | 80,65 | 12,22 | 2.586.948 | 26,53 | 231,15 |
| EfficientNetB0 | S1_Baseline | 97,78 | 96,36 | 77,78 | 77,10 | 82,94 | 74,80 | 20,00 | 4.378.535 | 43,36 | 265,55 |
| ResNet50 | S1_Baseline | 100,00 | 100,00 | 75,56 | 80,23 | 78,77 | 73,24 | 24,44 | 24.113.284 | 227,76 | 179,89 |

### Temuan Utama
- **Model terbaik (akurasi & ketahanan):** `ResNet50 (S3_Lapangan_Balanced)` — *Field Macro-F1* **95,94%**, *Drop Acc* hanya **2,22%** (dibanding `ResNet50 S1_Baseline` yang anjlok **24,44%**).
- **Model paling efisien:** `MobileNetV2 (S3_Lapangan_Balanced)` — ukuran **26,53 MB** (~8,6× lebih ringan), inferensi tercepat **42,70 ms/img**, dengan *Field Macro-F1* **92,99%**.
- **Confusion Matrix (`ResNet50 S3`):** `test_clean` **90/90 benar (0 salah)**; `test_field_corrupted` **88/90 benar** (2 citra `pestalotiopsis` diprediksi sebagai `healthy`).
- **Grad-CAM (`ResNet50 S3`):** fokus aktivasi tepat berada pada area lesi penyakit (`cordana` 100,0%, `healthy` 100,0%, `pestalotiopsis` 99,9%, `sigatoka` 97,8%).

---

## 🖥️ Fitur Aplikasi Web (4 Halaman)

- **`01 · Overview`** — Ringkasan model pemenang, metrik utama, filter interaktif, grafik Plotly, dan unduh tabel CSV.
- **`02 · Evaluasi`** — Galeri 4 visualisasi hasil evaluasi (`perbandingan_macro_f1.png`, `kurva_pelatihan_sisa.png`, `confusion_matrix_best_model.png`, `gradcam_best_model.jpg`).
- **`03 · Scan Daun`** — Unggah banyak foto baru dari laptop/HP, prediksi kelas + probabilitas, overlay **Grad-CAM** dengan slider opasitas, peringatan kepercayaan rendah (`<60%`), dan riwayat prediksi CSV.
- **`04 · Riset`** — Penjelasan dataset, *split* `70:20:10`, skenario augmentasi, arsitektur, dan protokol pelatihan.

---

## 🗂️ Struktur Repository

```text
Project-Daun-Pisank/
├── .streamlit/
│   └── config.toml                          # Tema Dark Bento Grid
├── uas_outputs/
│   ├── hasil_evaluasi_9_eksperimen.csv      # Rekap metrik 9 eksperimen
│   ├── model_metadata.json                  # Metadata model pemenang
│   └── plots/
│       ├── confusion_matrix_best_model.png
│       ├── gradcam_best_model.png
│       ├── kurva_pelatihan_sisa.png
│       └── perbandingan_macro_f1.png
├── .gitignore                               # Abaikan venv/, cache & model besar
├── README.md
├── app.py                                   # Entrypoint Streamlit + auto-download model
└── requirements.txt


🚀 Cara Menjalankan Secara Lokal
1.Clone repository:

    Bash
    git clone [https://github.com/asrorramdani/Project-Daun-Pisank.git](https://github.com/asrorramdani/Project-Daun-Pisank.git)
    cd Project-Daun-Pisank

2.Buat dan aktifkan virtual environment (disarankan Python 3.11):

    Bash
    python -m venv .venv
    # Windows (Command Prompt)
    .venv\Scripts\activate
    # Windows (PowerShell)
    .venv\Scripts\Activate.ps1

3.Install dependensi:

    Bash
    pip install -r requirements.txt

4.Jalankan aplikasi:

    Bash
    streamlit run app.py
    Buka http://localhost:8501 di browser.

☁️ Deployment (Streamlit Community Cloud)
    Python version: 3.11 (dipilih di Advanced settings).

    Main file path: app.py (branch main).

    Secrets: Tidak diperlukan (proyek ini tidak menggunakan API key eksternal).

    Portabilitas path: Menggunakan pathlib agar berjalan mulus pada Windows maupun Linux cloud.

📚 Referensi Utama
Arman, S. E., et al. (2023). BananaLSD: A banana leaf images dataset. Data in Brief, 50, 109608. https://doi.org/10.1016/j.dib.2023.109608

Bhuiyan, M. A. B., et al. (2023). BananaSqueezeNet. Smart Agricultural Technology, 4, 100214. https://doi.org/10.1016/j.atech.2023.100214

Helmawati, N., & Marco, R. (2026). Klasifikasi penyakit daun pisang Deep Learning. JUITA, 14(3), 444–452. https://doi.org/10.30595/juita.v14i3.29034

Helmawati, N., & Utami, E. (2024). Deteksi penyakit daun pisang berbasis CNN. Jurnal RESTI, 8(6), 799–805. https://doi.org/10.29207/resti.v8i6.6140

Helmawati, N., & Utami, E. (2025). Analysis for detecting banana leaf disease using the CNN method. JUITA, 13(1), 29–36.

Prasetyo, A., & Utami, E. (2024). Systematic literature review: Klasifikasi penyakit daun pisang. Telematika, 17(2), 128–141. https://doi.org/10.35671/telematika.v17i2.2809

Rajalakshmi, N. R., et al. (2025). Novel 8-layer DCNN architecture. JDSIS, 3(3), 192–199. https://doi.org/10.47852/bonviewJDSIS42021530

Ridhovan, A., Suharso, A., & Rozikin, C. (2022). Klasifikasi penyakit daun pisang menggunakan CNN. Jurnal RESTI, 6(5), 710–718. https://doi.org/10.29207/resti.v6i5.4202

Shetty, S., & Mahesh, T. R. (2024). Plant leaf disease classification with data augmentation. SN Computer Science, 5(6). https://doi.org/10.1007/s42979-024-03031-9

Syihad, I. R., et al. (2023). Perbandingan ResNet50 dan VGG-19. Jurnal RESTI, 7(6), 1309–1318. https://doi.org/10.29207/resti.v7i6.5000